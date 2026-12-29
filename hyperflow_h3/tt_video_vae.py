"""Standalone 1x Blackhole p150a (DP=1) MiniMax-H3 36-block ViT Video VAE Decoder.

Zero 7900 XTX / CUDA dependency: runs the entire 36-layer 3D ViT decoder natively on 1x p150a
(~2.4 GiB BF16 or ~1.3 GiB BFP8 weights), with exact temporal chunking & spatial tiling.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open

import ttnn

from .packing import prepare_interleaved_rope_tables, rope_channel_permutation
from .tt_dit import make_interleaved_rot_matrix

VAE_DIM = 2048
VAE_HEADS = 32
VAE_HDIM = 64
VAE_FF = 8192
VAE_LAYERS = 36
VAE_ROT_DIM = 48  # 0.75 * 64
VAE_ROPE_THETA = 100.0
VAE_EPS = 1e-5
VAE_PATCH_T = 4
VAE_PATCH_S = 16
VAE_RATIO_T = 4
VAE_RATIO_S = 16


def _to_tt_w(w_out_in: torch.Tensor, device: ttnn.Device, dtype: ttnn.DataType) -> ttnn.Tensor:
    return ttnn.from_torch(
        w_out_in.t().contiguous().to(torch.bfloat16).unsqueeze(0).unsqueeze(0),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _to_tt_1d(t: torch.Tensor, device: ttnn.Device, dtype: ttnn.DataType = ttnn.bfloat16) -> ttnn.Tensor:
    return ttnn.from_torch(
        t.contiguous().to(torch.bfloat16).reshape(1, 1, 1, -1),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def create_vae_rope_tables(
    latent_t: int,
    latent_h: int,
    latent_w: int,
    num_suffix: int = 5,
    pad_to: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Compute exact MiniMax-H3 Video VAE interleaved [1, 1, S_pad, 64] cos/sin tables."""
    coords_list = []
    for dim_size in (latent_t, latent_h, latent_w):
        c = torch.arange(0.5, dim_size, dtype=torch.float32) / dim_size
        coords_list.append(2.0 * c - 1.0)
    grid = torch.stack(torch.meshgrid(*coords_list, indexing="ij"), dim=-1).reshape(-1, 3)
    suffix = torch.zeros((num_suffix, 3), dtype=torch.float32)
    img_ids = torch.cat([grid, suffix], dim=0)  # [S, 3]
    seq_len = img_ids.shape[0]
    seq_pad = ((seq_len + pad_to - 1) // pad_to) * pad_to
    if seq_pad > seq_len:
        img_ids = F.pad(img_ids, (0, 0, 0, seq_pad - seq_len))

    # 3 axes * 8 freqs = 24 pairs -> repeated to 48 for half-split RoPE
    inv_freq = 1.0 / (VAE_ROPE_THETA ** torch.arange(0.0, 1.0, 2.0 * 3.0 / VAE_ROT_DIM, dtype=torch.float32))
    angles = (2.0 * math.pi) * img_ids[:, :, None] * inv_freq[None, None, :]  # [S_pad, 3, 8]
    half_angles = angles.reshape(seq_pad, -1)  # [S_pad, 24]
    full_angles = torch.cat([half_angles, half_angles], dim=-1)  # [S_pad, 48]
    cos_hs, sin_hs = torch.cos(full_angles), torch.sin(full_angles)
    cos_i, sin_i = prepare_interleaved_rope_tables(cos_hs, sin_hs, head_dim=VAE_HDIM)
    return cos_i, sin_i, seq_pad


class TTVAEBlock:
    """Single 3D ViT decoder block on 1x p150a with folded scale1/scale2 and interleaved RoPE."""

    def __init__(
        self,
        state: dict[str, torch.Tensor],
        device: ttnn.Device,
        weight_dtype: ttnn.DataType = ttnn.bfloat16,
    ) -> None:
        perm = rope_channel_permutation(VAE_HDIM, VAE_ROT_DIM)

        self.norm1_w = _to_tt_1d(state["norm1.weight"], device, ttnn.bfloat16)
        self.norm2_w = _to_tt_1d(state["norm2.weight"], device, ttnn.bfloat16)
        self.qk_ones_w = _to_tt_1d(torch.ones(VAE_HDIM, dtype=torch.bfloat16), device, ttnn.bfloat16)

        # Unpack head-interleaved to_qkv [32 * 3 * 64, 2048] -> separate Q, K, V [2048, 2048]
        qkv_w = state["attn.to_qkv.weight"].float().reshape(VAE_HEADS, 3, VAE_HDIM, VAE_DIM)
        qkv_b = state["attn.to_qkv.bias"].float().reshape(VAE_HEADS, 3, VAE_HDIM)

        qw = qkv_w[:, 0, perm, :].reshape(VAE_DIM, VAE_DIM)
        qb = qkv_b[:, 0, perm].reshape(VAE_DIM)
        kw = qkv_w[:, 1, perm, :].reshape(VAE_DIM, VAE_DIM)
        kb = qkv_b[:, 1, perm].reshape(VAE_DIM)
        vw = qkv_w[:, 2, :, :].reshape(VAE_DIM, VAE_DIM)
        vb = qkv_b[:, 2, :].reshape(VAE_DIM)

        self.to_q_w = _to_tt_w(qw, device, weight_dtype)
        self.to_q_b = _to_tt_1d(qb, device, ttnn.bfloat16)
        self.to_k_w = _to_tt_w(kw, device, weight_dtype)
        self.to_k_b = _to_tt_1d(kb, device, ttnn.bfloat16)
        self.to_v_w = _to_tt_w(vw, device, weight_dtype)
        self.to_v_b = _to_tt_1d(vb, device, ttnn.bfloat16)

        # Fold scale1 into to_out weight & bias
        s1 = state["scale1"].float()
        out_w = state["attn.to_out.weight"].float() * s1[:, None]
        out_b = state["attn.to_out.bias"].float() * s1
        self.to_out_w = _to_tt_w(out_w, device, weight_dtype)
        self.to_out_b = _to_tt_1d(out_b, device, ttnn.bfloat16)

        # FFN w1 (gate, up) and scale2-folded w2
        self.ff1_w = _to_tt_w(state["ff.w1.weight"].float(), device, weight_dtype)
        self.ff1_b = _to_tt_1d(state["ff.w1.bias"].float(), device, ttnn.bfloat16)

        s2 = state["scale2"].float()
        w2_w = state["ff.w2.weight"].float() * s2[:, None]
        w2_b = state["ff.w2.bias"].float() * s2
        self.ff2_w = _to_tt_w(w2_w, device, weight_dtype)
        self.ff2_b = _to_tt_1d(w2_b, device, ttnn.bfloat16)

    def forward(
        self,
        x: ttnn.Tensor,          # [1, 1, S_pad, 2048]
        cos_tt: ttnn.Tensor,     # [1, 1, S_pad, 64]
        sin_tt: ttnn.Tensor,     # [1, 1, S_pad, 64]
        rot_mat_tt: ttnn.Tensor, # [1, 1, 64, 64]
        attn_mask_tt: ttnn.Tensor | None,
        mm_cfg: Any,
        sdpa_cfg: Any,
        sdpa_prog: Any,
    ) -> ttnn.Tensor:
        seq_pad = x.shape[2]

        # 1. Pre-norm + QKV
        h = ttnn.rms_norm(x, epsilon=VAE_EPS, weight=self.norm1_w)
        q_f = ttnn.add(ttnn.matmul(h, self.to_q_w, compute_kernel_config=mm_cfg), self.to_q_b)
        k_f = ttnn.add(ttnn.matmul(h, self.to_k_w, compute_kernel_config=mm_cfg), self.to_k_b)
        v_f = ttnn.add(ttnn.matmul(h, self.to_v_w, compute_kernel_config=mm_cfg), self.to_v_b)
        ttnn.deallocate(h)

        q = ttnn.transpose(ttnn.reshape(q_f, (1, seq_pad, VAE_HEADS, VAE_HDIM)), 1, 2)
        k = ttnn.transpose(ttnn.reshape(k_f, (1, seq_pad, VAE_HEADS, VAE_HDIM)), 1, 2)
        v = ttnn.transpose(ttnn.reshape(v_f, (1, seq_pad, VAE_HEADS, VAE_HDIM)), 1, 2)
        ttnn.deallocate(q_f)
        ttnn.deallocate(k_f)
        ttnn.deallocate(v_f)

        # 2. Non-affine QK RMSNorm (explicit unit weight for ttnn stability) + 48/64 interleaved RoPE
        qn = ttnn.rms_norm(q, epsilon=VAE_EPS, weight=self.qk_ones_w)
        ttnn.deallocate(q)
        qr = ttnn.matmul(qn, rot_mat_tt, compute_kernel_config=mm_cfg)
        q_rope = ttnn.add(ttnn.mul(qn, cos_tt), ttnn.mul(qr, sin_tt))
        ttnn.deallocate(qn)
        ttnn.deallocate(qr)

        kn = ttnn.rms_norm(k, epsilon=VAE_EPS, weight=self.qk_ones_w)
        ttnn.deallocate(k)
        kr = ttnn.matmul(kn, rot_mat_tt, compute_kernel_config=mm_cfg)
        k_rope = ttnn.add(ttnn.mul(kn, cos_tt), ttnn.mul(kr, sin_tt))
        ttnn.deallocate(kn)
        ttnn.deallocate(kr)

        # 3. FlashAttention-2 SDPA (masked pad tail if seq_pad > seq_real)
        attn_4d = ttnn.transformer.scaled_dot_product_attention(
            q_rope, k_rope, v,
            attn_mask=attn_mask_tt,
            is_causal=False,
            program_config=sdpa_prog,
            compute_kernel_config=sdpa_cfg,
        )
        ttnn.deallocate(q_rope)
        ttnn.deallocate(k_rope)
        ttnn.deallocate(v)

        attn_2d = ttnn.reshape(ttnn.transpose(attn_4d, 1, 2), (1, 1, seq_pad, VAE_DIM))
        ttnn.deallocate(attn_4d)
        attn_out = ttnn.add(ttnn.matmul(attn_2d, self.to_out_w, compute_kernel_config=mm_cfg), self.to_out_b)
        ttnn.deallocate(attn_2d)

        mid = ttnn.add(x, attn_out)
        ttnn.deallocate(attn_out)

        # 4. Pre-norm 2 + SwiGLU (gate, up) + scale2-folded w2
        n2 = ttnn.rms_norm(mid, epsilon=VAE_EPS, weight=self.norm2_w)
        ff1 = ttnn.add(ttnn.matmul(n2, self.ff1_w, compute_kernel_config=mm_cfg), self.ff1_b)
        ttnn.deallocate(n2)
        gate = ttnn.slice(ff1, [0, 0, 0, 0], [1, 1, seq_pad, VAE_FF])
        up = ttnn.slice(ff1, [0, 0, 0, VAE_FF], [1, 1, seq_pad, 2 * VAE_FF])
        ttnn.deallocate(ff1)
        g_act = ttnn.silu(gate)
        ttnn.deallocate(gate)
        sw = ttnn.mul(g_act, up)
        ttnn.deallocate(g_act)
        ttnn.deallocate(up)
        ff_out = ttnn.add(ttnn.matmul(sw, self.ff2_w, compute_kernel_config=mm_cfg), self.ff2_b)
        ttnn.deallocate(sw)

        out = ttnn.add(mid, ff_out)
        ttnn.deallocate(mid)
        ttnn.deallocate(ff_out)
        return out

    def deallocate(self) -> None:
        for t in (
            self.norm1_w, self.norm2_w, self.qk_ones_w,
            self.to_q_w, self.to_q_b, self.to_k_w, self.to_k_b, self.to_v_w, self.to_v_b,
            self.to_out_w, self.to_out_b, self.ff1_w, self.ff1_b, self.ff2_w, self.ff2_b,
        ):
            ttnn.deallocate(t)


class TTVideoVAEDecoder:
    """Full 1x p150a MiniMax-H3 Video VAE Decoder (36L ViT + temporal/spatial tiling)."""

    def __init__(
        self,
        vae_path: str | Path,
        device: ttnn.Device,
        *,
        weight_dtype: ttnn.DataType = ttnn.bfloat16,
    ) -> None:
        t0 = time.perf_counter()
        self.device = device
        self.tokens_chunk_size = 5
        self.token_drop = 3
        self.token_overlap = 2
        self.frame_pre_padding = 3
        self.frame_overlap = 5

        self.mm_cfg = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.sdpa_cfg = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        grid = device.compute_with_storage_grid_size()
        self.sdpa_prog = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=(grid.x, grid.y),
            q_chunk_size=128,
            k_chunk_size=256,
            exp_approx_mode=False,
        )
        self.rot_mat_tt = ttnn.from_torch(
            make_interleaved_rot_matrix(VAE_HDIM, VAE_ROT_DIM),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        self.blocks: list[TTVAEBlock] = []
        with safe_open(str(vae_path), framework="pt", device="cpu") as f:
            self.latents_mean = f.get_tensor("latents_mean").float()
            self.latents_std = f.get_tensor("latents_std").float()
            self.pqc_w = f.get_tensor("post_quant_conv.weight").float().reshape(24, 24)
            self.pqc_b = f.get_tensor("post_quant_conv.bias").float()
            self.x_emb_w = f.get_tensor("decoder.x_embedder.weight").float()
            self.x_emb_b = f.get_tensor("decoder.x_embedder.bias").float()
            self.register_tokens = f.get_tensor("decoder.register_tokens").float()
            self.norm_out_w = f.get_tensor("decoder.norm_out.weight").float()
            self.norm_out_b = f.get_tensor("decoder.norm_out.bias").float()
            self.proj_out_w = f.get_tensor("decoder.proj_out.weight").float()
            self.proj_out_b = f.get_tensor("decoder.proj_out.bias").float()

            all_keys = list(f.keys())
            for i in range(VAE_LAYERS):
                prefix = f"decoder.transformer_blocks.{i}."
                blk_sd = {k[len(prefix):]: f.get_tensor(k) for k in all_keys if k.startswith(prefix)}
                self.blocks.append(TTVAEBlock(blk_sd, device, weight_dtype=weight_dtype))
        self.load_seconds = time.perf_counter() - t0

    @torch.no_grad()
    def decode_clip_raw(self, z_unnorm: torch.Tensor) -> torch.Tensor:
        """Decode a single [1, 24, T, H, W] unnormalized latent clip -> [1, 3, T*4, H*16, W*16] in [-1, 1]."""
        b, c, t, h, w = z_unnorm.shape
        assert b == 1
        # post_quant_conv (1x1x1) + x_embedder (24 -> 2048) on host (<1 ms)
        z_flat = z_unnorm.flatten(2).transpose(1, 2).float()  # [1, T*H*W, 24]
        z_pqc = F.linear(z_flat, self.pqc_w, self.pqc_b)
        x_in = F.linear(z_pqc, self.x_emb_w, self.x_emb_b)  # [1, N, 2048]
        num_patches = x_in.shape[1]
        x_in = torch.cat([x_in, self.register_tokens, torch.zeros((1, 1, VAE_DIM), dtype=torch.float32)], dim=1)
        seq_real = x_in.shape[1]

        cos_i, sin_i, seq_pad = create_vae_rope_tables(t, h, w, num_suffix=5, pad_to=256)
        if seq_pad > seq_real:
            x_in = F.pad(x_in, (0, 0, 0, seq_pad - seq_real))

        x_tt = ttnn.from_torch(
            x_in.to(torch.bfloat16).unsqueeze(0),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        cos_tt = ttnn.from_torch(
            cos_i.to(torch.bfloat16).reshape(1, 1, seq_pad, VAE_HDIM),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        sin_tt = ttnn.from_torch(
            sin_i.to(torch.bfloat16).reshape(1, 1, seq_pad, VAE_HDIM),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        # Mask pad tail out of attention so pad rows cannot leak into real tokens
        mask_tt = None
        if seq_pad > seq_real:
            m = torch.zeros((1, 1, seq_pad, seq_pad), dtype=torch.bfloat16)
            m[:, :, :, seq_real:] = -1e4
            mask_tt = ttnn.from_torch(
                m, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        for blk in self.blocks:
            nxt = blk.forward(x_tt, cos_tt, sin_tt, self.rot_mat_tt, mask_tt, self.mm_cfg, self.sdpa_cfg, self.sdpa_prog)
            ttnn.deallocate(x_tt)
            x_tt = nxt

        ttnn.deallocate(cos_tt)
        ttnn.deallocate(sin_tt)
        if mask_tt is not None:
            ttnn.deallocate(mask_tt)

        out_cpu = ttnn.to_torch(x_tt).reshape(1, seq_pad, VAE_DIM)[:, :num_patches, :].float()
        ttnn.deallocate(x_tt)

        out_cpu = F.layer_norm(out_cpu, (VAE_DIM,), self.norm_out_w, self.norm_out_b, eps=VAE_EPS)
        out_cpu = F.linear(out_cpu, self.proj_out_w, self.proj_out_b)
        out_cpu = out_cpu.reshape(1, t, h, w, 3, VAE_PATCH_T, VAE_PATCH_S, VAE_PATCH_S)
        out_cpu = out_cpu.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
        return out_cpu.reshape(1, 3, t * VAE_PATCH_T, h * VAE_PATCH_S, w * VAE_PATCH_S)

    @staticmethod
    def _blend_axis(a: torch.Tensor, b: torch.Tensor, overlap: int, dim: int) -> torch.Tensor:
        if overlap <= 0:
            return torch.cat([a, b], dim=dim)
        shape = [1] * a.ndim
        shape[dim] = overlap
        w = torch.linspace(0.0, 1.0, overlap, dtype=a.dtype).view(*shape)
        sl_a_pre = [slice(None)] * a.ndim
        sl_a_ov = [slice(None)] * a.ndim
        sl_b_ov = [slice(None)] * b.ndim
        sl_b_post = [slice(None)] * b.ndim
        sl_a_pre[dim] = slice(None, -overlap)
        sl_a_ov[dim] = slice(-overlap, None)
        sl_b_ov[dim] = slice(None, overlap)
        sl_b_post[dim] = slice(overlap, None)
        blended = a[tuple(sl_a_ov)] * (1.0 - w) + b[tuple(sl_b_ov)] * w
        return torch.cat([a[tuple(sl_a_pre)], blended, b[tuple(sl_b_post)]], dim=dim)

    def _decode_spatial_tiled(self, z_clip: torch.Tensor, tile_lat: int = 16, overlap_lat: int = 4) -> torch.Tensor:
        """Spatially tile [1, 24, T, H, W] into <=16x16 latent tiles (256x256 px, exact MiniMaxH3VideoVAE default)."""
        _, _, t, h, w = z_clip.shape
        if h <= tile_lat and w <= tile_lat:
            return self.decode_clip_raw(z_clip)

        def _starts(length: int) -> list[int]:
            if length <= tile_lat:
                return [0]
            step = tile_lat - overlap_lat
            pts = list(range(0, length - tile_lat, step))
            if not pts or pts[-1] + tile_lat < length:
                pts.append(length - tile_lat)
            return pts

        hs, ws = _starts(h), _starts(w)
        row_strips: list[torch.Tensor] = []
        for hi, h0 in enumerate(hs):
            h1 = min(h0 + tile_lat, h)
            col_acc: torch.Tensor | None = None
            prev_w1 = 0
            for wi, w0 in enumerate(ws):
                w1 = min(w0 + tile_lat, w)
                tile_px = self.decode_clip_raw(z_clip[:, :, :, h0:h1, w0:w1])
                if col_acc is None:
                    col_acc = tile_px
                else:
                    ov_px = (prev_w1 - w0) * VAE_RATIO_S
                    col_acc = self._blend_axis(col_acc, tile_px, ov_px, dim=4)
                prev_w1 = w1
            assert col_acc is not None
            row_strips.append(col_acc)

        out = row_strips[0]
        prev_h1 = min(hs[0] + tile_lat, h)
        for hi in range(1, len(hs)):
            ov_px = (prev_h1 - hs[hi]) * VAE_RATIO_S
            out = self._blend_axis(out, row_strips[hi], ov_px, dim=3)
            prev_h1 = min(hs[hi] + tile_lat, h)
        return out

    @torch.no_grad()
    def decode(self, z_norm: torch.Tensor) -> torch.Tensor:
        """Decode normalized latents [1, 24, T_lat, H_lat, W_lat] -> float32 pixels [1, 3, T_px, H_px, W_px] in [0, 1]."""
        mean = self.latents_mean.view(1, -1, 1, 1, 1)
        std = self.latents_std.view(1, -1, 1, 1, 1)
        z = z_norm.float() * std + mean

        t_in = z.shape[2]
        chunks_orig = (t_in - 2) // self.tokens_chunk_size
        out_frames = chunks_orig * 17 + 5 if t_in > 1 else 1
        out_h, out_w = z.shape[3] * VAE_RATIO_S, z.shape[4] * VAE_RATIO_S

        pad_tokens = 0
        num_chunks = 0
        while num_chunks * self.tokens_chunk_size + self.token_overlap < t_in + pad_tokens or num_chunks == 0:
            if (num_chunks + 1) * self.tokens_chunk_size + self.token_overlap > t_in + pad_tokens:
                pad_tokens += self.tokens_chunk_size
            num_chunks += 1
            if num_chunks * self.tokens_chunk_size >= t_in:
                break
        if pad_tokens > 0:
            z = torch.cat([z, z[:, :, -1:, :, :].repeat(1, 1, pad_tokens, 1, 1)], dim=2)

        chunk_dec = self.tokens_chunk_size * VAE_RATIO_T  # 20
        parts: list[torch.Tensor] = []
        dec_overlap: torch.Tensor | None = None

        for i in range(num_chunks):
            ts = i * self.tokens_chunk_size
            te = ts + self.tokens_chunk_size + self.token_overlap  # 8 latent frames
            clip_dec = self._decode_spatial_tiled(z[:, :, ts:te, :, :])  # [1, 3, 32, H, W]

            for j in range(2):
                fs = j * chunk_dec
                fe = min(fs + chunk_dec, clip_dec.shape[2])
                sub = clip_dec[:, :, fs:fe, :, :]
                sub = sub[:, :, self.frame_pre_padding:, :, :]
                if j == 0:
                    if dec_overlap is not None:
                        sub = self._blend_axis(dec_overlap, sub, min(self.frame_overlap, dec_overlap.shape[2], sub.shape[2]), dim=2)
                        dec_overlap = None
                    parts.append(sub)
                else:
                    dec_overlap = sub.contiguous()
            if i == num_chunks - 1 and dec_overlap is not None:
                parts.append(dec_overlap)
                dec_overlap = None

        full = torch.cat(parts, dim=2)[:, :, :out_frames, :out_h, :out_w]
        # Exact MiniMaxH3VideoVAE._finalize_pixels: ImageNet std/mean -> [0, 1]
        px_mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1, 1)
        px_std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1, 1)
        return (full * px_std + px_mean).clamp(0.0, 1.0)

    def deallocate(self) -> None:
        for blk in self.blocks:
            blk.deallocate()
        ttnn.deallocate(self.rot_mat_tt)
