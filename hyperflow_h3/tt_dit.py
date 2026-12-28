"""Native 1x Blackhole p150a (32 GB) TTNN engine for HyperFlow H3 Flash (13.7B, 47/50 blocks)."""

from __future__ import annotations

import gc
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open

import ttnn

from .config import HyperFlowFlashConfig, RANK_MULTIPLE, pad_to_multiple
from .packing import PackedSequenceLayout, compute_3d_rope, prepare_interleaved_rope_tables, rope_channel_permutation
from .reference_torch import FlashTimeEmbeddingRef

# Sparse attention thresholds (from TrevSpacer/tt-minimax-h3-3p150 Blackhole silicon laws)
SPARSE_MIN_SEQ_LEN = 16384
SPARSE_DENSE_EARLY_MIN_S = 56000
SPARSE_DENSE_EARLY_SIGMA = 0.80


def build_t2va_route_plan(layout: PackedSequenceLayout, *, k_override: int | None = None) -> dict[str, Any]:
    """Build TrevSpacer multi-ref sparse route plan for t2va [text | audio | video] with dense audio Q-chunks."""
    from .bh_kernels import build_multiref_route_plan

    ref_meta: list[dict[str, Any]] = []
    if layout.text_indices.numel() > 0:
        ref_meta.append({
            "start": int(layout.text_indices[0].item()),
            "end": int(layout.text_indices[-1].item()) + 1,
            "role": "text",
        })
    if layout.audio_indices.numel() > 0:
        ref_meta.append({
            "start": int(layout.audio_indices[0].item()),
            "end": int(layout.audio_indices[-1].item()) + 1,
            "role": "audio",
        })
    if layout.video_indices.numel() > 0:
        ref_meta.append({
            "start": int(layout.video_indices[0].item()),
            "end": int(layout.video_indices[-1].item()) + 1,
            "role": "video",
            "latent_t": int(layout.num_latent_frames),
        })
    return build_multiref_route_plan(
        s_logical=int(layout.sequence_length),
        s_tensor=int(layout.padded_length),
        ref_meta=ref_meta,
        k_override=k_override,
    )


def should_use_sparse_step(seq_len: int, sigma_v: float, attn_mode: str = "auto") -> bool:
    """Decide whether middle DiT blocks use Adaptive-K Sparse HiFi2 FlashAttention-2 on this step."""
    if attn_mode == "dense":
        return False
    if attn_mode == "sparse":
        return seq_len >= 1024
    # auto: dense on short clips (<16k); hybrid dense-early (sigma >= 0.80) -> sparse-late on >=56k
    if seq_len < SPARSE_MIN_SEQ_LEN:
        return False
    if seq_len >= SPARSE_DENSE_EARLY_MIN_S and sigma_v >= SPARSE_DENSE_EARLY_SIGMA:
        return False
    return True


def make_interleaved_rot_matrix(head_dim: int = 128, rotary_dim: int = 96) -> torch.Tensor:
    """[1, 1, head_dim, head_dim] skew-symmetric matrix R where (x @ R)[2i] = -x[2i+1], (x @ R)[2i+1] = +x[2i]."""
    rot = torch.zeros((head_dim, head_dim), dtype=torch.bfloat16)
    for i in range(0, rotary_dim, 2):
        rot[i + 1, i] = -1.0
        rot[i, i + 1] = 1.0
    return rot.reshape(1, 1, head_dim, head_dim)


def _to_tt_weight(
    w_out_in: torch.Tensor,
    device: ttnn.Device,
    dtype: ttnn.DataType,
) -> ttnn.Tensor:
    """Transpose PyTorch [out, in] -> TTNN [1, 1, in, out] TILE_LAYOUT in DRAM."""
    w_t = w_out_in.t().contiguous().to(torch.bfloat16).unsqueeze(0).unsqueeze(0)
    return ttnn.from_torch(
        w_t,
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


def _permute_head_out(w_out_in: torch.Tensor, num_heads: int, head_dim: int, perm: torch.Tensor) -> torch.Tensor:
    """Permute [num_heads * head_dim, in] output channels of Q or K into interleaved RoPE order."""
    in_dim = w_out_in.shape[1]
    return w_out_in.reshape(num_heads, head_dim, in_dim)[:, perm, :].reshape(num_heads * head_dim, in_dim).contiguous()


@dataclass
class TTLinear:
    """Dense or 64-padded SVD low-rank linear on 1x p150a."""

    weight: ttnn.Tensor | None = None
    down: ttnn.Tensor | None = None
    up: ttnn.Tensor | None = None
    bias: ttnn.Tensor | None = None

    @property
    def is_lowrank(self) -> bool:
        return self.down is not None

    def __call__(self, x: ttnn.Tensor, compute_cfg: Any) -> ttnn.Tensor:
        if self.down is not None:
            mid = ttnn.matmul(x, self.down, compute_kernel_config=compute_cfg)
            out = ttnn.matmul(mid, self.up, compute_kernel_config=compute_cfg)
            ttnn.deallocate(mid)
        else:
            out = ttnn.matmul(x, self.weight, compute_kernel_config=compute_cfg)
        if self.bias is not None:
            out = ttnn.add(out, self.bias)
        return out

    def deallocate(self) -> None:
        for t in (self.weight, self.down, self.up, self.bias):
            if t is not None:
                ttnn.deallocate(t)


def build_tt_linear(
    state: dict[str, torch.Tensor],
    key: str,
    device: ttnn.Device,
    dtype: ttnn.DataType,
    *,
    head_perm: tuple[int, int, torch.Tensor] | None = None,
    pad_multiple: int = RANK_MULTIPLE,
) -> TTLinear:
    """Load dense or factored (down/up) linear directly onto p150a without densifying."""
    bias = _to_tt_1d(state[f"{key}.bias"], device, ttnn.bfloat16) if f"{key}.bias" in state else None
    if f"{key}.down.weight" in state:
        down = state[f"{key}.down.weight"]
        up = state[f"{key}.up.weight"]
        r_raw = down.shape[0]
        r_pad = pad_to_multiple(r_raw, pad_multiple) if pad_multiple > 0 else r_raw
        if r_pad > r_raw:
            down = F.pad(down, (0, 0, 0, r_pad - r_raw))
            up = F.pad(up, (0, r_pad - r_raw))
        if head_perm is not None:
            n_heads, head_dim, perm = head_perm
            up = _permute_head_out(up, n_heads, head_dim, perm)
        return TTLinear(
            down=_to_tt_weight(down, device, dtype),
            up=_to_tt_weight(up, device, dtype),
            bias=bias,
        )
    w = state[f"{key}.weight"]
    if head_perm is not None:
        n_heads, head_dim, perm = head_perm
        w = _permute_head_out(w, n_heads, head_dim, perm)
    return TTLinear(weight=_to_tt_weight(w, device, dtype), bias=bias)


class TTBlock:
    """Single HyperFlow H3 Flash transformer block on 1x Blackhole p150a."""

    def __init__(
        self,
        block_idx: int,
        state: dict[str, torch.Tensor],
        cfg: HyperFlowFlashConfig,
        device: ttnn.Device,
        *,
        attn_dtype: ttnn.DataType,
        ffn_dtype: ttnn.DataType,
        ff_chunk_tokens: int = 4096,
    ) -> None:
        self.block_idx = block_idx
        self.cfg = cfg
        self.device = device
        self.ff_chunk_tokens = ff_chunk_tokens

        perm = rope_channel_permutation(cfg.attention_head_dim, cfg.rotary_dim)
        head_perm = (cfg.num_attention_heads, cfg.attention_head_dim, perm)

        # Keep AdaLN weights on CPU in float32 (tiny: 16 x 96768 = 6 MB, evaluated once per step)
        self.adaln_w = state["adaln_proj.linear.weight"].float().contiguous()
        self.adaln_b = state["adaln_proj.linear.bias"].float().contiguous()

        self.norm1_w = _to_tt_1d(state["norm1.weight"], device, ttnn.bfloat16)
        self.norm2_w = _to_tt_1d(state["norm2.weight"], device, ttnn.bfloat16)
        self.norm_q_w = _to_tt_1d(state["attn.norm_q.weight"][perm], device, ttnn.bfloat16)
        self.norm_k_w = _to_tt_1d(state["attn.norm_k.weight"][perm], device, ttnn.bfloat16)

        self.to_q = build_tt_linear(state, "attn.to_q", device, attn_dtype, head_perm=head_perm)
        self.to_k = build_tt_linear(state, "attn.to_k", device, attn_dtype, head_perm=head_perm)
        self.to_v = build_tt_linear(state, "attn.to_v", device, attn_dtype)
        self.to_out = build_tt_linear(state, "attn.to_out.0", device, attn_dtype)

        self.ff1 = build_tt_linear(state, "ff.net.0.proj", device, ffn_dtype)
        self.ff2 = build_tt_linear(state, "ff.net.2", device, ffn_dtype)

    def _compute_mod_on_device(
        self,
        temb_cpu: torch.Tensor,
        adaln_indices_tt: ttnn.Tensor,
    ) -> list[ttnn.Tensor]:
        """Compute tiny [num_slots*3, 6, H] table on CPU (384 KB) and gather [1, 1, S, H] on-device via ttnn.embedding."""
        h = self.cfg.hidden_size
        mod = F.linear(F.silu(temb_cpu.float()), self.adaln_w, self.adaln_b)
        mod = mod.reshape(-1, 3, 6, h).reshape(-1, 6, h).to(torch.bfloat16)  # [num_rows, 6, H]
        out: list[ttnn.Tensor] = []
        for idx in range(6):
            tbl = mod[:, idx, :].contiguous()
            if idx in (1, 4):  # scale_msa, scale_mlp -> pre-add 1.0 on host
                tbl = tbl + 1.0
            tbl_tt = ttnn.from_torch(
                tbl,
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            gathered = ttnn.embedding(adaln_indices_tt, tbl_tt, layout=ttnn.TILE_LAYOUT)  # [1, S, H]
            ttnn.deallocate(tbl_tt)
            out.append(ttnn.unsqueeze(gathered, 0))  # [1, 1, S, H]
        return out

    def forward(
        self,
        hidden: ttnn.Tensor,            # [1, 1, S, H] BF16
        temb_cpu: torch.Tensor,         # [num_slots, 16] FP32
        adaln_indices_tt: ttnn.Tensor,  # [1, S] uint32 ROW_MAJOR on device
        cos_tt: ttnn.Tensor,            # [1, 1, S, 128] BF16 interleaved
        sin_tt: ttnn.Tensor,            # [1, 1, S, 128] BF16 interleaved
        rot_mat_tt: ttnn.Tensor,        # [1, 1, 128, 128] BF16
        mm_cfg: Any,
        sdpa_cfg: Any,
        sdpa_prog_cfg: Any,
        *,
        rmsnorm_cfg: Any = None,
        sparse_ctx: dict[str, Any] | None = None,
    ) -> ttnn.Tensor:
        seq_len = hidden.shape[2]
        n_heads = self.cfg.num_attention_heads
        head_dim = self.cfg.attention_head_dim
        ffn_dim = self.cfg.ffn_dim

        shift_msa, scale_msa_p1, gate_msa, shift_mlp, scale_mlp_p1, gate_mlp = self._compute_mod_on_device(
            temb_cpu, adaln_indices_tt
        )

        # 1. Pre-norm + AdaLN modulation
        norm_kw = {"compute_kernel_config": rmsnorm_cfg} if rmsnorm_cfg is not None else {}
        h = ttnn.rms_norm(hidden, epsilon=self.cfg.norm_eps, weight=self.norm1_w, **norm_kw)
        h_scaled = ttnn.mul(h, scale_msa_p1)
        ttnn.deallocate(h)
        ttnn.deallocate(scale_msa_p1)
        h_mod = ttnn.add(h_scaled, shift_msa)
        ttnn.deallocate(h_scaled)
        ttnn.deallocate(shift_msa)

        # 2. Q, K, V projections -> [1, n_heads, S, head_dim]
        q_flat = self.to_q(h_mod, mm_cfg)
        k_flat = self.to_k(h_mod, mm_cfg)
        v_flat = self.to_v(h_mod, mm_cfg)
        ttnn.deallocate(h_mod)

        q = ttnn.transpose(ttnn.reshape(q_flat, (1, seq_len, n_heads, head_dim)), 1, 2)
        k = ttnn.transpose(ttnn.reshape(k_flat, (1, seq_len, n_heads, head_dim)), 1, 2)
        v = ttnn.transpose(ttnn.reshape(v_flat, (1, seq_len, n_heads, head_dim)), 1, 2)
        ttnn.deallocate(q_flat)
        ttnn.deallocate(k_flat)
        ttnn.deallocate(v_flat)

        # 3. Per-head QK RMSNorm + 96/128 interleaved RoPE via [128, 128] skew matrix
        q_norm = ttnn.rms_norm(q, epsilon=self.cfg.qk_norm_eps, weight=self.norm_q_w, **norm_kw)
        ttnn.deallocate(q)
        q_rot = ttnn.matmul(q_norm, rot_mat_tt, compute_kernel_config=mm_cfg)
        q_c = ttnn.mul(q_norm, cos_tt)
        q_s = ttnn.mul(q_rot, sin_tt)
        ttnn.deallocate(q_norm)
        ttnn.deallocate(q_rot)
        q_rope = ttnn.add(q_c, q_s)
        ttnn.deallocate(q_c)
        ttnn.deallocate(q_s)

        k_norm = ttnn.rms_norm(k, epsilon=self.cfg.qk_norm_eps, weight=self.norm_k_w, **norm_kw)
        ttnn.deallocate(k)
        k_rot = ttnn.matmul(k_norm, rot_mat_tt, compute_kernel_config=mm_cfg)
        k_c = ttnn.mul(k_norm, cos_tt)
        k_s = ttnn.mul(k_rot, sin_tt)
        ttnn.deallocate(k_norm)
        ttnn.deallocate(k_rot)
        k_rope = ttnn.add(k_c, k_s)
        ttnn.deallocate(k_c)
        ttnn.deallocate(k_s)

        # 4. FlashAttention-2 SDPA (Adaptive-K Sparse generic_op or Dense HiFi2)
        if sparse_ctx is not None:
            bh_k = sparse_ctx["bh_kernels"]
            q_sp = ttnn.typecast(q_rope, ttnn.bfloat8_b)
            k_sp = ttnn.typecast(k_rope, ttnn.bfloat8_b)
            v_sp = ttnn.typecast(v, ttnn.bfloat8_b)
            ttnn.deallocate(q_rope)
            ttnn.deallocate(k_rope)
            ttnn.deallocate(v)
            attn_4d = bh_k.route_and_sparse_sdpa(
                q_sp,
                k_sp,
                v_sp,
                s_logical=sparse_ctx["s_logical"],
                k_active=sparse_ctx["k_active"],
                ck_lofi=sparse_ctx["ck_lofi"],
                plan=sparse_ctx["plan"],
                adaptive_k_min=sparse_ctx["adaptive_k_min"],
                adaptive_delta_raw=sparse_ctx["adaptive_delta_raw"],
            )
            ttnn.deallocate(q_sp)
            ttnn.deallocate(k_sp)
            ttnn.deallocate(v_sp)
        else:
            attn_4d = ttnn.transformer.scaled_dot_product_attention(
                q_rope,
                k_rope,
                v,
                is_causal=False,
                program_config=sdpa_prog_cfg,
                compute_kernel_config=sdpa_cfg,
            )
            ttnn.deallocate(q_rope)
            ttnn.deallocate(k_rope)
            ttnn.deallocate(v)

        attn_2d = ttnn.transformer.concatenate_heads(attn_4d)
        ttnn.deallocate(attn_4d)
        attn_proj = self.to_out(attn_2d, mm_cfg)
        ttnn.deallocate(attn_2d)

        # Residual 1
        gated_attn = ttnn.mul(attn_proj, gate_msa)
        ttnn.deallocate(attn_proj)
        ttnn.deallocate(gate_msa)
        hidden_mid = ttnn.add(hidden, gated_attn)
        ttnn.deallocate(gated_attn)

        # 5. Pre-norm 2 + AdaLN + chunked SwiGLU FFN
        n2 = ttnn.rms_norm(hidden_mid, epsilon=self.cfg.norm_eps, weight=self.norm2_w, **norm_kw)
        n2_s = ttnn.mul(n2, scale_mlp_p1)
        ttnn.deallocate(n2)
        ttnn.deallocate(scale_mlp_p1)
        n2_mod = ttnn.add(n2_s, shift_mlp)
        ttnn.deallocate(n2_s)
        ttnn.deallocate(shift_mlp)

        if seq_len <= self.ff_chunk_tokens:
            ff_out = self._run_swiglu(n2_mod, ffn_dim, mm_cfg)
            ttnn.deallocate(n2_mod)
        else:
            chunks = []
            for start in range(0, seq_len, self.ff_chunk_tokens):
                stop = min(start + self.ff_chunk_tokens, seq_len)
                sub = ttnn.slice(n2_mod, [0, 0, start, 0], [1, 1, stop, self.cfg.hidden_size])
                chunks.append(self._run_swiglu(sub, ffn_dim, mm_cfg))
                ttnn.deallocate(sub)
            ttnn.deallocate(n2_mod)
            ff_out = ttnn.concat(chunks, dim=2)
            for c in chunks:
                ttnn.deallocate(c)

        gated_ff = ttnn.mul(ff_out, gate_mlp)
        ttnn.deallocate(ff_out)
        ttnn.deallocate(gate_mlp)
        out = ttnn.add(hidden_mid, gated_ff)
        ttnn.deallocate(hidden_mid)
        ttnn.deallocate(gated_ff)
        return out

    def _run_swiglu(self, x: ttnn.Tensor, ffn_dim: int, mm_cfg: Any) -> ttnn.Tensor:
        s = x.shape[2]
        proj = self.ff1(x, mm_cfg)  # [1, 1, s, 2 * ffn_dim]
        up = ttnn.slice(proj, [0, 0, 0, 0], [1, 1, s, ffn_dim])
        gate = ttnn.slice(proj, [0, 0, 0, ffn_dim], [1, 1, s, 2 * ffn_dim])
        ttnn.deallocate(proj)
        gate_act = ttnn.silu(gate)
        ttnn.deallocate(gate)
        swiglu = ttnn.mul(up, gate_act)
        ttnn.deallocate(up)
        ttnn.deallocate(gate_act)
        out = self.ff2(swiglu, mm_cfg)
        ttnn.deallocate(swiglu)
        return out

    def deallocate(self) -> None:
        for t in (self.norm1_w, self.norm2_w, self.norm_q_w, self.norm_k_w):
            ttnn.deallocate(t)
        for lin in (self.to_q, self.to_k, self.to_v, self.to_out, self.ff1, self.ff2):
            lin.deallocate()


class HyperFlowP150Engine:
    """Full 47-block HyperFlow H3 Flash DiT resident on 1x Blackhole p150a (32 GB)."""

    def __init__(
        self,
        model_dir: str | Path,
        device: ttnn.Device,
        *,
        profile: str = "bfp8_bfp4",
        ff_chunk_tokens: int = 8192,
        attn_mode: str = "auto",
        max_blocks: int | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.device = device
        self.profile = profile
        self.attn_mode = attn_mode
        self.cfg = HyperFlowFlashConfig.from_json(self.model_dir / "config.json")
        self.ff_chunk_tokens = ff_chunk_tokens

        self.mm_cfg = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.rmsnorm_cfg = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        self.mm_lofi_cfg = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.LoFi,
            math_approx_mode=True,
            fp32_dest_acc_en=False,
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
        self.sdpa_prog_cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=(grid.x, grid.y),
            q_chunk_size=128,
            k_chunk_size=512,
            exp_approx_mode=False,
        )
        self.rot_mat_tt = ttnn.from_torch(
            make_interleaved_rot_matrix(self.cfg.attention_head_dim, self.cfg.rotary_dim),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        self.bh_kernels: Any = None
        if self.attn_mode in ("auto", "sparse") and hasattr(device, "shape"):
            from .bh_kernels import H3BlackholeKernels

            self.bh_kernels = H3BlackholeKernels(device, self.cfg.hidden_size, eps=self.cfg.norm_eps)

        self._layout_cache_key: tuple[Any, ...] | None = None
        self._cos_tt: ttnn.Tensor | None = None
        self._sin_tt: ttnn.Tensor | None = None
        self._adaln_idx_tt: ttnn.Tensor | None = None
        self._route_plan: dict[str, Any] | None = None

        self.blocks: list[TTBlock] = []
        self.time_embedder: FlashTimeEmbeddingRef | None = None
        self.non_block_cpu: dict[str, torch.Tensor] = {}
        self._load_all(max_blocks=max_blocks)

    def _resolve_dtypes(self, block_idx: int) -> tuple[ttnn.DataType, ttnn.DataType]:
        if self.profile == "bf16":
            return ttnn.bfloat16, ttnn.bfloat16
        if self.profile == "bfp8":
            return ttnn.bfloat8_b, ttnn.bfloat8_b
        if self.profile == "bfp8_bfp4":
            bookends = {self.cfg.kept_blocks[0], self.cfg.kept_blocks[-1]}
            return ttnn.bfloat8_b, (ttnn.bfloat8_b if block_idx in bookends else ttnn.bfloat4_b)
        raise ValueError(f"Unknown profile: {self.profile!r}")

    def _load_all(self, max_blocks: int | None = None) -> None:
        t0 = time.perf_counter()
        index = json.loads((self.model_dir / "diffusion_pytorch_model.safetensors.index.json").read_text())
        weight_map: dict[str, str] = index["weight_map"]

        # Group keys by shard so each shard is opened once (minimal host RAM!)
        non_block_keys = [k for k in weight_map if not k.startswith("transformer_blocks.")]
        for shard in sorted({weight_map[k] for k in non_block_keys}):
            with safe_open(str(self.model_dir / shard), framework="pt", device="cpu") as f:
                for k in non_block_keys:
                    if weight_map[k] == shard:
                        self.non_block_cpu[k] = f.get_tensor(k)

        self.time_embedder = FlashTimeEmbeddingRef(
            time_state={k[len("time_embedder."):]: self.non_block_cpu[k] for k in self.non_block_cpu if k.startswith("time_embedder.")},
            endpoint_state={k[len("endpoint_time_embedder."):]: self.non_block_cpu[k] for k in self.non_block_cpu if k.startswith("endpoint_time_embedder.")},
            gate=self.cfg.hyperflow_gate,
            freq_dim=self.cfg.freq_dim,
        )

        # Load kept blocks one-by-one onto p150a DRAM, freeing CPU tensors immediately
        kept = list(self.cfg.kept_blocks)
        if max_blocks is not None:
            kept = kept[:max_blocks]

        for blk_idx in kept:
            prefix = f"transformer_blocks.{blk_idx}."
            blk_keys = [k for k in weight_map if k.startswith(prefix)]
            blk_state: dict[str, torch.Tensor] = {}
            for shard in sorted({weight_map[k] for k in blk_keys}):
                with safe_open(str(self.model_dir / shard), framework="pt", device="cpu") as f:
                    for k in blk_keys:
                        if weight_map[k] == shard:
                            blk_state[k[len(prefix):]] = f.get_tensor(k)
            attn_dt, ffn_dt = self._resolve_dtypes(blk_idx)
            self.blocks.append(
                TTBlock(
                    blk_idx,
                    blk_state,
                    self.cfg,
                    self.device,
                    attn_dtype=attn_dt,
                    ffn_dtype=ffn_dt,
                    ff_chunk_tokens=self.ff_chunk_tokens,
                )
            )
            del blk_state
        gc.collect()
        self.load_seconds = time.perf_counter() - t0

    @torch.no_grad()
    def _run_token_refiner_cpu(self, text_embeds: torch.Tensor) -> torch.Tensor:
        """2-layer TokenRefiner over short text stream (L <= 256 -> <15 ms on CPU)."""
        h = text_embeds.float()
        n_heads = self.cfg.num_attention_heads
        head_dim = self.cfg.attention_head_dim
        for i in range(self.cfg.num_refiner_layers):
            p = f"token_refiner.refiner_blocks.{i}."
            n1 = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.cfg.norm_eps) * self.non_block_cpu[p + "norm1.weight"].float()
            q = F.linear(n1, self.non_block_cpu[p + "attn.to_q.weight"].float()).reshape(1, -1, n_heads, head_dim).transpose(1, 2)
            k = F.linear(n1, self.non_block_cpu[p + "attn.to_k.weight"].float()).reshape(1, -1, n_heads, head_dim).transpose(1, 2)
            v = F.linear(n1, self.non_block_cpu[p + "attn.to_v.weight"].float()).reshape(1, -1, n_heads, head_dim).transpose(1, 2)
            q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + self.cfg.qk_norm_eps) * self.non_block_cpu[p + "attn.norm_q.weight"].float()
            k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + self.cfg.qk_norm_eps) * self.non_block_cpu[p + "attn.norm_k.weight"].float()
            a = F.scaled_dot_product_attention(q, k, v, is_causal=False).transpose(1, 2).reshape(1, -1, n_heads * head_dim)
            h = h + F.linear(a, self.non_block_cpu[p + "attn.to_out.0.weight"].float())
            n2 = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.cfg.norm_eps) * self.non_block_cpu[p + "norm2.weight"].float()
            up, gate = F.linear(n2, self.non_block_cpu[p + "ff.net.0.proj.weight"].float()).chunk(2, dim=-1)
            h = h + F.linear(up * F.silu(gate), self.non_block_cpu[p + "ff.net.2.weight"].float())
        return h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.cfg.final_norm_eps) * self.non_block_cpu["token_refiner.final_norm.weight"].float()

    def _clear_layout_cache(self) -> None:
        for attr in ("_cos_tt", "_sin_tt", "_adaln_idx_tt"):
            t = getattr(self, attr, None)
            if t is not None:
                ttnn.deallocate(t)
                setattr(self, attr, None)
        self._layout_cache_key = None
        self._route_plan = None

    def _ensure_layout_cache(self, layout: PackedSequenceLayout) -> None:
        key = (
            layout.sequence_length,
            layout.padded_length,
            int(layout.text_indices.numel()),
            int(layout.audio_indices.numel()),
            layout.num_latent_frames,
            layout.latent_h,
            layout.latent_w,
        )
        if self._layout_cache_key == key and self._cos_tt is not None:
            return
        self._clear_layout_cache()
        cos_hs, sin_hs = compute_3d_rope(layout.position_ids, self.cfg.rope_freq_dim, self.cfg.rope_theta)
        cos_i, sin_i = prepare_interleaved_rope_tables(cos_hs, sin_hs, self.cfg.attention_head_dim)
        self._cos_tt = ttnn.from_torch(
            cos_i.to(torch.bfloat16).reshape(1, 1, layout.padded_length, -1),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self._sin_tt = ttnn.from_torch(
            sin_i.to(torch.bfloat16).reshape(1, 1, layout.padded_length, -1),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self._adaln_idx_tt = ttnn.from_torch(
            layout.adaln_indices.to(torch.int32).reshape(1, layout.padded_length),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        if self.bh_kernels is not None:
            self._route_plan = build_t2va_route_plan(layout)
        self._layout_cache_key = key

    @torch.no_grad()
    def forward(
        self,
        video_tokens: torch.Tensor,   # [1, V, 96]
        audio_tokens: torch.Tensor,   # [1, A*2, 32]
        text_tokens: torch.Tensor,    # [1, L, 5120]
        layout: PackedSequenceLayout,
        timestep: torch.Tensor,       # [2] (video_t, audio_t)
        endpoint: torch.Tensor,       # [2] (video_r, audio_r)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.time_embedder is not None
        # Input projections on CPU (tiny, <20 ms)
        v_emb = F.linear(video_tokens.float(), self.non_block_cpu["proj_in.weight"].float(), self.non_block_cpu["proj_in.bias"].float())
        a_emb = F.linear(audio_tokens.float(), self.non_block_cpu["audio_proj_in.weight"].float(), self.non_block_cpu["audio_proj_in.bias"].float())
        t_emb = F.linear(text_tokens.float(), self.non_block_cpu["context_embedder.weight"].float(), self.non_block_cpu["context_embedder.bias"].float())
        t_emb = self._run_token_refiner_cpu(t_emb)

        packed = torch.zeros((1, layout.padded_length, self.cfg.hidden_size), dtype=torch.bfloat16)
        packed[:, layout.text_indices] = t_emb.to(torch.bfloat16)
        packed[:, layout.audio_indices] = a_emb.to(torch.bfloat16)
        packed[:, layout.video_indices] = v_emb.to(torch.bfloat16)

        self._ensure_layout_cache(layout)
        assert self._cos_tt is not None and self._sin_tt is not None and self._adaln_idx_tt is not None

        temb = self.time_embedder(timestep, endpoint)
        hidden = ttnn.from_torch(packed.unsqueeze(0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        sigma_v = float(timestep[0].item())
        use_sparse_step = (
            self.bh_kernels is not None
            and self._route_plan is not None
            and should_use_sparse_step(layout.padded_length, sigma_v, self.attn_mode)
        )
        sparse_ctx_early: dict[str, Any] | None = None
        sparse_ctx_mid: dict[str, Any] | None = None
        if use_sparse_step:
            from .bh_kernels import adaptive_delta_logit_for_plan, adaptive_k_min_for_plan

            plan = self._route_plan
            assert plan is not None
            k_early = int(plan["k_early"])
            k_mid = int(plan["k_mid"])
            delta_raw = float(adaptive_delta_logit_for_plan(plan)) * (self.cfg.attention_head_dim ** 0.5)
            sparse_ctx_early = {
                "bh_kernels": self.bh_kernels,
                "s_logical": int(layout.sequence_length),
                "k_active": k_early,
                "ck_lofi": self.mm_lofi_cfg,
                "plan": plan,
                "adaptive_k_min": int(adaptive_k_min_for_plan(plan, k_early)),
                "adaptive_delta_raw": delta_raw,
            }
            sparse_ctx_mid = {
                "bh_kernels": self.bh_kernels,
                "s_logical": int(layout.sequence_length),
                "k_active": k_mid,
                "ck_lofi": self.mm_lofi_cfg,
                "plan": plan,
                "adaptive_k_min": int(adaptive_k_min_for_plan(plan, k_mid)),
                "adaptive_delta_raw": delta_raw,
            }

        # Bookends: blocks[0,1,-2,-1] keep HiFi2 matmuls; outer bookends [0,-1] ALWAYS stay 100% dense SDPA
        mm_bookends = {self.cfg.kept_blocks[0], self.cfg.kept_blocks[1], self.cfg.kept_blocks[-2], self.cfg.kept_blocks[-1]}
        sdpa_bookends = {self.cfg.kept_blocks[0], self.cfg.kept_blocks[-1]}
        early_sparse_cutoff = self.cfg.kept_blocks[min(5, len(self.cfg.kept_blocks) - 1)]

        for blk in self.blocks:
            blk_mm_cfg = self.mm_cfg if (self.profile == "bf16" or blk.block_idx in mm_bookends) else self.mm_lofi_cfg
            blk_sparse = None
            if use_sparse_step and blk.block_idx not in sdpa_bookends:
                blk_sparse = sparse_ctx_early if blk.block_idx <= early_sparse_cutoff else sparse_ctx_mid
            nxt = blk.forward(
                hidden,
                temb,
                self._adaln_idx_tt,
                self._cos_tt,
                self._sin_tt,
                self.rot_mat_tt,
                blk_mm_cfg,
                self.sdpa_cfg,
                self.sdpa_prog_cfg,
                rmsnorm_cfg=self.rmsnorm_cfg,
                sparse_ctx=blk_sparse,
            )
            ttnn.deallocate(hidden)
            hidden = nxt

        # Output norm + heads on CPU (16 ms)
        out_cpu = ttnn.to_torch(hidden).reshape(1, layout.padded_length, self.cfg.hidden_size).float()
        ttnn.deallocate(hidden)

        norm_out_mod = F.linear(F.silu(temb), self.non_block_cpu["norm_out.linear.weight"].float(), self.non_block_cpu["norm_out.linear.bias"].float())
        shift_o, scale_o = norm_out_mod.chunk(2, dim=-1)
        shift_row = shift_o.index_select(0, layout.timestep_indices).unsqueeze(0)
        scale_row = scale_o.index_select(0, layout.timestep_indices).unsqueeze(0)
        out_norm = out_cpu * torch.rsqrt(out_cpu.pow(2).mean(-1, keepdim=True) + self.cfg.final_norm_eps) * self.non_block_cpu["norm_out.norm.weight"].float()
        out_norm = out_norm * (1.0 + scale_row) + shift_row

        v_out = F.linear(out_norm[:, layout.video_indices], self.non_block_cpu["proj_out.weight"].float(), self.non_block_cpu["proj_out.bias"].float())
        a_out = F.linear(out_norm[:, layout.audio_indices], self.non_block_cpu["audio_proj_out.weight"].float(), self.non_block_cpu["audio_proj_out.bias"].float())
        return v_out, a_out

    def deallocate(self) -> None:
        self._clear_layout_cache()
        if self.bh_kernels is not None:
            self.bh_kernels.close()
            self.bh_kernels = None
        for blk in self.blocks:
            blk.deallocate()
        ttnn.deallocate(self.rot_mat_tt)
