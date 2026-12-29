"""Standalone 1x Blackhole p150a (32 GB) SeedVR2-3B 4K Diffusion Upscaler.

Offloads all 32 NaMMSRTransformerBlock heavy video GEMMs (proj_qkv, proj_out, SwiGLU MLP)
onto Blackhole Tensix in BFP8 (~3.4 GiB DRAM, 32-tile aligned: 2560, 7680, 6912) while
preserving exact 3D Swin windowing, RoPE, AdaSingle, EMA VAE, and wavelet color-fix.
Zero 7900 XTX / CUDA dependency.
"""

from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

import ttnn

TILE = 32


class TTLinearOp(nn.Module):
    """Drop-in nn.Linear replacement executing matmul on 1x Blackhole p150a (BFP8/BF16)."""

    def __init__(
        self,
        weight_out_in: torch.Tensor,
        bias: torch.Tensor | None,
        device: ttnn.Device,
        mm_cfg: Any,
        dtype: ttnn.DataType = ttnn.bfloat8_b,
    ) -> None:
        super().__init__()
        self.device = device
        self.mm_cfg = mm_cfg
        self.in_features = int(weight_out_in.shape[1])
        self.out_features = int(weight_out_in.shape[0])
        w_t = weight_out_in.detach().t().contiguous().to(torch.bfloat16).unsqueeze(0).unsqueeze(0)
        self.w_tt = ttnn.from_torch(
            w_t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        self.bias_cpu = bias.detach().float().contiguous() if bias is not None else None

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        m = int(x.numel() // self.in_features)
        x2d = x.reshape(m, self.in_features).to(torch.bfloat16).contiguous()
        m_pad = ((m + TILE - 1) // TILE) * TILE
        if m_pad > m:
            x2d = F.pad(x2d, (0, 0, 0, m_pad - m))
        x_tt = ttnn.from_torch(
            x2d.unsqueeze(0).unsqueeze(0),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        y_tt = ttnn.matmul(x_tt, self.w_tt, compute_kernel_config=self.mm_cfg)
        ttnn.deallocate(x_tt)
        y = ttnn.to_torch(y_tt).reshape(m_pad, self.out_features)[:m].float()
        ttnn.deallocate(y_tt)
        if self.bias_cpu is not None:
            y = y + self.bias_cpu
        return y.reshape(*orig_shape[:-1], self.out_features).to(orig_dtype)

    def deallocate(self) -> None:
        ttnn.deallocate(self.w_tt)


class TTSwiGLUMLP(nn.Module):
    """Fused 1x p150a SwiGLU MLP (proj_in + proj_in_gate + silu*mul + proj_out all on device)."""

    def __init__(
        self,
        proj_in_w: torch.Tensor,
        proj_gate_w: torch.Tensor,
        proj_out_w: torch.Tensor,
        device: ttnn.Device,
        mm_cfg: Any,
        dtype: ttnn.DataType = ttnn.bfloat8_b,
        chunk_tokens: int = 4096,
    ) -> None:
        super().__init__()
        self.device = device
        self.mm_cfg = mm_cfg
        self.in_features = int(proj_in_w.shape[1])
        self.out_features = int(proj_out_w.shape[0])
        self.chunk_tokens = chunk_tokens

        def _up(w: torch.Tensor) -> ttnn.Tensor:
            return ttnn.from_torch(
                w.detach().t().contiguous().to(torch.bfloat16).unsqueeze(0).unsqueeze(0),
                dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        self.w_in = _up(proj_in_w)
        self.w_gate = _up(proj_gate_w)
        self.w_out = _up(proj_out_w)

    def _run_chunk(self, x2d: torch.Tensor) -> torch.Tensor:
        m = x2d.shape[0]
        m_pad = ((m + TILE - 1) // TILE) * TILE
        if m_pad > m:
            x2d = F.pad(x2d, (0, 0, 0, m_pad - m))
        x_tt = ttnn.from_torch(
            x2d.to(torch.bfloat16).unsqueeze(0).unsqueeze(0),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        up = ttnn.matmul(x_tt, self.w_in, compute_kernel_config=self.mm_cfg)
        gate = ttnn.matmul(x_tt, self.w_gate, compute_kernel_config=self.mm_cfg)
        ttnn.deallocate(x_tt)
        g_act = ttnn.silu(gate)
        ttnn.deallocate(gate)
        hid = ttnn.mul(up, g_act)
        ttnn.deallocate(up)
        ttnn.deallocate(g_act)
        out_tt = ttnn.matmul(hid, self.w_out, compute_kernel_config=self.mm_cfg)
        ttnn.deallocate(hid)
        y = ttnn.to_torch(out_tt).reshape(m_pad, self.out_features)[:m]
        ttnn.deallocate(out_tt)
        return y

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        m = int(x.numel() // self.in_features)
        x2d = x.reshape(m, self.in_features).contiguous()
        if m <= self.chunk_tokens:
            y = self._run_chunk(x2d)
        else:
            parts = [self._run_chunk(x2d[s : s + self.chunk_tokens]) for s in range(0, m, self.chunk_tokens)]
            y = torch.cat(parts, dim=0)
        return y.reshape(*orig_shape[:-1], self.out_features).to(orig_dtype)

    def deallocate(self) -> None:
        for t in (self.w_in, self.w_gate, self.w_out):
            ttnn.deallocate(t)


def accelerate_seedvr2_on_p150a(
    nadit: nn.Module,
    device: ttnn.Device,
    *,
    dtype: ttnn.DataType = ttnn.bfloat8_b,
) -> tuple[list[Any], float]:
    """Patch all 32 SeedVR2-3B NaMMSRTransformerBlocks to execute video QKV/Out/MLP on 1x p150a."""
    t0 = time.perf_counter()
    mm_cfg = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    handles: list[Any] = []
    for blk in nadit.blocks:
        # Blocks 0..9 use separate .vid/.txt; blocks 10..31 use .all (shared_weights=True)
        qkv_attr = "all" if blk.attn.proj_qkv.shared_weights else "vid"
        qkv_v = getattr(blk.attn.proj_qkv, qkv_attr)
        tt_qkv = TTLinearOp(qkv_v.weight, qkv_v.bias, device, mm_cfg, dtype=dtype)
        setattr(blk.attn.proj_qkv, qkv_attr, tt_qkv)
        handles.append(tt_qkv)

        out_attr = "all" if blk.attn.proj_out.shared_weights else "vid"
        out_v = getattr(blk.attn.proj_out, out_attr)
        tt_out = TTLinearOp(out_v.weight, out_v.bias, device, mm_cfg, dtype=dtype)
        setattr(blk.attn.proj_out, out_attr, tt_out)
        handles.append(tt_out)

        mlp_attr = "all" if blk.mlp.shared_weights else "vid"
        mlp_v = getattr(blk.mlp, mlp_attr)
        tt_mlp = TTSwiGLUMLP(
            mlp_v.proj_in.weight,
            mlp_v.proj_in_gate.weight,
            mlp_v.proj_out.weight,
            device,
            mm_cfg,
            dtype=dtype,
        )
        setattr(blk.mlp, mlp_attr, tt_mlp)
        handles.append(tt_mlp)

    return handles, time.perf_counter() - t0
