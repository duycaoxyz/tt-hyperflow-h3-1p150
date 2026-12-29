#!/usr/bin/env python3
"""Phase 2 silicon verification: 1x Blackhole p150a SeedVR2-3B block parity & DRAM fit."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

CACHE_ROOT = Path(os.environ.get("HYPERFLOW_CACHE_DIR", "/mnt/t7-hot/hyperflow-h3-p150a/cache"))
CACHE_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TT_METAL_CACHE_PATH", str(CACHE_ROOT / "tt-metal-cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_ROOT))
os.environ.setdefault("TMPDIR", str(CACHE_ROOT / "tmp"))

import torch
from safetensors import safe_open
import ttnn

from hyperflow_h3.tt_seedvr2 import TTLinearOp, TTSwiGLUMLP


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    x = a.detach().float().flatten()
    y = b.detach().float().flatten()
    x = x - x.mean()
    y = y - y.mean()
    return float(torch.dot(x, y) / (x.norm() * y.norm() + 1e-12))


def main() -> int:
    ckpt = "/root/t7/comfyui/models/diffusion_models/seedvr2_3b_fp16.safetensors"
    device = ttnn.open_device(device_id=0, l1_small_size=16384)
    try:
        mm_cfg = ttnn.init_device_compute_kernel_config(
            device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True,
        )
        # 1. Parity test on Block 0 real SeedVR2-3B weights (QKV + Fused SwiGLU MLP)
        with safe_open(ckpt, framework="pt", device="cpu") as f:
            qkv_w = f.get_tensor("blocks.0.attn.proj_qkv.vid.weight")
            mlp_in = f.get_tensor("blocks.0.mlp.vid.proj_in.weight")
            mlp_gate = f.get_tensor("blocks.0.mlp.vid.proj_in_gate.weight")
            mlp_out = f.get_tensor("blocks.0.mlp.vid.proj_out.weight")

        torch.manual_seed(0)
        x = torch.randn(512, 2560, dtype=torch.float32) * 0.1
        ref_qkv = torch.nn.functional.linear(x, qkv_w.float())
        ref_mlp = torch.nn.functional.linear(
            torch.nn.functional.linear(x, mlp_in.float()) * torch.nn.functional.silu(torch.nn.functional.linear(x, mlp_gate.float())),
            mlp_out.float(),
        )

        tt_qkv = TTLinearOp(qkv_w, None, device, mm_cfg, dtype=ttnn.bfloat8_b)
        tt_mlp = TTSwiGLUMLP(mlp_in, mlp_gate, mlp_out, device, mm_cfg, dtype=ttnn.bfloat8_b)

        t0 = time.perf_counter()
        out_qkv = tt_qkv(x)
        out_mlp = tt_mlp(x)
        ttnn.synchronize_device(device)
        dt_b0 = time.perf_counter() - t0

        qkv_pcc = pcc(ref_qkv, out_qkv)
        mlp_pcc = pcc(ref_mlp, out_mlp)
        tt_qkv.deallocate()
        tt_mlp.deallocate()

        # 2. Full 32-block DRAM residency test (~2.6 GiB BFP8 on 1x p150a)
        t_load0 = time.perf_counter()
        handles = []
        with safe_open(ckpt, framework="pt", device="cpu") as f:
            keys = set(f.keys())
            for b in range(32):
                p = f"blocks.{b}."
                br = "vid" if f"{p}attn.proj_qkv.vid.weight" in keys else "all"
                handles.append(TTLinearOp(f.get_tensor(f"{p}attn.proj_qkv.{br}.weight"), None, device, mm_cfg, dtype=ttnn.bfloat8_b))
                handles.append(TTLinearOp(f.get_tensor(f"{p}attn.proj_out.{br}.weight"), f.get_tensor(f"{p}attn.proj_out.{br}.bias"), device, mm_cfg, dtype=ttnn.bfloat8_b))
                handles.append(TTSwiGLUMLP(
                    f.get_tensor(f"{p}mlp.{br}.proj_in.weight"),
                    f.get_tensor(f"{p}mlp.{br}.proj_in_gate.weight"),
                    f.get_tensor(f"{p}mlp.{br}.proj_out.weight"),
                    device, mm_cfg, dtype=ttnn.bfloat8_b,
                ))
        load_s = time.perf_counter() - t_load0

        # Timed 32-block MLP+QKV+Out pass for 4K latent tile (S=1024 tokens)
        x_4k = torch.randn(1024, 2560, dtype=torch.bfloat16) * 0.1
        t_run0 = time.perf_counter()
        h = x_4k
        for b in range(32):
            _ = handles[3 * b](h)
            h = handles[3 * b + 1](h)
            h = handles[3 * b + 2](h)
        ttnn.synchronize_device(device)
        run_s = time.perf_counter() - t_run0

        for obj in handles:
            obj.deallocate()

        res = {
            "model": "SeedVR2-3B",
            "blocks": 32,
            "dtype": "bfp8",
            "qkv_pcc": round(qkv_pcc, 6),
            "mlp_pcc": round(mlp_pcc, 6),
            "load_32blk_s": round(load_s, 2),
            "pass_1024tok_32blk_s": round(run_s, 2),
        }
        print(json.dumps(res))
    finally:
        ttnn.close_device(device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
