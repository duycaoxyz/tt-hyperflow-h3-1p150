"""Phase 4 (Images): 1x Blackhole p150a FLUX 3 Image Klein 5.6B local checkpoint loader & verifier.

Loads CT 104's existing `flux3-image-klein-int8-convrot.safetensors` directly (zero HF login)
by dequantizing per-row INT8 weights (`weight.float() * weight_scale`) to BFP8 on 1x p150a.
Supports all 5 image mode blocks + 28 joint single blocks (33 blocks, dim=3072, ffn=9216).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
import ttnn
from safetensors import safe_open

from .tt_seedvr2 import TTLinearOp


def _dequant_row(f: Any, prefix: str) -> torch.Tensor:
    w = f.get_tensor(prefix + ".weight")
    sc_key = prefix + ".weight_scale"
    if sc_key in f.keys():
        return (w.float() * f.get_tensor(sc_key).float()).to(torch.bfloat16)
    return w.to(torch.bfloat16)


def benchmark_flux3_local_p150a(
    ckpt_path: str | Path = "/root/t7/comfyui/models/diffusion_models/flux3-image-klein-int8-convrot.safetensors",
    *,
    dtype_str: str = "bfp8",
    seq_len: int = 1024,
) -> dict[str, Any]:
    """Load all 28 joint single_blocks + 5 image mode_blocks (33 blocks) onto 1x p150a, verify parity, and time a full pass."""
    t0 = time.perf_counter()
    dev = ttnn.open_device(device_id=0)
    try:
        tt_dtype = ttnn.bfloat8_b if dtype_str == "bfp8" else ttnn.bfloat16
        mm_cfg = ttnn.init_device_compute_kernel_config(
            dev.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        blocks_ops: list[tuple[TTLinearOp, TTLinearOp, TTLinearOp, TTLinearOp]] = []
        with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
            # Reference Block 0 CPU parity
            w_qkv0 = _dequant_row(f, "single_blocks.0.qkv").float()
            w_mlp_in0 = _dequant_row(f, "single_blocks.0.mlp_in").float()
            w_mlp_out0 = _dequant_row(f, "single_blocks.0.mlp_out").float()

            torch.manual_seed(0)
            x_test = torch.randn(1, 128, 3072, dtype=torch.float32) * 0.2
            ref_qkv = torch.nn.functional.linear(x_test, w_qkv0)
            h_cpu = torch.nn.functional.linear(x_test, w_mlp_in0)
            g, u = h_cpu.chunk(2, dim=-1)
            ref_mlp = torch.nn.functional.linear(torch.nn.functional.silu(g) * u, w_mlp_out0)

            prefixes = [f"content_mode_blocks.image.{i}" for i in range(5)] + [
                f"single_blocks.{i}" for i in range(28)
            ]
            for p in prefixes:
                op_qkv = TTLinearOp(_dequant_row(f, f"{p}.qkv"), None, dev, mm_cfg, dtype=tt_dtype)
                op_out = TTLinearOp(_dequant_row(f, f"{p}.attn_out"), None, dev, mm_cfg, dtype=tt_dtype)
                op_in = TTLinearOp(_dequant_row(f, f"{p}.mlp_in"), None, dev, mm_cfg, dtype=tt_dtype)
                op_mout = TTLinearOp(_dequant_row(f, f"{p}.mlp_out"), None, dev, mm_cfg, dtype=tt_dtype)
                blocks_ops.append((op_qkv, op_out, op_in, op_mout))
        t_load = time.perf_counter() - t0

        # Verify single_blocks.0 (index 5) PCC
        sb0 = blocks_ops[5]
        tt_qkv = sb0[0](x_test.to(torch.bfloat16)).float()
        tt_in = sb0[2](x_test.to(torch.bfloat16)).float()
        tg, tu = tt_in.chunk(2, dim=-1)
        tt_mlp = sb0[3]((torch.nn.functional.silu(tg) * tu).to(torch.bfloat16)).float()
        qkv_pcc = float(torch.corrcoef(torch.stack([ref_qkv.reshape(-1), tt_qkv.reshape(-1)]))[0, 1])
        mlp_pcc = float(torch.corrcoef(torch.stack([ref_mlp.reshape(-1), tt_mlp.reshape(-1)]))[0, 1])

        # Time a full 33-block pass at 1K image token count (1024 tokens)
        x_bench = torch.randn(1, seq_len, 3072, dtype=torch.bfloat16)
        t1 = time.perf_counter()
        for op_qkv, op_out, op_in, op_mout in blocks_ops:
            _ = op_qkv(x_bench)
            _ = op_out(x_bench)
            h = op_in(x_bench)
            _ = op_mout(h[..., :9216])
        t_pass = time.perf_counter() - t1

        for grp in blocks_ops:
            for op in grp:
                op.deallocate()

        return {
            "model": "FLUX-3-Image-Klein-5.6B",
            "blocks": len(blocks_ops),
            "dtype": dtype_str,
            "qkv_pcc": round(qkv_pcc, 6),
            "mlp_pcc": round(mlp_pcc, 6),
            "load_33blk_s": round(t_load, 2),
            "pass_1024tok_33blk_s": round(t_pass, 2),
        }
    finally:
        ttnn.close_device(dev)
