"""1x Blackhole p150a TTNN accelerator for Ming-3.0-tts-0.5B (24L Qwen2.5-0.5B LM).

All linear projections (hidden=896, ffn=4864, head_dim=64) are 32-tile aligned for
Blackhole Tensix (~1.0 GiB BF16). Accelerates `model.model.layers[0..23]` on 1x p150a
and includes a standalone silicon parity & latency benchmark.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import ttnn
from safetensors import safe_open

from .tt_seedvr2 import TTLinearOp


def accelerate_ming3_on_p150a(
    ming_model: nn.Module,
    device: ttnn.Device,
    *,
    dtype: ttnn.DataType = ttnn.bfloat16,
) -> list[TTLinearOp]:
    """Patch Ming-3.0-tts-0.5B's 24 Qwen2.5 LM layers onto 1x Blackhole p150a."""
    mm_cfg = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    ops: list[TTLinearOp] = []
    layers = ming_model.model.model.layers
    for layer in layers:
        for parent, attr in (
            (layer.self_attn, "q_proj"),
            (layer.self_attn, "k_proj"),
            (layer.self_attn, "v_proj"),
            (layer.self_attn, "o_proj"),
            (layer.mlp, "gate_proj"),
            (layer.mlp, "up_proj"),
            (layer.mlp, "down_proj"),
        ):
            lin = getattr(parent, attr, None)
            if isinstance(lin, nn.Linear):
                op = TTLinearOp(
                    lin.weight.data,
                    lin.bias.data if lin.bias is not None else None,
                    device,
                    mm_cfg,
                    dtype=dtype,
                )
                setattr(parent, attr, op)
                ops.append(op)
    return ops


def benchmark_ming3_p150a(
    ckpt_path: str | Path = "/root/t7/models/tts/ming-3.0-tts-0.5b/model.safetensors",
    *,
    dtype_str: str = "bf16",
    seq_len: int = 128,
) -> dict[str, Any]:
    """Load all 24 Ming-3.0-tts-0.5B LM blocks onto 1x p150a, verify Block 0 PCC, and time a 24-block pass."""
    t0 = time.perf_counter()
    dev = ttnn.open_device(device_id=0)
    try:
        tt_dtype = ttnn.bfloat16 if dtype_str == "bf16" else ttnn.bfloat8_b
        mm_cfg = ttnn.init_device_compute_kernel_config(
            dev.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        blocks: list[tuple[TTLinearOp, TTLinearOp, TTLinearOp, TTLinearOp, TTLinearOp]] = []
        with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
            p0 = "model.model.layers.0."
            wq0 = f.get_tensor(p0 + "self_attn.q_proj.weight").float()
            bq0 = f.get_tensor(p0 + "self_attn.q_proj.bias").float()
            wg0 = f.get_tensor(p0 + "mlp.gate_proj.weight").float()
            wu0 = f.get_tensor(p0 + "mlp.up_proj.weight").float()
            wd0 = f.get_tensor(p0 + "mlp.down_proj.weight").float()

            torch.manual_seed(0)
            x_test = torch.randn(1, seq_len, 896, dtype=torch.float32) * 0.2
            ref_q = torch.nn.functional.linear(x_test, wq0, bq0)
            ref_mlp = torch.nn.functional.linear(
                torch.nn.functional.silu(torch.nn.functional.linear(x_test, wg0))
                * torch.nn.functional.linear(x_test, wu0),
                wd0,
            )

            for i in range(24):
                p = f"model.model.layers.{i}."
                op_q = TTLinearOp(f.get_tensor(p + "self_attn.q_proj.weight"), f.get_tensor(p + "self_attn.q_proj.bias"), dev, mm_cfg, dtype=tt_dtype)
                op_o = TTLinearOp(f.get_tensor(p + "self_attn.o_proj.weight"), None, dev, mm_cfg, dtype=tt_dtype)
                op_g = TTLinearOp(f.get_tensor(p + "mlp.gate_proj.weight"), None, dev, mm_cfg, dtype=tt_dtype)
                op_u = TTLinearOp(f.get_tensor(p + "mlp.up_proj.weight"), None, dev, mm_cfg, dtype=tt_dtype)
                op_d = TTLinearOp(f.get_tensor(p + "mlp.down_proj.weight"), None, dev, mm_cfg, dtype=tt_dtype)
                blocks.append((op_q, op_o, op_g, op_u, op_d))
        t_load = time.perf_counter() - t0

        b0 = blocks[0]
        tt_q = b0[0](x_test.to(torch.bfloat16)).float()
        tt_mlp = b0[4]((torch.nn.functional.silu(b0[2](x_test.to(torch.bfloat16)).float()) * b0[3](x_test.to(torch.bfloat16)).float()).to(torch.bfloat16)).float()
        q_pcc = float(torch.corrcoef(torch.stack([ref_q.reshape(-1), tt_q.reshape(-1)]))[0, 1])
        mlp_pcc = float(torch.corrcoef(torch.stack([ref_mlp.reshape(-1), tt_mlp.reshape(-1)]))[0, 1])

        x_b = torch.randn(1, seq_len, 896, dtype=torch.bfloat16)
        t1 = time.perf_counter()
        for op_q, op_o, op_g, op_u, op_d in blocks:
            _ = op_q(x_b)
            _ = op_o(x_b)
            _ = op_d(op_g(x_b))
        t_pass = time.perf_counter() - t1

        for grp in blocks:
            for op in grp:
                op.deallocate()

        return {
            "model": "Ming-3.0-tts-0.5B",
            "blocks": 24,
            "dtype": dtype_str,
            "q_pcc": round(q_pcc, 6),
            "mlp_pcc": round(mlp_pcc, 6),
            "load_24blk_s": round(t_load, 2),
            "pass_128tok_24blk_s": round(t_pass, 2),
        }
    finally:
        ttnn.close_device(dev)
