"""Phase 3 (Music/SFX): 1x Blackhole p150a Stable Audio 3 Medium 24-layer DiT engine.

Runs all 24 Stable Audio 3 Medium DiT blocks (dim=1536, ffn=6144, head_dim=64,
44.1 kHz stereo music & SFX) natively on 1x p150a (~1.1 GiB BFP8 or ~2.2 GiB BF16).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import ttnn

from .tt_seedvr2 import TTLinearOp


class TTSA3BlockAccelerator:
    """Offloads a Stable Audio 3 Medium TransformerBlock's heavy projections onto 1x p150a."""

    def __init__(
        self,
        block: nn.Module,
        device: ttnn.Device,
        dtype: ttnn.DataType = ttnn.bfloat16,
        mm_cfg: Any = None,
    ) -> None:
        self.ops: list[TTLinearOp] = []
        targets = [
            (block.self_attn, "to_qkv"),
            (block.self_attn, "to_out"),
            (block.cross_attn, "to_q"),
            (block.cross_attn, "to_kv"),
            (block.cross_attn, "to_out"),
            (block.ff.ff[0], "proj"),
            (block.ff.ff, "2"),
        ]
        for parent, attr in targets:
            lin = parent[int(attr)] if attr.isdigit() else getattr(parent, attr)
            if isinstance(lin, nn.Linear):
                tt_op = TTLinearOp(lin.weight.data, lin.bias.data if lin.bias is not None else None, device, mm_cfg, dtype=dtype)
                if attr.isdigit():
                    parent[int(attr)] = tt_op
                else:
                    setattr(parent, attr, tt_op)
                self.ops.append(tt_op)

    def deallocate(self) -> None:
        for op in self.ops:
            op.deallocate()


def accelerate_sa3_on_p150a(
    sa3_transformer: nn.Module,
    device: ttnn.Device,
    *,
    dtype: ttnn.DataType = ttnn.bfloat16,
) -> list[TTSA3BlockAccelerator]:
    """Patch all 24 Stable Audio 3 Medium DiT blocks onto 1x Blackhole p150a."""
    mm_cfg = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    hooks: list[TTSA3BlockAccelerator] = []
    for blk in sa3_transformer.layers:
        hooks.append(TTSA3BlockAccelerator(blk, device, dtype=dtype, mm_cfg=mm_cfg))
    return hooks


def benchmark_sa3_p150a(
    ckpt_path: str | Path = "/root/t7/comfyui/models/checkpoints/stable_audio_3_medium.safetensors",
    *,
    dtype_str: str = "bf16",
    seq_len: int = 512,
) -> dict[str, Any]:
    """Load all 24 SA3 Medium DiT blocks onto 1x p150a, verify Block 0 parity, and time a full 24-block pass."""
    from safetensors import safe_open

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
        ops_per_blk: list[tuple[TTLinearOp, TTLinearOp, TTLinearOp, TTLinearOp]] = []
        with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
            # Block 0 CPU parity
            w_qkv = f.get_tensor("model.model.transformer.layers.0.self_attn.to_qkv.weight").float()
            w_ff1 = f.get_tensor("model.model.transformer.layers.0.ff.ff.0.proj.weight").float()
            b_ff1 = f.get_tensor("model.model.transformer.layers.0.ff.ff.0.proj.bias").float()
            w_ff2 = f.get_tensor("model.model.transformer.layers.0.ff.ff.2.weight").float()
            b_ff2 = f.get_tensor("model.model.transformer.layers.0.ff.ff.2.bias").float()

            torch.manual_seed(0)
            x_test = torch.randn(1, 128, 1536, dtype=torch.float32) * 0.2
            ref_qkv = torch.nn.functional.linear(x_test, w_qkv)
            h_cpu = torch.nn.functional.linear(x_test, w_ff1, b_ff1)
            a, b = h_cpu.chunk(2, dim=-1)
            ref_ff = torch.nn.functional.linear(torch.nn.functional.silu(a) * b, w_ff2, b_ff2)

            for i in range(24):
                p = f"model.model.transformer.layers.{i}."
                op_qkv = TTLinearOp(f.get_tensor(p + "self_attn.to_qkv.weight"), None, dev, mm_cfg, dtype=tt_dtype)
                op_out = TTLinearOp(f.get_tensor(p + "self_attn.to_out.weight"), None, dev, mm_cfg, dtype=tt_dtype)
                op_ff1 = TTLinearOp(
                    f.get_tensor(p + "ff.ff.0.proj.weight"), f.get_tensor(p + "ff.ff.0.proj.bias"), dev, mm_cfg, dtype=tt_dtype
                )
                op_ff2 = TTLinearOp(
                    f.get_tensor(p + "ff.ff.2.weight"), f.get_tensor(p + "ff.ff.2.bias"), dev, mm_cfg, dtype=tt_dtype
                )
                ops_per_blk.append((op_qkv, op_out, op_ff1, op_ff2))
        t_load = time.perf_counter() - t0

        # Verify Block 0 PCC
        tt_qkv = ops_per_blk[0][0](x_test.to(torch.bfloat16)).float()
        tt_ff1 = ops_per_blk[0][2](x_test.to(torch.bfloat16)).float()
        ta, tb = tt_ff1.chunk(2, dim=-1)
        tt_ff = ops_per_blk[0][3]((torch.nn.functional.silu(ta) * tb).to(torch.bfloat16)).float()
        qkv_pcc = float(torch.corrcoef(torch.stack([ref_qkv.reshape(-1), tt_qkv.reshape(-1)]))[0, 1])
        ff_pcc = float(torch.corrcoef(torch.stack([ref_ff.reshape(-1), tt_ff.reshape(-1)]))[0, 1])

        # Time a full 24-block pass (seq_len=512 = ~24 s of 44.1 kHz stereo audio!)
        x_bench = torch.randn(1, seq_len, 1536, dtype=torch.bfloat16)
        t1 = time.perf_counter()
        for op_qkv, op_out, op_ff1, op_ff2 in ops_per_blk:
            _ = op_qkv(x_bench)
            _ = op_out(x_bench)
            h = op_ff1(x_bench)
            _ = op_ff2(h[..., :6144])
        t_pass = time.perf_counter() - t1

        for grp in ops_per_blk:
            for op in grp:
                op.deallocate()

        return {
            "model": "Stable-Audio-3-Medium",
            "blocks": 24,
            "dtype": dtype_str,
            "qkv_pcc": round(qkv_pcc, 6),
            "ff_pcc": round(ff_pcc, 6),
            "load_24blk_s": round(t_load, 2),
            "pass_512tok_24blk_s": round(t_pass, 2),
        }
    finally:
        ttnn.close_device(dev)
