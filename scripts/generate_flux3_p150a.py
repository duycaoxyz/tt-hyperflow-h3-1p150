#!/usr/bin/env python3
"""End-to-end 1x Blackhole p150a FLUX 3 Image Klein (.png) generator (T2I + multi-ref I2I).

Loads CT 104's local FLUX 3 Image Klein weights (zero HF login, zero 7900 XTX):
  - Diffusion model: /root/t7/comfyui/models/diffusion_models/flux3-image-klein-int8-convrot.safetensors
  - Text encoder:    /root/t7/comfyui/models/text_encoders/flux3-klein-te-heretic-bf16.safetensors
  - VAE:             /root/t7/comfyui/models/vae/flux2-vae.safetensors
Accelerates all 33 DiT blocks (5 image mode + 28 single joint blocks) onto 1x p150a in BFP8.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

COMFY_ROOT = "/root/t7/comfyui/app"
if COMFY_ROOT not in sys.path:
    sys.path.insert(0, COMFY_ROOT)

import importlib.machinery
import types
import ttnn
# Stub torchvision for ComfyUI's unused cosmos/sam3 imports (avoids ABI mismatch with torch 2.16+cpu)
if "torchvision" not in sys.modules:
    _tv = types.ModuleType("torchvision")
    _tv.__path__ = []
    _tv.__spec__ = importlib.machinery.ModuleSpec("torchvision", None)
    _tv.transforms = types.ModuleType("torchvision.transforms")
    _tv.transforms.functional = types.ModuleType("torchvision.transforms.functional")
    _tv.ops = types.ModuleType("torchvision.ops")
    _tv.ops.roi_align = None
    sys.modules["torchvision"] = _tv
    sys.modules["torchvision.transforms"] = _tv.transforms
    sys.modules["torchvision.transforms.functional"] = _tv.transforms.functional
    sys.modules["torchvision.ops"] = _tv.ops
import comfy.cli_args
comfy.cli_args.args.cpu = True
import comfy.ops
import comfy.sample
import comfy.sd
import comfy.utils

from hyperflow_h3.tt_seedvr2 import TTLinearOp


def _patch_flux3_blocks_to_p150a(diffusion_model: nn.Module, dev: ttnn.Device, dtype: ttnn.DataType) -> list[TTLinearOp]:
    mm_cfg = ttnn.init_device_compute_kernel_config(
        dev.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    ops: list[TTLinearOp] = []
    block_lists = []
    if hasattr(diffusion_model, "single_blocks"):
        block_lists.append(diffusion_model.single_blocks)
    if hasattr(diffusion_model, "content_mode_blocks") and hasattr(diffusion_model.content_mode_blocks, "image"):
        block_lists.append(diffusion_model.content_mode_blocks.image)
    for blks in block_lists:
        for blk in blks:
            for attr in ("qkv", "attn_out", "mlp_in", "mlp_out"):
                lin = getattr(blk, attr, None)
                if lin is not None and hasattr(lin, "weight") and lin.weight is not None:
                    w = lin.weight.data
                    # Dequantize ComfyUI INT8 / QuantizedTensor cleanly to BF16 before BFP8 tilize
                    if hasattr(w, "dequantize"):
                        w = w.dequantize()
                    elif w.dtype == torch.int8 and hasattr(lin, "weight_scale"):
                        w = w.float() * lin.weight_scale.float()
                    b = lin.bias.data if getattr(lin, "bias", None) is not None else None
                    op = TTLinearOp(w, b, dev, mm_cfg, dtype=dtype)
                    setattr(blk, attr, op)
                    ops.append(op)
    return ops


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate T2I or I2I PNG on 1x p150a (FLUX 3 Image Klein)")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--ref", action="append", default=[], help="Optional reference image(s) for I2I consistency")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dtype", choices=["bfp8", "bf16"], default="bfp8")
    ap.add_argument("--dit-ckpt", default="/root/t7/comfyui/models/diffusion_models/flux3-image-klein-int8-convrot.safetensors")
    ap.add_argument("--te-ckpt", default="/root/t7/comfyui/models/text_encoders/flux3-klein-te-heretic-bf16.safetensors")
    ap.add_argument("--vae-ckpt", default="/root/t7/comfyui/models/vae/flux2-vae.safetensors")
    ap.add_argument("--out", required=True, help="Output PNG path")
    args = ap.parse_args()

    t0 = time.perf_counter()
    model_patcher = comfy.sd.load_diffusion_model(args.dit_ckpt)
    clip = comfy.sd.load_clip(ckpt_paths=[args.te_ckpt], clip_type=comfy.sd.CLIPType.FLUX3)
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(args.vae_ckpt))

    tokens = clip.tokenize(args.prompt)
    cond, pooled = clip.encode_from_tokens(tokens, return_pooled=True)
    meta = {}
    if pooled is not None:
        meta["pooled_output"] = pooled

    # Optional multi-reference I2I image conditioning
    if args.ref:
        ref_lats = []
        for rp in args.ref:
            im = Image.open(rp).convert("RGB")
            arr = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).unsqueeze(0)
            ref_lats.append(vae.encode(arr))
        meta["reference_latents"] = ref_lats

    positive = [[cond, meta]]
    neg_meta = {"pooled_output": torch.zeros_like(pooled)} if pooled is not None else {}
    negative = [[torch.zeros_like(cond), neg_meta]]

    latent_ch = getattr(model_patcher.model.latent_format, "latent_channels", 32)
    ds = getattr(model_patcher.model.latent_format, "spacial_downscale_ratio", 16)
    latent = torch.zeros([1, latent_ch, args.height // ds, args.width // ds], dtype=torch.float32)

    # Intercept comfy.ops.linear_input_act for TTLinearOp modules (FLUX 3 fused swiglu+residual)
    _orig_lia = comfy.ops.linear_input_act

    def _tt_linear_input_act(linear, x, *pos_args, **kw):
        if isinstance(linear, TTLinearOp):
            act = pos_args[0] if pos_args else kw.get("act")
            if act == "swiglu":
                a, b = x.chunk(2, dim=-1)
                x = torch.nn.functional.silu(a) * b
            y = linear(x)
            residual = kw.get("residual")
            residual_scale = kw.get("residual_scale")
            if residual is not None:
                y = residual + (y * residual_scale if residual_scale is not None else y)
            return y
        return _orig_lia(linear, x, *pos_args, **kw)

    comfy.ops.linear_input_act = _tt_linear_input_act

    dev = ttnn.open_device(device_id=0)
    try:
        tt_dtype = ttnn.bfloat8_b if args.dtype == "bfp8" else ttnn.bfloat16
        ops = _patch_flux3_blocks_to_p150a(model_patcher.model.diffusion_model, dev, tt_dtype)
        print(f"[flux3-p150a] Patched {len(ops)} linears onto 1x p150a ({args.dtype}) in {time.perf_counter()-t0:.1f}s", flush=True)
        t_s = time.perf_counter()
        noise = comfy.sample.prepare_noise(latent, args.seed)
        samples = comfy.sample.sample(
            model_patcher, noise, args.steps, args.cfg, "euler", "simple",
            positive, negative, latent, disable_pbar=True, seed=args.seed,
        )
        t_dit = time.perf_counter() - t_s
        for op in ops:
            op.deallocate()
    finally:
        ttnn.close_device(dev)

    with torch.no_grad():
        img = vae.decode(samples)
    img_np = (img[0].clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img_np).save(out_path)
    print(f"[flux3-p150a] Saved {out_path} ({img_np.shape[1]}x{img_np.shape[0]}) | dit={t_dit:.1f}s total={time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
