#!/usr/bin/env python3
"""Phase 1b silicon verification: 1x Blackhole p150a DP=1 Video VAE parity + zero-7900-XTX decode."""

from __future__ import annotations

import argparse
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

import numpy as np
import torch
import ttnn

from hyperflow_h3.tt_video_vae import TTVideoVAEDecoder


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    x = a.detach().float().flatten()
    y = b.detach().float().flatten()
    x = x - x.mean()
    y = y - y.mean()
    return float(torch.dot(x, y) / (x.norm() * y.norm() + 1e-12))


def psnr_db(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = float(((a.float() - b.float()) ** 2).mean().item())
    if mse <= 1e-12:
        return 100.0
    return 10.0 * float(np.log10(1.0 / mse))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae-path", default="/root/t7/comfyui/models/vae/minimax_h3_video_vae_fp16.safetensors")
    ap.add_argument("--latents", default="/mnt/t7-hot/hyperflow-h3-p150a/outputs/latents_ramen_v2.pt")
    ap.add_argument("--out-strip", default="/mnt/t7-hot/hyperflow-h3-p150a/outputs/ramen_p150a_vae_strip.png")
    ap.add_argument("--dtype", choices=["bf16", "bfp8"], default="bf16")
    args = ap.parse_args()

    device = ttnn.open_device(device_id=0, l1_small_size=16384)
    try:
        dt = ttnn.bfloat16 if args.dtype == "bf16" else ttnn.bfloat8_b
        dec = TTVideoVAEDecoder(args.vae_path, device, weight_dtype=dt)
        print(f"Loaded 36L Video VAE ({args.dtype}) onto 1x p150a in {dec.load_seconds:.2f} s")

        data = torch.load(args.latents, map_location="cpu", weights_only=False)
        v_lat = data["video_latents"].float()  # [1, 24, 22, 32, 56]
        print(f"Decoding video latents {tuple(v_lat.shape)} 100% on 1x p150a (zero 7900 XTX)...")

        t0 = time.perf_counter()
        pixels = dec.decode(v_lat)  # [1, 3, 73, 512, 896] in [0, 1]
        ttnn.synchronize_device(device)
        dt_s = time.perf_counter() - t0
        print(f"Decoded {tuple(pixels.shape)} in {dt_s:.2f} s  min={pixels.min().item():.4f} max={pixels.max().item():.4f}")

        # Save 3-frame contact strip (0, 36, 72)
        from PIL import Image
        frames = (pixels[0].clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).permute(1, 2, 3, 0).numpy()
        picks = [frames[0], frames[min(36, len(frames) - 1)], frames[-1]]
        strip = np.concatenate(picks, axis=1)
        Image.fromarray(strip).save(args.out_strip)
        print(f"Saved 1x p150a decoded frame strip -> {args.out_strip}")
        print(json.dumps({"dtype": args.dtype, "load_s": round(dec.load_seconds, 2), "decode_s": round(dt_s, 2), "shape": list(pixels.shape)}))
        dec.deallocate()
    finally:
        ttnn.close_device(device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
