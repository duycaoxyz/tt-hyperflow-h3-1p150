#!/usr/bin/env python3
"""Phase 2: Standalone 1x Blackhole p150a SeedVR2-3B 4K diffusion upscaler.

Zero 7900 XTX / CUDA dependency:
- Encodes input image(s) with ComfyUI's SeedVR2 EMA VAE on host CPU (low RAM, 1 frame or small chunk)
- Accelerates all 32 NaDiT blocks on 1x Blackhole p150a in BFP8 via `accelerate_seedvr2_on_p150a`
- Runs the exact 1-step Flow-Matching SeedVR2 diffusion step (sigma=1.0 -> 0.0: x0 = x1 - v)
- Decodes the upscaled latent to target 4K/2K resolution and applies LAB color transfer
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file

COMFY_ROOT = "/root/t7/comfyui/app"
if COMFY_ROOT not in sys.path:
    sys.path.insert(0, COMFY_ROOT)

import ttnn
import comfy.cli_args
comfy.cli_args.args.cpu = True
import comfy.ops
from comfy.ldm.seedvr.color_fix import lab_color_transfer
from comfy.ldm.seedvr.model import NaDiT
from comfy.ldm.seedvr.vae import MemoryState, VideoAutoencoderKLWrapper

from hyperflow_h3.tt_seedvr2 import accelerate_seedvr2_on_p150a


def _div_pad(x: torch.Tensor, mult: int = 16) -> tuple[torch.Tensor, int, int]:
    _, _, _, h, w = x.shape
    ph = (mult - (h % mult)) % mult
    pw = (mult - (w % mult)) % mult
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    return x, h, w


def main() -> int:
    ap = argparse.ArgumentParser(description="1x p150a SeedVR2-3B 4K/2K diffusion upscaler (image or video)")
    ap.add_argument("--input", required=True, help="Input image (.png/.jpg) or video (.mp4)")
    ap.add_argument("--output", required=True, help="Output upscaled image (.png) or video (.mp4)")
    ap.add_argument("--width", type=int, default=3840)
    ap.add_argument("--height", type=int, default=2160)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dtype", choices=["bfp8", "bf16"], default="bfp8")
    ap.add_argument("--dit-ckpt", default="/root/t7/comfyui/models/diffusion_models/seedvr2_3b_fp16.safetensors")
    ap.add_argument("--vae-ckpt", default="/root/t7/comfyui/models/vae/seedvr2_ema_vae_fp16.safetensors")
    args = ap.parse_args()

    # Video mode: extract frames -> upscale each frame with resident 32-blk p150a DiT -> re-mux with original audio
    if Path(args.input).suffix.lower() in {".mp4", ".mov", ".mkv", ".webm"}:
        import shutil, subprocess, tempfile
        tmp = Path(tempfile.mkdtemp(prefix="seedvr2_vid_"))
        try:
            in_dir, out_dir = tmp / "in", tmp / "out"
            in_dir.mkdir(); out_dir.mkdir()
            fps_str = subprocess.check_output(
                ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0", args.input]
            ).decode().strip() or "24"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", args.input, str(in_dir / "f_%05d.png")], check=True)
            frames = sorted(in_dir.glob("f_*.png"))
            print(f"[seedvr2-p150a] Video mode: {len(frames)} frames @ {fps_str} fps -> {args.width}x{args.height}", flush=True)
            for idx, fp in enumerate(frames):
                sub_args = argparse.Namespace(**vars(args))
                sub_args.input = str(fp)
                sub_args.output = str(out_dir / fp.name)
                _upscale_single_frame(sub_args)
                if (idx + 1) % 5 == 0 or idx + 1 == len(frames):
                    print(f"[seedvr2-p150a] upscaled {idx+1}/{len(frames)} frames", flush=True)
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-framerate", fps_str, "-i", str(out_dir / "f_%05d.png"),
                    "-i", args.input, "-map", "0:v:0", "-map", "1:a:0?",
                    "-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p",
                    "-c:a", "copy", "-movflags", "+faststart", args.output,
                ],
                check=True,
            )
            print(f"[seedvr2-p150a] Saved upscaled video with audio pass-through -> {args.output}", flush=True)
            return 0
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return _upscale_single_frame(args)


def _upscale_single_frame(args: argparse.Namespace) -> int:

    t_all = time.perf_counter()
    # 1. Load & resize input image to target resolution (bicubic)
    img_pil = Image.open(args.input).convert("RGB").resize((args.width, args.height), Image.Resampling.BICUBIC)
    arr = np.asarray(img_pil, dtype=np.float32) / 255.0  # [H, W, 3] in [0, 1]
    x_raw = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).unsqueeze(2)  # [1, 3, 1, H, W] in [0, 1]
    x_norm = x_raw * 2.0 - 1.0  # [-1, 1]
    x_pad, orig_h, orig_w = _div_pad(x_norm, 16)

    # 2. Load SeedVR2 EMA VAE on CPU & encode
    t0 = time.perf_counter()
    vae = VideoAutoencoderKLWrapper()
    vae_sd = load_file(args.vae_ckpt, device="cpu")
    missing, unexpected = vae.load_state_dict(vae_sd, strict=False)
    vae = vae.to(dtype=torch.float32).eval()
    del vae_sd
    with torch.no_grad():
        lat_dist = vae.encoder(x_pad, memory_state=MemoryState.DISABLED, memory_cache=None)
        # SeedVR2 VAE returns mean+logvar or latent (16 ch); handle both
        if lat_dist.shape[1] == 32:
            lat = lat_dist[:, :16]
        else:
            lat = lat_dist
        # SeedVR2 latent scaling factor (0.9152 from ComfyUI / ByteDance SeedVR2)
        lat_scaled = lat * 0.9152
    t_enc = time.perf_counter() - t0
    print(f"[seedvr2-p150a] VAE encode {tuple(x_pad.shape)} -> {tuple(lat_scaled.shape)} in {t_enc:.2f}s", flush=True)

    # 3. Load SeedVR2-3B NaDiT on CPU, then offload all 32 blocks to 1x p150a
    t1 = time.perf_counter()
    dit = NaDiT(
        norm_eps=1e-5,
        num_layers=32,
        mlp_type="swiglu",
        vid_in_channels=33,
        vid_out_channels=16,
        vid_dim=2560,
        txt_in_dim=5120,
        heads=20,
        head_dim=128,
        mm_layers=10,
        expand_ratio=4,
        qk_bias=False,
        patch_size=(1, 2, 2),
        rope_dim=128,
        rope_type="mmrope3d",
        vid_out_norm="fusedrms",
        image_model="seedvr2",
        dtype=torch.bfloat16,
        operations=comfy.ops.manual_cast,
    )
    dit_sd = load_file(args.dit_ckpt, device="cpu")
    dit.load_state_dict(dit_sd, strict=False)
    dit = dit.to(dtype=torch.bfloat16).eval()
    del dit_sd

    dev = ttnn.open_device(device_id=0)
    try:
        tt_dtype = ttnn.bfloat8_b if args.dtype == "bfp8" else ttnn.bfloat16
        hooks, _ = accelerate_seedvr2_on_p150a(dit, dev, dtype=tt_dtype)
        t_load = time.perf_counter() - t1
        print(f"[seedvr2-p150a] Loaded 32-blk SeedVR2-3B ({args.dtype}) on 1x p150a in {t_load:.2f}s", flush=True)

        # Build SeedVR2 conditioning: [1, 17, T, H, W] = cat(lat_scaled, ones_mask)
        b, c, t, lh, lw = lat_scaled.shape
        cond = torch.cat([lat_scaled, torch.ones((b, 1, t, lh, lw), dtype=lat_scaled.dtype)], dim=1).to(torch.bfloat16)

        gen = torch.Generator(device="cpu").manual_seed(args.seed)
        noise = torch.randn((b, c, t, lh, lw), generator=gen, dtype=torch.float32).to(torch.bfloat16)
        # SeedVR2 ModelType.FLOW timestep scale is 1000.0 (sigma=1.0 -> t=1000.0)
        timestep = torch.tensor([1000.0], dtype=torch.bfloat16)
        pos_ctx = dit.positive_conditioning.unsqueeze(0).to(torch.bfloat16)

        t2 = time.perf_counter()
        with torch.no_grad():
            v_pred = dit(
                noise,
                timestep,
                pos_ctx,
                condition=cond,
                transformer_options={"cond_or_uncond": [0]},
            )
        t_dit = time.perf_counter() - t2
        # 1-step Flow-Matching Euler (sigma=1.0 -> 0.0): x_0 = x_1 - 1.0 * v_pred
        x0_lat = (noise.float() - v_pred.float()) / 0.9152
        print(f"[seedvr2-p150a] 1-step 32-blk DiT forward on 1x p150a in {t_dit:.2f}s", flush=True)
        for h in hooks:
            if hasattr(h, "deallocate"):
                h.deallocate()
    finally:
        ttnn.close_device(dev)

    del dit
    # 4. Decode upscaled latent + LAB color transfer
    t3 = time.perf_counter()
    with torch.no_grad():
        dec = vae.decoder(x0_lat.to(torch.float32), memory_state=MemoryState.DISABLED, memory_cache=None)
    dec = dec[:, :, :1, :orig_h, :orig_w].clamp(-1.0, 1.0)
    # Match colors to bicubic reference in CIELAB
    dec_2d = dec[:, :, 0]  # [1, 3, H, W] in [-1, 1]
    ref_2d = x_norm[:, :, 0]
    dec_corr = lab_color_transfer(dec_2d, ref_2d).clamp(-1.0, 1.0)
    out_u8 = ((dec_corr[0].permute(1, 2, 0).numpy() + 1.0) * 0.5 * 255.0).clip(0, 255).astype(np.uint8)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out_u8).save(out_path)
    t_dec = time.perf_counter() - t3
    print(
        f"[seedvr2-p150a] Saved {out_path} ({orig_w}x{orig_h}) | "
        f"enc={t_enc:.1f}s load={t_load:.1f}s dit={t_dit:.2f}s dec={t_dec:.1f}s total={time.perf_counter()-t_all:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
