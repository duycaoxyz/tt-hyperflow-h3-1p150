#!/usr/bin/env python3
"""End-to-end 1x Blackhole p150a Stable Audio 3 Medium (.wav) generator (music beds + SFX/Foley).

Loads CT 104's local `stable_audio_3_medium.safetensors` via ComfyUI's CPU model loader,
accelerates all 24 DiT transformer layers on 1x Blackhole p150a (`bf16`), runs Flow-Matching
Euler sampling, and decodes to 44.1 kHz 24-bit stereo WAV with zero 7900 XTX dependency.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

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
import comfy.sample
import comfy.sd
import comfy.utils

from hyperflow_h3.tt_sa3 import accelerate_sa3_on_p150a


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate 44.1 kHz stereo music/SFX WAV on 1x p150a (Stable Audio 3 Medium)")
    ap.add_argument("--prompt", required=True, help="Music or SFX prompt")
    ap.add_argument("--negative", default="low quality, distorted, muddy, noise")
    ap.add_argument("--duration", type=float, default=10.0, help="Duration in seconds (1..60)")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--cfg", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dtype", choices=["bf16", "bfp8"], default="bf16")
    ap.add_argument("--ckpt", default="/root/t7/comfyui/models/checkpoints/stable_audio_3_medium.safetensors")
    ap.add_argument("--te-ckpt", default="/mnt/t7-hot/comfyui/models/text_encoders/t5gemma_b_b_ul2.safetensors")
    ap.add_argument("--out", required=True, help="Output 44.1 kHz stereo WAV path")
    args = ap.parse_args()

    t0 = time.perf_counter()
    out = comfy.sd.load_checkpoint_guess_config(
        args.ckpt, output_vae=True, output_clip=False, embedding_directory=None
    )
    model_patcher, vae = out[0], out[2]
    clip = comfy.sd.load_clip(ckpt_paths=[args.te_ckpt], clip_type=comfy.sd.CLIPType.STABLE_AUDIO)
    t_load_cpu = time.perf_counter() - t0
    print(f"[sa3-p150a] Loaded SA3 Medium + T5Gemma in {t_load_cpu:.1f}s", flush=True)

    # Encode positive & negative text prompts on CPU
    pos_tokens = clip.tokenize(args.prompt)
    pos_cond, pos_pooled = clip.encode_from_tokens(pos_tokens, return_pooled=True)
    neg_tokens = clip.tokenize(args.negative)
    neg_cond, neg_pooled = clip.encode_from_tokens(neg_tokens, return_pooled=True)
    pos_meta = {"seconds_total": args.duration, "seconds_start": 0.0}
    neg_meta = {"seconds_total": args.duration, "seconds_start": 0.0}
    if pos_pooled is not None:
        pos_meta["pooled_output"] = pos_pooled
    if neg_pooled is not None:
        neg_meta["pooled_output"] = neg_pooled
    positive = [[pos_cond, pos_meta]]
    negative = [[neg_cond, neg_meta]]

    # Latent shape: SA3 audio latent rate = 44100 / 2048 ~= 21.533 Hz, 64 channels
    latent_len = max(16, int(round(args.duration * 44100 / 2048)))
    latent_ch = getattr(model_patcher.model.latent_format, "latent_channels", 64)
    latent = torch.zeros([1, latent_ch, latent_len], dtype=torch.float32)

    dev = ttnn.open_device(device_id=0)
    try:
        tt_dtype = ttnn.bfloat16 if args.dtype == "bf16" else ttnn.bfloat8_b
        dm = model_patcher.model.diffusion_model
        sa3_tr = dm.transformer if hasattr(dm, "transformer") else dm.model.transformer
        hooks = accelerate_sa3_on_p150a(sa3_tr, dev, dtype=tt_dtype)
        t_dit_start = time.perf_counter()
        noise = comfy.sample.prepare_noise(latent, args.seed)
        samples = comfy.sample.sample(
            model_patcher,
            noise,
            args.steps,
            args.cfg,
            "euler",
            "simple",
            positive,
            negative,
            latent,
            disable_pbar=True,
            seed=args.seed,
        )
        t_dit = time.perf_counter() - t_dit_start
        for h in hooks:
            h.deallocate()
    finally:
        ttnn.close_device(dev)

    t_dec_start = time.perf_counter()
    with torch.no_grad():
        audio = vae.decode(samples)
    if isinstance(audio, dict):
        audio = audio.get("waveform", next(iter(audio.values())))
    wav_np = audio.squeeze(0).float().cpu().numpy()
    if wav_np.ndim == 2 and wav_np.shape[0] <= 2:
        wav_np = wav_np.T
    max_samples = int(round(args.duration * 44100))
    wav_np = wav_np[:max_samples]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), wav_np, 44100, subtype="PCM_24")
    print(
        f"[sa3-p150a] Saved {out_path} ({len(wav_np)/44100:.2f}s @ 44.1 kHz stereo) | "
        f"dit={t_dit:.1f}s dec={time.perf_counter()-t_dec_start:.1f}s total={time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
