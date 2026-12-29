#!/usr/bin/env python3
"""Standalone CPU MiniMax-H3 32 kHz stereo Audio VAE decoder + MP4 muxer.

Runs completely on CPU (zero 7900 XTX required) and pairs with `hyperflow_h3/tt_video_vae.py`
so the entire HyperFlow H3 video + audio decode pipeline runs 100% without Card A.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

COMFY_ROOT = "/root/t7/comfyui/app"
if COMFY_ROOT not in sys.path:
    sys.path.insert(0, COMFY_ROOT)

import comfy.cli_args
comfy.cli_args.args.cpu = True
import comfy.sd
import comfy.utils


def main() -> int:
    ap = argparse.ArgumentParser(description="Decode HyperFlow H3 audio latents on CPU to 32 kHz stereo WAV")
    ap.add_argument("--latents", required=True, help="Path to latents_av.pt (contains audio_latents)")
    ap.add_argument(
        "--audio-vae",
        default="/root/t7/comfyui/models/vae/minimax_h3_audio_vae_fp32.safetensors",
    )
    ap.add_argument("--out-wav", required=True, help="Output 32 kHz stereo WAV path")
    ap.add_argument("--mux-video", default="", help="Optional video-only MP4 to mux with decoded audio")
    ap.add_argument("--out-mp4", default="", help="Output muxed MP4 path (with --mux-video)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    data = torch.load(args.latents, map_location="cpu", weights_only=False)
    a_lat = data["audio_latents"].float()
    if a_lat.ndim == 3:
        a_lat = a_lat.unsqueeze(0)

    sd = comfy.utils.load_torch_file(args.audio_vae)
    vae = comfy.sd.VAE(sd=sd)
    with torch.no_grad():
        wav = vae.decode(a_lat)
    if isinstance(wav, dict):
        wav = wav.get("waveform", next(iter(wav.values())))
    wav_np = wav.squeeze(0).float().cpu().numpy()
    if wav_np.ndim == 2 and wav_np.shape[0] <= 2:
        wav_np = wav_np.T  # [N, 2]

    out_wav = Path(args.out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), wav_np, 32000, subtype="PCM_24")
    print(f"[hyperflow-audio-cpu] decoded {wav_np.shape} @ 32 kHz -> {out_wav} in {time.perf_counter()-t0:.2f}s", flush=True)

    if args.mux_video and args.out_mp4:
        Path(args.out_mp4).parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", args.mux_video, "-i", str(out_wav),
                "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
                "-shortest", "-movflags", "+faststart", args.out_mp4,
            ],
            check=True,
        )
        print(f"[hyperflow-audio-cpu] muxed -> {args.out_mp4}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
