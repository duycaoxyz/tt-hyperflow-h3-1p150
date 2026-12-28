#!/usr/bin/env python3
"""ComfyUI ROCm/CPU bridge for joint MiniMax-H3 Video+Audio VAE decode & Qwen3-VL prompt encoding."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

DEFAULT_COMFY_ROOT = os.environ.get("COMFY_ROOT", "./ComfyUI")
DEFAULT_VIDEO_VAE = os.environ.get("MINIMAX_H3_VIDEO_VAE", "./models/vae/minimax_h3_video_vae_fp16.safetensors")
DEFAULT_AUDIO_VAE = os.environ.get("MINIMAX_H3_AUDIO_VAE", "./models/vae/minimax_h3_audio_vae_fp32.safetensors")
DEFAULT_TEXT_ENC = os.environ.get("MINIMAX_H3_TEXT_ENC", "./models/text_encoders/qwen3vl_32b_minimax_h3.gguf")


def _add_comfy_root(comfy_root: str) -> None:
    if comfy_root not in sys.path:
        sys.path.insert(0, comfy_root)


def _write_stereo_wav(wav_path: Path, audio_2_l: torch.Tensor, sample_rate: int = 32000) -> None:
    """Write [2, L] float32 audio in [-1, 1] to 16-bit PCM stereo WAV."""
    arr = audio_2_l.detach().float().clamp(-1.0, 1.0).cpu().numpy()
    interleaved = np.stack([arr[0], arr[1]], axis=-1).reshape(-1)
    pcm16 = np.round(interleaved * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def _mux_av_mp4(frames_t_h_w_3: np.ndarray, audio_2_l: torch.Tensor, out_mp4: Path, fps: int = 24, sample_rate: int = 32000) -> None:
    """Mux uint8 [T, H, W, 3] RGB frames + [2, L] 32 kHz stereo audio into H.264 + AAC MP4."""
    t, h, w, c = frames_t_h_w_3.shape
    assert c == 3
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="h3_mux_") as td:
        wav_path = Path(td) / "audio.wav"
        raw_path = Path(td) / "video.rgb24"
        _write_stereo_wav(wav_path, audio_2_l, sample_rate=sample_rate)
        frames_t_h_w_3.tofile(str(raw_path))
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", str(raw_path),
            "-i", str(wav_path),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "256k", "-ar", str(sample_rate), "-ac", "2",
            "-shortest", "-movflags", "+faststart",
            str(out_mp4),
        ]
        subprocess.run(cmd, check=True)


@torch.no_grad()
def cmd_decode(args: argparse.Namespace) -> int:
    _add_comfy_root(args.comfy_root)
    from comfy.ldm.minimax.audio_vae import MiniMaxH3AudioVAE
    from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE

    device = torch.device("cuda" if (not args.cpu and torch.cuda.is_available()) else "cpu")
    print(f"[decode] device={device}")

    data = torch.load(args.latents, map_location="cpu", weights_only=False)
    v_lat = data["video_latents"].float()  # [1, 24, T_v, H_v, W_v]
    a_lat = data["audio_latents"].float()  # [1, T_a*2, 32] or [1, 32, 2, T_a]

    if a_lat.ndim == 3:
        # Channel-major audio rows [B, 2 * T_a, 32] -> [B, 32, 2, T_a]
        b, n_tok, c = a_lat.shape
        t_a = n_tok // 2
        a_lat_4d = a_lat.reshape(b, 2, t_a, c).permute(0, 3, 1, 2).contiguous()
    else:
        a_lat_4d = a_lat

    # 1. Decode 32 kHz stereo audio (BigVGAN Audio VAE, fast even on CPU/ROCm)
    t0 = time.perf_counter()
    a_vae = MiniMaxH3AudioVAE()
    a_sd = load_file(args.audio_vae, device="cpu")
    a_vae.load_state_dict(a_sd, strict=False)
    a_vae = a_vae.to(device=device, dtype=torch.float32).eval()
    audio_out = a_vae.decode(a_lat_4d.to(device=device, dtype=torch.float32))[0].cpu()  # [2, L]
    del a_vae, a_sd
    if device.type == "cuda":
        torch.cuda.empty_cache()
    t_aud = time.perf_counter() - t0
    print(f"[decode] audio decoded: shape={tuple(audio_out.shape)} ({audio_out.shape[-1]/32000:.2f}s @ 32kHz) in {t_aud:.2f}s")

    # 2. Decode video (36L MiniMaxH3VideoVAE)
    t1 = time.perf_counter()
    v_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    v_vae = MiniMaxH3VideoVAE()
    v_sd = load_file(args.video_vae, device="cpu")
    v_vae.load_state_dict(v_sd, strict=False)
    v_vae = v_vae.to(device=device, dtype=v_dtype).eval()
    vid = v_vae.decode(v_lat.to(device=device, dtype=v_dtype))[0].float().cpu()  # [3, T, H, W] in [0, 1]
    del v_vae, v_sd
    if device.type == "cuda":
        torch.cuda.empty_cache()
    t_vid = time.perf_counter() - t1

    frames = (vid.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    frames_np = frames.permute(1, 2, 3, 0).contiguous().numpy()  # [T, H, W, 3]
    print(f"[decode] video decoded: shape={frames_np.shape} in {t_vid:.2f}s")

    out_mp4 = Path(args.out)
    _mux_av_mp4(frames_np, audio_out, out_mp4, fps=args.fps, sample_rate=32000)
    print(f"[decode] muxed MP4: {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB)")
    return 0


@torch.no_grad()
def cmd_encode(args: argparse.Namespace) -> int:
    """Encode a text prompt via ComfyUI's GGUF Qwen3-VL-32B (MiniMax-H3 layer-50 hidden state)."""
    _add_comfy_root(args.comfy_root)
    import folder_paths
    te_dir = os.path.dirname(os.path.abspath(args.text_encoder))
    folder_paths.add_model_folder_path("text_encoders", te_dir)
    folder_paths.add_model_folder_path("clip", te_dir)
    custom_nodes = args.custom_nodes or os.path.join(args.comfy_root, "custom_nodes")
    if custom_nodes not in sys.path:
        sys.path.insert(0, custom_nodes)
    # Import ComfyUI-GGUF-Loader's CLIPLoaderGGUF
    import importlib
    gguf_mod = importlib.import_module("ComfyUI-GGUF-Loader.nodes.gguf")
    loader = gguf_mod.CLIPLoaderGGUF()
    clip_name = os.path.basename(args.text_encoder)
    t0 = time.perf_counter()
    (clip,) = loader.load_clip(clip_name, type="minimax")
    pairs = list(zip(args.prompt, args.out))
    if len(args.prompt) != len(args.out):
        raise ValueError("Number of --prompt and --out arguments must match")
    for prompt_text, out_str in pairs:
        t1 = time.perf_counter()
        tokens = clip.tokenize(prompt_text)
        cond = clip.encode_from_tokens_scheduled(tokens)
        emb = cond[0][0].detach().float().cpu()
        meta = cond[0][1] if len(cond[0]) > 1 else {}
        tags = meta.get("minimax_token_tags", None)
        if tags is not None:
            tags = tags.detach().cpu()
        out_path = Path(out_str)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"prompt": prompt_text, "text_embeds": emb, "token_tags": tags}, out_path)
        print(f"[encode] prompt encoded: shape={tuple(emb.shape)} in {time.perf_counter() - t1:.2f}s (total {time.perf_counter() - t0:.2f}s) -> {out_path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    enc = sub.add_parser("encode")
    enc.add_argument("--prompt", action="append", required=True)
    enc.add_argument("--out", action="append", required=True)
    enc.add_argument("--comfy-root", default=DEFAULT_COMFY_ROOT)
    enc.add_argument("--custom-nodes", default=None)
    enc.add_argument("--text-encoder", default=DEFAULT_TEXT_ENC)

    dec = sub.add_parser("decode")
    dec.add_argument("--latents", required=True)
    dec.add_argument("--out", required=True)
    dec.add_argument("--comfy-root", default=DEFAULT_COMFY_ROOT)
    dec.add_argument("--video-vae", default=DEFAULT_VIDEO_VAE)
    dec.add_argument("--audio-vae", default=DEFAULT_AUDIO_VAE)
    dec.add_argument("--fps", type=int, default=24)
    dec.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    if args.cmd == "encode":
        return cmd_encode(args)
    if args.cmd == "decode":
        return cmd_decode(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
