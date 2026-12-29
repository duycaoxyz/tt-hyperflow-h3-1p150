#!/usr/bin/env python3
"""Unified local TTS CLI for CT 104 (supports Card A 7900 XTX ROCm, Card B p150a, and CPU).

Engines:
  chotu  - Chotu-TTS v0.3 (<1 MB INT8, 8 voices, 27x-96x RT, CPU/zero GPU contention)
  pokka  - Pokka 1.0 (421M / Mini 91M Rust, 25 langs, 40 voices, 5s cloning, zero GPU contention)
  ming3  - Ming-3.0-tts-0.5B (44.1 kHz, voice cloning/design/paralinguistic tags, ROCm / p150a / CPU)
  qwen3  - Qwen3-TTS 1.7B (24 kHz, 3s cloning, p150a / ROCm)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

P150A_PY = "/mnt/t7-hot/hyperflow-h3-p150a/venv/bin/python3"
ROCM_PY = "/root/t7/models/runtime/media/bin/python"
CHOTU_BIN = "/mnt/t7-hot/hyperflow-h3-p150a/venv/bin/chotu-tts"
POKKA_BIN = "/mnt/t7-hot/hyperflow-h3-p150a/venv/bin/pokka"
MING3_REPO = "/mnt/t7-hot/p150a-media-stack/Ming-3.0-tts"
MING3_CKPT = "/root/t7/models/tts/ming-3.0-tts-0.5b"
POKKA_DIR = "/root/t7/models/tts/pokka"
CHOTU_DIR = "/root/t7/models/tts/chotu-tts-v0.3"
P150A_MEDIA = "/mnt/t7-hot/hyperflow-h3-p150a/repo/scripts/p150a_media.py"


def main() -> int:
    ap = argparse.ArgumentParser(description="Unified dual-card local TTS CLI (7900 XTX + p150a + CPU)")
    ap.add_argument("--engine", choices=["chotu", "pokka", "ming3", "qwen3"], required=True)
    ap.add_argument("--device", choices=["auto", "cpu", "rocm", "p150a"], default="auto")
    ap.add_argument("--text", required=True, help="Text to speak (or @file.txt)")
    ap.add_argument("--voice", default="af_heart", help="Preset voice name or ref WAV for cloning")
    ap.add_argument("--ref", default="", help="Reference WAV for voice cloning")
    ap.add_argument("--ref-text", default="", help="Transcript of reference WAV (for Ming-3 / Qwen3 in-context)")
    ap.add_argument("--lang", default="", help="Language code (for Pokka/Ming-3)")
    ap.add_argument("--mini", action="store_true", help="Use Pokka Mini (91M)")
    ap.add_argument("--out", required=True, help="Output WAV path")
    args = ap.parse_args()

    text = args.text
    if text.startswith("@") and os.path.isfile(text[1:]):
        text = Path(text[1:]).read_text(encoding="utf-8").strip()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    if args.engine == "chotu":
        voice_bin = f"{CHOTU_DIR}/voices_ctts/{args.voice}.bin"
        if not os.path.isfile(voice_bin):
            voice_bin = f"{CHOTU_DIR}/voices_ctts/af_heart.bin"
        cmd = [
            CHOTU_BIN, "synth", "--backend", "ctts",
            "--ctts-path", f"{CHOTU_DIR}/chotu_v0_3_int8.ctts",
            "--voice-path", voice_bin,
            "--out", args.out,
            text,
        ]
        return subprocess.run(cmd).returncode

    if args.engine == "pokka":
        model_sub = "pokka-mini-q8" if args.mini else "pokka-q8"
        model_dir = f"{POKKA_DIR}/{model_sub}"
        voice = args.ref if args.ref else (args.voice if args.voice != "af_heart" else "en-us-f")
        cmd = [POKKA_BIN, "-m", model_dir, "-v", voice, "-o", args.out]
        if args.lang:
            cmd += ["-l", args.lang]
        cmd.append(text)
        return subprocess.run(cmd).returncode

    if args.engine == "ming3":
        if args.device == "p150a":
            # Run Ming-3.0-tts-0.5B accelerated on 1x p150a via p150a_media.py
            code = (
                f"import sys, torch, soundfile as sf, ttnn; "
                f"sys.path.insert(0, '{MING3_REPO}'); "
                f"from ming_tts import MingTTS; "
                f"from hyperflow_h3.tt_ming_tts import accelerate_ming3_on_p150a; "
                f"m = MingTTS('{MING3_CKPT}', device='cpu', text_normalization=False); "
                f"dev = ttnn.open_device(device_id=0); "
                f"ops = accelerate_ming3_on_p150a(m.model, dev); "
                f"wav = m.synthesize(task='TTS', text={text!r}, "
                f"prompt_wav_path={args.ref!r} if {bool(args.ref)} else None, "
                f"prompt_text={args.ref_text!r} if {bool(args.ref_text)} else None, "
                f"use_spk_emb={bool(args.ref)}, use_zero_spk_emb={not bool(args.ref)}); "
                f"sf.write({args.out!r}, wav.squeeze().cpu().numpy(), 44100); "
                f"[op.deallocate() for op in ops]; ttnn.close_device(dev)"
            )
            return subprocess.run([P150A_PY, P150A_MEDIA, "--wait-idle", "30", "--", P150A_PY, "-c", code]).returncode
        else:
            dev_arg = "cuda:0" if args.device in ("auto", "rocm") else "cpu"
            py = ROCM_PY if os.path.isfile(ROCM_PY) else P150A_PY
            cmd = [
                py, f"{MING3_REPO}/infer.py",
                "--model_path", MING3_CKPT,
                "--task", "TTS",
                "--text", text,
                "--no_text_normalization",
                "--device", dev_arg,
                "--output", args.out,
            ]
            if args.ref:
                cmd += ["--prompt_wav_path", args.ref, "--use_spk_emb"]
                if args.ref_text:
                    cmd += ["--prompt_text", args.ref_text]
            else:
                cmd += ["--use_zero_spk_emb"]
            if dev_arg == "cuda:0":
                return subprocess.run(["sg", "render", "-c", " ".join(f"'{c}'" for c in cmd)]).returncode
            return subprocess.run(cmd).returncode

    if args.engine == "qwen3":
        if not args.ref:
            print("qwen3 Base requires --ref WAV", file=sys.stderr)
            return 2
        cmd = [
            P150A_PY, P150A_MEDIA, "--wait-idle", "30", "tts",
            text, "--ref", args.ref, "--no-similarity", "--out", args.out,
        ]
        if args.ref_text:
            cmd += ["--ref-text", args.ref_text]
        else:
            cmd += ["--x-vector"]
        return subprocess.run(cmd).returncode

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
