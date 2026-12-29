#!/usr/bin/env python3
"""Unified 1x Blackhole p150a media stage manager & CLI.

Guarantees llm-card-b is only paused when idle (or --force), always restored in a finally block,
and runs every media stage sequentially inside 32 GiB DRAM with zero 7900 XTX dependency.

Usage:
  p150a_media.py [--wait-idle 30] [--force] -- <raw command...>
  p150a_media.py [--wait-idle 30] [--force] encode --prompt "..." --out prompt.pt
  p150a_media.py [--wait-idle 30] [--force] video <generate_video args...>
  p150a_media.py [--wait-idle 30] [--force] decode-vae <test_video_vae_p150a args...>
  p150a_media.py [--wait-idle 30] [--force] upscale4k --input in.png --output out.png
  p150a_media.py [--wait-idle 30] [--force] tts "Text to speak" --ref ref.wav --x-vector --out out.wav
  p150a_media.py [--wait-idle 30] [--force] stt audio.wav
  p150a_media.py [--wait-idle 30] [--force] music-bench
  p150a_media.py [--wait-idle 30] [--force] image-bench
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

VENV_PY = "/mnt/t7-hot/hyperflow-h3-p150a/venv/bin/python3"
REPO = "/mnt/t7-hot/hyperflow-h3-p150a/repo"
TT_AUDIO = "/mnt/t7-hot/p150a-media-stack/tt-metal-audio"
CACHE = "/mnt/t7-hot/hyperflow-h3-p150a/cache"


def _stage_env() -> dict[str, str]:
    env = os.environ.copy()
    pp = [REPO, TT_AUDIO]
    if env.get("PYTHONPATH"):
        pp.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ":".join(pp)
    env.setdefault("HYPERFLOW_CACHE_DIR", CACHE)
    env.setdefault("TT_METAL_CACHE_PATH", f"{CACHE}/tt-metal-cache")
    env.setdefault("XDG_CACHE_HOME", CACHE)
    env.setdefault("TMPDIR", f"{CACHE}/tmp")
    env.setdefault("H3_WEIGHT_CACHE_DIR", f"{CACHE}/h3_tt_weights")
    env.setdefault("H3_QWEN_WEIGHT_CACHE_DIR", f"{CACHE}/h3_tt_weights")
    env.setdefault("QWEN3_TTS_CKPT", "/root/t7/models/tts/qwen3-tts/base")
    return env


def card_b_health() -> dict:
    try:
        with urllib.request.urlopen("http://127.0.0.1:11438/health", timeout=3) as r:
            return json.loads(r.read().decode())
    except Exception:
        return {"status": "down", "ready": False, "running": 0, "waiting": 0}


def wait_for_idle(timeout_s: int = 60) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        h = card_b_health()
        if h.get("running", 0) == 0 and h.get("waiting", 0) == 0:
            return True
        time.sleep(2)
    return False


def wait_for_ready(timeout_s: int = 120) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if card_b_health().get("ready"):
            return True
        time.sleep(2)
    return False


def _resolve_stage_cmd(tokens: list[str]) -> list[str]:
    if not tokens:
        raise ValueError("empty stage command")
    if tokens[0] == "--":
        return tokens[1:]
    stage, rest = tokens[0], tokens[1:]
    if stage == "encode":
        return [VENV_PY, f"{REPO}/scripts/encode_qwen3vl_p150a.py", *rest]
    if stage == "video":
        return [VENV_PY, f"{REPO}/scripts/generate_video.py", *rest]
    if stage == "decode-vae":
        return [VENV_PY, f"{REPO}/scripts/test_video_vae_p150a.py", *rest]
    if stage == "decode-audio":
        return [VENV_PY, f"{REPO}/scripts/decode_hyperflow_audio.py", *rest]
    if stage == "upscale4k":
        return [VENV_PY, f"{REPO}/scripts/upscale_seedvr2_p150a.py", *rest]
    if stage == "tts":
        return [VENV_PY, "-m", "models.demos.audio.qwen3_tts.demo.demo", *rest]
    if stage == "tts-local":
        return [VENV_PY, f"{REPO}/scripts/tts_local.py", *rest]
    if stage == "stt":
        return [VENV_PY, f"{REPO}/scripts/transcribe_whisper_p150a.py", *rest]
    if stage == "sa3":
        return [VENV_PY, f"{REPO}/scripts/generate_sa3_p150a.py", *rest]
    if stage == "flux3":
        return [VENV_PY, f"{REPO}/scripts/generate_flux3_p150a.py", *rest]
    if stage == "post":
        return [VENV_PY, f"{REPO}/scripts/studio_post.py", *rest]
    if stage == "studio":
        return [VENV_PY, f"{REPO}/scripts/studio_pipeline.py", *rest]
    if stage == "ming3-bench":
        return [
            VENV_PY,
            "-c",
            "import json; from hyperflow_h3.tt_ming_tts import benchmark_ming3_p150a; print(json.dumps(benchmark_ming3_p150a()))",
        ]
    if stage == "music-bench":
        return [
            VENV_PY,
            "-c",
            "import json; from hyperflow_h3.tt_sa3 import benchmark_sa3_p150a; print(json.dumps(benchmark_sa3_p150a()))",
        ]
    if stage == "image-bench":
        return [
            VENV_PY,
            "-c",
            "import json; from hyperflow_h3.tt_flux3_local import benchmark_flux3_local_p150a; print(json.dumps(benchmark_flux3_local_p150a()))",
        ]
    return tokens


def main() -> int:
    ap = argparse.ArgumentParser(description="Run a 1x p150a media stage with automatic llm-card-b handoff.")
    ap.add_argument("--force", action="store_true", help="Pause llm-card-b even if a request is running")
    ap.add_argument("--wait-idle", type=int, default=60, help="Seconds to wait for llm-card-b to go idle")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="Stage name + args, or -- <raw command>")
    args = ap.parse_args()

    cmd = _resolve_stage_cmd(args.cmd)
    if not cmd:
        ap.error("provide a stage or command after --")

    if not args.force:
        print("[p150a-media] Waiting for llm-card-b to go idle...", flush=True)
        if not wait_for_idle(args.wait_idle):
            print("[p150a-media] llm-card-b is busy; aborting (pass --force to override)", file=sys.stderr)
            return 2

    print("[p150a-media] Pausing llm-card-b...", flush=True)
    subprocess.run(["systemctl", "stop", "llm-card-b"], check=False)
    time.sleep(2)
    rc = 1
    try:
        rc = subprocess.run(cmd, env=_stage_env()).returncode
    finally:
        print(f"[p150a-media] Restoring llm-card-b (stage rc={rc})...", flush=True)
        subprocess.run(["systemctl", "start", "llm-card-b"], check=False)
        ok = wait_for_ready(120)
        print(f"[p150a-media] llm-card-b ready={ok}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
