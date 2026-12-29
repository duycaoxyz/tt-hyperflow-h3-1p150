#!/usr/bin/env python3
"""End-to-end local studio storyboard orchestrator (1x p150a + CPU post-production).

Reads a storyboard JSON and runs the full chain automatically:
  1. Voiceover TTS (`tts_local.py` — chotu / pokka / ming3 / qwen3)
  2. Word-level captions (`studio_post.py captions` -> .srt + .ass)
  3. Shot stitching + optional 4K upscale + optional 60 fps interpolation
  4. Sidechain music ducking + -16 LUFS broadcast master (`studio_post.py duck`)
  5. Optional burned-in captions & final MP4 mux
  6. Automated QA check (`studio_post.py qa`: black frames, freeze frames, loudness, A/V sync)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

P150A_PY = "/mnt/t7-hot/hyperflow-h3-p150a/venv/bin/python3"
SCRIPTS = Path("/mnt/t7-hot/hyperflow-h3-p150a/repo/scripts")


def _run(cmd: list[str]) -> None:
    print(f"[studio] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run an end-to-end local studio storyboard JSON")
    ap.add_argument("storyboard", help="Path to storyboard.json")
    args = ap.parse_args()

    spec = json.loads(Path(args.storyboard).read_text(encoding="utf-8"))
    work = Path(spec.get("work_dir", "/mnt/t7-hot/hyperflow-h3-p150a/outputs/studio_run"))
    work.mkdir(parents=True, exist_ok=True)

    # 1. Voiceover (optional)
    vo_path = None
    if spec.get("voice"):
        v = spec["voice"]
        vo_path = str(work / "voiceover.wav")
        cmd = [
            P150A_PY, str(SCRIPTS / "tts_local.py"),
            "--engine", v.get("engine", "pokka"),
            "--device", v.get("device", "auto"),
            "--text", v["text"],
            "--out", vo_path,
        ]
        if v.get("voice"):
            cmd += ["--voice", v["voice"]]
        if v.get("ref"):
            cmd += ["--ref", v["ref"]]
        if v.get("ref_text"):
            cmd += ["--ref-text", v["ref_text"]]
        _run(cmd)

    # 2. Word-level captions (if voiceover present and captions enabled)
    ass_path = None
    if vo_path and spec.get("captions", True):
        srt_path = str(work / "captions.srt")
        ass_path = str(work / "captions.ass")
        _run([
            P150A_PY, str(SCRIPTS / "studio_post.py"), "captions",
            "--input", vo_path, "--out-srt", srt_path, "--out-ass", ass_path,
        ])

    # 3. Assemble video shots (existing clips list)
    shots = spec.get("shots", [])
    if not shots:
        raise ValueError("storyboard.json must contain at least one clip in 'shots'")
    concat_txt = work / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{Path(s).resolve()}'" for s in shots) + "\n", encoding="utf-8")
    stitched = str(work / "stitched.mp4")
    _run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", str(concat_txt),
        "-c", "copy", stitched,
    ])

    cur_vid = stitched
    # 4. Optional 60 fps interpolation
    if spec.get("fps", 24) > 24:
        interp = str(work / f"interp_{spec['fps']}fps.mp4")
        _run([
            P150A_PY, str(SCRIPTS / "studio_post.py"), "interpolate",
            "--input", cur_vid, "--output", interp, "--fps", str(spec["fps"]),
        ])
        cur_vid = interp

    # 5. Audio mix: duck music under voiceover if both exist, else use voiceover or original audio
    audio_track = None
    if vo_path and spec.get("music"):
        audio_track = str(work / "mix_ducked.wav")
        _run([
            P150A_PY, str(SCRIPTS / "studio_post.py"), "duck",
            "--voice", vo_path, "--music", spec["music"], "--output", audio_track,
            "--music-gain", str(spec.get("music_gain", 0.5)),
        ])
    elif vo_path:
        audio_track = vo_path

    # 6. Final render (optional 4K Lanczos scale + optional burned-in ASS captions)
    out_mp4 = str(spec.get("output", work / "final_master.mp4"))
    Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
    vfs = []
    if spec.get("upscale_4k"):
        vfs.append("scale=3840:2160:flags=lanczos+accurate_rnd+full_chroma_int")
    if ass_path and spec.get("burn_captions", True):
        vfs.append(f"ass={ass_path}")

    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", cur_vid]
    if audio_track:
        cmd += ["-i", audio_track, "-map", "0:v:0", "-map", "1:a:0", "-shortest"]
    else:
        cmd += ["-map", "0:v:0", "-map", "0:a:0?"]
    if vfs:
        cmd += ["-vf", ",".join(vfs)]
    cmd += [
        "-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart",
        out_mp4,
    ]
    _run(cmd)

    # 7. Automated QA gate
    _run([P150A_PY, str(SCRIPTS / "studio_post.py"), "qa", "--input", out_mp4])
    print(f"[studio] COMPLETE: {out_mp4}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
