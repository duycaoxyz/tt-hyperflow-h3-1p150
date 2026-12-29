#!/usr/bin/env python3
"""Lightweight local studio post-production & QA CLI (zero GPU contention).

Subcommands:
  captions    Generate word-level .srt and .ass subtitles from any audio/video file
  duck        Mix voiceover + music bed with automatic sidechain ducking and -16 LUFS master
  cutout      Remove background / cut out foreground subject to RGBA PNG (ONNX)
  interpolate Interpolate 24 fps video to 60 fps (or slow-mo) with motion-compensated optical flow
  qa          Automated QA: black frames, frozen frames, audio loudness/clipping, A/V sync
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path


def _fmt_srt_time(s: float) -> str:
    ms = int(round(s * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    sec, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"


def _fmt_ass_time(s: float) -> str:
    cs = int(round(s * 100))
    h, cs = divmod(cs, 360_000)
    m, cs = divmod(cs, 6_000)
    sec, cs = divmod(cs, 100)
    return f"{h:d}:{m:02d}:{sec:02d}.{cs:02d}"


def cmd_captions(args: argparse.Namespace) -> int:
    import librosa
    import soundfile as sf
    from faster_whisper import WhisperModel

    t0 = time.perf_counter()
    # Decode via ffmpeg -> 16 kHz mono WAV in /tmp so any .wav/.mp4 works without PyAV version issues
    tmp_wav = "/tmp/studio_cap_16k.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", args.input, "-ac", "1", "-ar", "16000", tmp_wav],
        check=True,
    )
    audio, _ = sf.read(tmp_wav, dtype="float32")
    model = WhisperModel(args.model, device="cpu", compute_type="int8")
    segments, info = model.transcribe(audio, word_timestamps=True, language=args.language)
    words = []
    for seg in segments:
        if seg.words:
            for w in seg.words:
                words.append({"start": float(w.start), "end": float(w.end), "word": w.word.strip()})
        else:
            words.append({"start": float(seg.start), "end": float(seg.end), "word": seg.text.strip()})

    # Group words into punchy 3-5 word caption lines
    chunks = []
    cur = []
    for w in words:
        cur.append(w)
        if len(cur) >= args.words_per_line or (w["word"] and w["word"][-1] in ".?!,"):
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)

    out_srt = Path(args.out_srt)
    out_srt.parent.mkdir(parents=True, exist_ok=True)
    srt_lines = []
    for idx, ch in enumerate(chunks, 1):
        txt = " ".join(w["word"] for w in ch)
        srt_lines.append(f"{idx}\n{_fmt_srt_time(ch[0]['start'])} --> {_fmt_srt_time(ch[-1]['end'])}\n{txt}\n")
    out_srt.write_text("\n".join(srt_lines), encoding="utf-8")

    if args.out_ass:
        ass_header = (
            "[Script Info]\nScriptType: v4.00+\nPlayResX: 1920\nPlayResY: 1080\n\n"
            "[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
            "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding\n"
            "Style: Default,DejaVu Sans,68,&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,4,2,2,80,80,90,1\n\n"
            "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        )
        ev = []
        for ch in chunks:
            txt = " ".join(w["word"] for w in ch)
            ev.append(f"Dialogue: 0,{_fmt_ass_time(ch[0]['start'])},{_fmt_ass_time(ch[-1]['end'])},Default,,0,0,0,,{txt}")
        Path(args.out_ass).write_text(ass_header + "\n".join(ev) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "captions_srt": str(out_srt),
                "captions_ass": args.out_ass or None,
                "language": info.language,
                "words": len(words),
                "lines": len(chunks),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
        )
    )
    return 0


def cmd_duck(args: argparse.Namespace) -> int:
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Duck music by ~10 dB whenever voice is active, then master to -16 LUFS / -1.5 dBTP
    fc = (
        f"[0:a]aformat=sample_rates=48000:channel_layouts=stereo,volume=1.0,asplit=2[vo_sc][vo_mix];"
        f"[1:a]aformat=sample_rates=48000:channel_layouts=stereo,volume={args.music_gain}[mus];"
        f"[mus][vo_sc]sidechaincompress=threshold=0.02:ratio=6:attack=25:release=350:makeup=1[mus_duck];"
        f"[vo_mix][mus_duck]amix=inputs=2:duration=longest:dropout_transition=2,"
        f"loudnorm=I=-16:TP=-1.5:LRA=11[out]"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", args.voice, "-i", args.music,
            "-filter_complex", fc, "-map", "[out]",
            "-c:a", "pcm_s24le" if out.suffix.lower() == ".wav" else "aac",
            *([] if out.suffix.lower() == ".wav" else ["-b:a", "256k"]),
            str(out),
        ],
        check=True,
    )
    print(json.dumps({"ducked_audio": str(out), "music_gain": args.music_gain, "target_lufs": -16}))
    return 0


def cmd_cutout(args: argparse.Namespace) -> int:
    from PIL import Image
    from rembg import remove

    t0 = time.perf_counter()
    inp = Image.open(args.input).convert("RGB")
    out_img = remove(inp)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out_img.save(out)
    print(json.dumps({"cutout_png": str(out), "size": list(out_img.size), "elapsed_s": round(time.perf_counter() - t0, 2)}))
    return 0


def cmd_interpolate(args: argparse.Namespace) -> int:
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    vf = f"minterpolate=fps={args.fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1"
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", args.input,
            "-vf", vf,
            "-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            str(out),
        ],
        check=True,
    )
    print(json.dumps({"interpolated_mp4": str(out), "fps": args.fps}))
    return 0


def cmd_qa(args: argparse.Namespace) -> int:
    path = args.input
    # 1. Stream probe
    probe = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path]
        ).decode()
    )
    v_stream = next((s for s in probe["streams"] if s["codec_type"] == "video"), None)
    a_stream = next((s for s in probe["streams"] if s["codec_type"] == "audio"), None)

    # 2. Black & freeze detection + audio volume
    res = subprocess.run(
        [
            "ffmpeg", "-i", path,
            "-vf", "blackdetect=d=0.2:pix_th=0.05,freezedetect=n=-60dB:d=1.0",
            "-af", "volumedetect",
            "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
    )
    log = res.stderr
    blacks = len(re.findall(r"black_start:", log))
    freezes = len(re.findall(r"freeze_start:", log))
    m_mean = re.search(r"mean_volume:\s*([-\d.]+)\s*dB", log)
    m_max = re.search(r"max_volume:\s*([-\d.]+)\s*dB", log)
    mean_db = float(m_mean.group(1)) if m_mean else None
    max_db = float(m_max.group(1)) if m_max else None

    v_dur = float(v_stream.get("duration", 0)) if v_stream else 0.0
    a_dur = float(a_stream.get("duration", 0)) if a_stream else 0.0
    sync_diff = abs(v_dur - a_dur) if (v_stream and a_stream) else 0.0

    issues = []
    if blacks > 0:
        issues.append(f"{blacks} black segment(s)")
    if freezes > 0:
        issues.append(f"{freezes} frozen segment(s)")
    if max_db is not None and max_db > -0.2:
        issues.append(f"audio clipping risk (max_volume={max_db} dB)")
    if sync_diff > 0.25:
        issues.append(f"A/V duration drift {sync_diff:.2f}s")

    report = {
        "file": path,
        "pass": len(issues) == 0,
        "video": {
            "width": v_stream.get("width") if v_stream else None,
            "height": v_stream.get("height") if v_stream else None,
            "duration_s": round(v_dur, 2),
            "black_segments": blacks,
            "freeze_segments": freezes,
        },
        "audio": {
            "duration_s": round(a_dur, 2),
            "mean_volume_db": mean_db,
            "max_volume_db": max_db,
        },
        "av_sync_diff_s": round(sync_diff, 3),
        "issues": issues,
    }
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Local studio post-production & QA CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_cap = sub.add_parser("captions")
    p_cap.add_argument("--input", required=True)
    p_cap.add_argument("--out-srt", required=True)
    p_cap.add_argument("--out-ass", default="")
    p_cap.add_argument("--model", default="base")
    p_cap.add_argument("--language", default=None)
    p_cap.add_argument("--words-per-line", type=int, default=4)
    p_cap.set_defaults(func=cmd_captions)

    p_dk = sub.add_parser("duck")
    p_dk.add_argument("--voice", required=True)
    p_dk.add_argument("--music", required=True)
    p_dk.add_argument("--output", required=True)
    p_dk.add_argument("--music-gain", type=float, default=0.55)
    p_dk.set_defaults(func=cmd_duck)

    p_cut = sub.add_parser("cutout")
    p_cut.add_argument("--input", required=True)
    p_cut.add_argument("--output", required=True)
    p_cut.set_defaults(func=cmd_cutout)

    p_int = sub.add_parser("interpolate")
    p_int.add_argument("--input", required=True)
    p_int.add_argument("--output", required=True)
    p_int.add_argument("--fps", type=int, default=60)
    p_int.set_defaults(func=cmd_interpolate)

    p_qa = sub.add_parser("qa")
    p_qa.add_argument("--input", required=True)
    p_qa.set_defaults(func=cmd_qa)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
