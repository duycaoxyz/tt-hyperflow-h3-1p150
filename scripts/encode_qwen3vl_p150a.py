#!/usr/bin/env python3
"""Phase 1b: Standalone 1x Blackhole p150a Qwen3-VL-32B prompt encoder for HyperFlow H3.

Wraps TrevSpacer's OnCardMiniMaxQwen3VL (Apache-2.0) in a clean one-shot CLI:
opens 1x p150a, encodes a text prompt (+ optional anchor/ref images), saves
`prompt_embeds` [1, L, 5120] and `minimax_token_tags` [L] to a `.pt` file,
and closes the device cleanly so DiT or Video VAE can take over Card B.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch

REF_DIR = "/mnt/t7-hot/hyperflow-h3-p150a/ref/tt-minimax-h3-3p150/tt_minimax_h3"
if REF_DIR not in sys.path:
    sys.path.insert(0, REF_DIR)

import ttnn
from h3_qwen3vl_card2 import (
    DEFAULT_BF16_LM_LAYERS,
    DEFAULT_L1_SMALL_BYTES,
    OnCardMiniMaxQwen3VL,
    load_image_tensor,
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Encode HyperFlow H3 prompt on 1x p150a (Qwen3-VL-32B)")
    ap.add_argument("--prompt", required=True, help="Text prompt (or @path/to/prompt.txt)")
    ap.add_argument("--image", action="append", default=[], help="Optional reference/anchor image(s)")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=576)
    ap.add_argument(
        "--ckpt",
        default="/var/lib/llama/models/hyperflow-h3/qwen3vl_32b_minimax_h3_bf16.safetensors",
    )
    ap.add_argument(
        "--tokenizer-dir",
        default="/root/t7/comfyui/app/comfy/text_encoders/qwen25_tokenizer",
    )
    ap.add_argument("--out", required=True, help="Output .pt path (dict with cond, minimax_token_tags)")
    ap.add_argument("--vit-device", choices=["cpu", "card"], default="cpu")
    ap.add_argument("--lm-dtype", default="bfloat8_b")
    args = ap.parse_args()

    prompt = args.prompt
    if prompt.startswith("@") and os.path.isfile(prompt[1:]):
        prompt = Path(prompt[1:]).read_text(encoding="utf-8").strip()

    images = None
    if args.image:
        images = [load_image_tensor(p, width=args.width, height=args.height, crop="disabled") for p in args.image]

    t0 = time.perf_counter()
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=DEFAULT_L1_SMALL_BYTES)
    try:
        enc = OnCardMiniMaxQwen3VL(
            dev,
            ckpt_path=args.ckpt,
            tokenizer_dir=args.tokenizer_dir,
            lm_weight_dtype=getattr(ttnn, args.lm_dtype),
            vit_fp32=True,
            fidelity="HiFi4",
            fp32_acc=True,
            bf16_layers=DEFAULT_BF16_LM_LAYERS,
            fuse_swiglu=True,
            vit_device=args.vit_device,
            attn_bf16=True,
            tp=1,
        )
        res = enc.encode(prompt, images=images)
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "prompt": prompt,
            "cond": res["cond"].to(torch.bfloat16).cpu(),
            "minimax_token_tags": res["minimax_token_tags"].cpu(),
            "seq_len": int(res["seq_len"]),
            "load_s": round(enc.load_s, 2),
            "encode_s": round(res["total_s"], 3),
        }
        torch.save(payload, out_path)
        print(
            f"[encode_qwen3vl_p150a] saved {out_path} shape={tuple(payload['cond'].shape)} "
            f"seq={payload['seq_len']} load={enc.load_s:.2f}s encode={res['total_s']:.3f}s "
            f"total={time.perf_counter()-t0:.2f}s",
            flush=True,
        )
    finally:
        ttnn.close_mesh_device(dev)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
