#!/usr/bin/env python3
"""On-silicon 1x Blackhole p150a parity & benchmark suite for HyperFlow H3 Flash."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

CACHE_ROOT = Path(os.environ.get("HYPERFLOW_CACHE_DIR", Path.home() / ".cache" / "tt-hyperflow-h3-1p150"))
CACHE_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TT_METAL_CACHE_PATH", str(CACHE_ROOT / "tt-metal-cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_ROOT))
os.environ.setdefault("TMPDIR", str(CACHE_ROOT / "tmp"))
(CACHE_ROOT / "tmp").mkdir(parents=True, exist_ok=True)

import torch
import ttnn

from hyperflow_h3.config import HyperFlowFlashConfig
from hyperflow_h3.packing import (
    build_t2va_layout,
    compute_3d_rope,
    patchify_video,
    prepare_interleaved_rope_tables,
    unpatchify_video,
)
from hyperflow_h3.reference_torch import HyperFlowBlockRef, load_block_state_from_dir
from hyperflow_h3.scheduler import AUDIO_SHIFT, MiniMaxH3Scheduler, VIDEO_SHIFT
from hyperflow_h3.tt_dit import HyperFlowP150Engine, TTBlock, make_interleaved_rot_matrix


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    x = a.detach().float().flatten()
    y = b.detach().float().flatten()
    x = x - x.mean()
    y = y - y.mean()
    denom = x.norm() * y.norm()
    if denom.item() == 0.0:
        return 1.0 if torch.allclose(x, y) else 0.0
    return float(torch.dot(x, y) / denom)


def run_single_block_parity(
    device: ttnn.Device,
    model_dir: Path,
    block_idx: int,
    profile: str,
    seq_len: int = 128,
) -> dict:
    cfg = HyperFlowFlashConfig.from_json(model_dir / "config.json")
    state = load_block_state_from_dir(model_dir, block_idx)

    torch.manual_seed(42 + block_idx)
    x = torch.randn(1, seq_len, cfg.hidden_size, dtype=torch.bfloat16) * 0.1
    temb = torch.randn(3, cfg.time_embed_dim, dtype=torch.float32) * 0.5
    adaln_idx = torch.randint(0, 9, (seq_len,), dtype=torch.int64)
    pos = torch.randint(0, 16, (seq_len, 3)).float()
    cos_hs, sin_hs = compute_3d_rope(pos, cfg.rope_freq_dim, cfg.rope_theta)
    cos_i, sin_i = prepare_interleaved_rope_tables(cos_hs, sin_hs, cfg.attention_head_dim)

    ref_blk = HyperFlowBlockRef(state, cfg)
    t0 = time.perf_counter()
    ref_out = ref_blk.forward(x.float(), temb, adaln_idx, cos_hs, sin_hs)
    ref_s = time.perf_counter() - t0

    attn_dt = ttnn.bfloat16 if profile == "bf16" else ttnn.bfloat8_b
    ffn_dt = ttnn.bfloat16 if profile == "bf16" else (ttnn.bfloat4_b if profile == "bfp8_bfp4" else ttnn.bfloat8_b)

    tt_blk = TTBlock(block_idx, state, cfg, device, attn_dtype=attn_dt, ffn_dtype=ffn_dt, ff_chunk_tokens=4096)
    rot_mat_tt = ttnn.from_torch(
        make_interleaved_rot_matrix(cfg.attention_head_dim, cfg.rotary_dim),
        dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    cos_tt = ttnn.from_torch(cos_i.to(torch.bfloat16).reshape(1, 1, seq_len, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    sin_tt = ttnn.from_torch(sin_i.to(torch.bfloat16).reshape(1, 1, seq_len, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    x_tt = ttnn.from_torch(x.unsqueeze(0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    mm_cfg = ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
    sdpa_cfg = ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False)
    grid = device.compute_with_storage_grid_size()
    sdpa_prog = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(grid.x, grid.y), q_chunk_size=128, k_chunk_size=128, exp_approx_mode=False)

    adaln_idx_tt = ttnn.from_torch(adaln_idx.to(torch.int32).reshape(1, seq_len), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    # Warmup + timed run
    t1 = time.perf_counter()
    y_tt = tt_blk.forward(x_tt, temb, adaln_idx_tt, cos_tt, sin_tt, rot_mat_tt, mm_cfg, sdpa_cfg, sdpa_prog)
    ttnn.synchronize_device(device)
    tt_s = time.perf_counter() - t1

    y_cpu = ttnn.to_torch(y_tt).reshape(1, seq_len, cfg.hidden_size).float()
    score = pcc(ref_out, y_cpu)
    max_abs = float((ref_out - y_cpu).abs().max().item())
    rel_l2 = float((ref_out - y_cpu).norm() / ref_out.norm())

    ttnn.deallocate(y_tt)
    ttnn.deallocate(adaln_idx_tt)
    ttnn.deallocate(x_tt)
    ttnn.deallocate(cos_tt)
    ttnn.deallocate(sin_tt)
    ttnn.deallocate(rot_mat_tt)
    tt_blk.deallocate()
    del state, ref_blk
    gc.collect()

    res = {
        "block_idx": block_idx,
        "profile": profile,
        "seq_len": seq_len,
        "pcc": round(score, 6),
        "max_abs": round(max_abs, 5),
        "rel_l2": round(rel_l2, 5),
        "cpu_s": round(ref_s, 3),
        "p150a_s": round(tt_s, 3),
    }
    print(json.dumps(res))
    return res


def run_full_47_block_bench(
    device: ttnn.Device,
    model_dir: Path,
    profile: str = "bfp8",
    steps: int = 6,
    height: int = 512,
    width: int = 896,
    num_frames: int = 73,
    prompt_embeds_path: str | None = None,
    out_latents_path: str = "./outputs/latents_av.pt",
    seed: int = 42,
    attn_mode: str = "auto",
    ff_chunk_tokens: int = 8192,
) -> dict:
    print(f"Loading all 47 blocks ({profile}, attn={attn_mode}, ff_chunk={ff_chunk_tokens}) onto 1x Blackhole p150a...")
    engine = HyperFlowP150Engine(
        model_dir,
        device,
        profile=profile,
        ff_chunk_tokens=ff_chunk_tokens,
        attn_mode=attn_mode,
    )
    print(f"Loaded {len(engine.blocks)} blocks in {engine.load_seconds:.2f} s")

    prompt_list = [p.strip() for p in prompt_embeds_path.split(",")] if prompt_embeds_path else [None]
    out_list = [o.strip() for o in out_latents_path.split(",")]
    if len(prompt_list) != len(out_list):
        raise ValueError("Comma-separated --prompt-embeds and --out-latents must have the same count")

    all_res = []
    for shot_idx, (p_path, o_path) in enumerate(zip(prompt_list, out_list)):
        shot_seed = seed + shot_idx * 101
        if p_path:
            p_data = torch.load(p_path, map_location="cpu", weights_only=False)
            t_emb = p_data["text_embeds"].float()
            num_text = int(t_emb.shape[1])
            print(f"[shot {shot_idx+1}/{len(prompt_list)}] Loaded Qwen3-VL prompt: shape={tuple(t_emb.shape)}", flush=True)
        else:
            num_text = 32
            torch.manual_seed(shot_seed)
            t_emb = torch.randn(1, num_text, 5120) * 0.1

        layout = build_t2va_layout(num_text_tokens=num_text, height=height, width=width, num_frames=num_frames)
        print(f"[shot {shot_idx+1}/{len(prompt_list)}] Packed seq={layout.sequence_length} (padded={layout.padded_length}), V={layout.video_indices.numel()}, A={layout.audio_indices.numel()}", flush=True)

        gen = torch.Generator().manual_seed(shot_seed)
        v_lat = torch.randn((1, 24, layout.num_latent_frames, layout.latent_h, layout.latent_w), generator=gen)
        a_lat = torch.randn((1, layout.audio_indices.numel(), 32), generator=gen)

        v_sched = MiniMaxH3Scheduler(VIDEO_SHIFT)
        a_sched = MiniMaxH3Scheduler(AUDIO_SHIFT)
        v_sched.set_flash_steps(steps)
        a_sched.set_flash_steps(steps)

        step_times: list[float] = []
        for i in range(steps):
            ts = torch.tensor([v_sched.timesteps[i].item(), a_sched.timesteps[i].item()], dtype=torch.float32)
            ep = torch.tensor([v_sched.endpoints[i].item(), a_sched.endpoints[i].item()], dtype=torch.float32)
            v_tok = patchify_video(v_lat)
            t0 = time.perf_counter()
            v_pred, a_pred = engine.forward(v_tok, a_lat, t_emb, layout, ts, ep)
            ttnn.synchronize_device(device)
            dt = time.perf_counter() - t0
            step_times.append(round(dt, 3))
            v_lat = v_sched.step(unpatchify_video(v_pred, layout.num_latent_frames, layout.latent_h, layout.latent_w), i, v_lat)
            a_lat = a_sched.step(a_pred, i, a_lat)
            print(f"  [shot {shot_idx+1}] step {i+1}/{steps}: {dt:.3f} s  v_std={v_lat.std().item():.4f}  a_std={a_lat.std().item():.4f}", flush=True)

        out_path = Path(o_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"video_latents": v_lat, "audio_latents": a_lat, "step_times": step_times}, out_path)
        res = {
            "shot": shot_idx + 1,
            "profile": profile,
            "blocks": len(engine.blocks),
            "load_s": round(engine.load_seconds, 2),
            "seq_padded": layout.padded_length,
            "steps": steps,
            "step_times_s": step_times,
            "total_denoise_s": round(sum(step_times), 3),
            "latents_path": str(out_path),
        }
        print(json.dumps(res), flush=True)
        all_res.append(res)

    engine.deallocate()
    return all_res[-1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.environ.get("HYPERFLOW_MODEL_DIR", "./models/fl2va_bf16"))
    ap.add_argument("--mode", choices=["parity", "bench", "all"], default="all")
    ap.add_argument("--profile", choices=["bf16", "bfp8", "bfp8_bfp4"], default="bfp8")
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--width", type=int, default=896)
    ap.add_argument("--frames", type=int, default=73)
    ap.add_argument("--prompt-embeds", default=None)
    ap.add_argument("--out-latents", default="./outputs/latents_av.pt")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--attn-mode", choices=["auto", "dense", "sparse"], default="auto")
    ap.add_argument("--ff-chunk-tokens", type=int, default=8192)
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    use_mesh = args.attn_mode in ("auto", "sparse") and hasattr(ttnn, "open_mesh_device")
    if use_mesh:
        device = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=65536)
    else:
        device = ttnn.open_device(device_id=0, l1_small_size=65536)
    try:
        if args.mode in ("parity", "all"):
            print("=== SINGLE-BLOCK SILICON PARITY (Block 0 dense, Block 1 SVD low-rank) ===")
            for blk in (0, 1):
                for prof in ("bf16", "bfp8", "bfp8_bfp4"):
                    run_single_block_parity(device, model_dir, blk, prof, seq_len=128)
        if args.mode in ("bench", "all"):
            print("=== FULL 47-BLOCK 13.7B RESIDENT BENCHMARK ===")
            run_full_47_block_bench(
                device, model_dir, profile=args.profile, steps=args.steps,
                height=args.height, width=args.width, num_frames=args.frames,
                prompt_embeds_path=args.prompt_embeds, out_latents_path=args.out_latents,
                seed=args.seed, attn_mode=args.attn_mode, ff_chunk_tokens=args.ff_chunk_tokens,
            )
    finally:
        if use_mesh:
            ttnn.close_mesh_device(device)
        else:
            ttnn.close_device(device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
