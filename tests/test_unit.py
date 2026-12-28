"""Card-free unit tests for HyperFlow H3 Flash 1x p150a runtime."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from hyperflow_h3.config import HyperFlowFlashConfig, RANK_MULTIPLE, pad_to_multiple
from hyperflow_h3.packing import (
    align_num_frames,
    audio_latent_num_frames,
    build_t2va_layout,
    compute_3d_rope,
    patchify_video,
    prepare_interleaved_rope_tables,
    rope_channel_permutation,
    unpatchify_video,
    video_latent_num_frames,
)
from hyperflow_h3.reference_torch import FlashTimeEmbeddingRef, HyperFlowBlockRef, apply_halfsplit_rope
from hyperflow_h3.scheduler import AUDIO_SHIFT, FLASH_SIGMA_GRIDS, MiniMaxH3Scheduler, VIDEO_SHIFT

CONFIG_PATH = Path(__file__).parent / "fixtures" / "fl2va_config.json"


def test_config_and_memory_budget() -> None:
    cfg = HyperFlowFlashConfig.from_json(CONFIG_PATH)
    assert cfg.num_layers == 50
    assert cfg.dropped_blocks == (6, 21, 22)
    assert len(cfg.kept_blocks) == 47
    assert len(cfg.lowrank_ranks) == 102
    assert cfg.hyperflow_gate == 0.25
    assert cfg.rotary_dim == 96

    for k, r in cfg.lowrank_ranks.items():
        padded = cfg.rank_for(k, RANK_MULTIPLE)
        assert padded is not None and padded >= r and padded % 64 == 0

    mem_mixed = cfg.estimate_dram_gb("bfp8_bfp4")
    mem_bfp8 = cfg.estimate_dram_gb("bfp8")
    assert 9.0 <= mem_mixed["total_gib"] <= 12.5, f"unexpected mixed DRAM: {mem_mixed}"
    assert 13.5 <= mem_bfp8["total_gib"] <= 16.5, f"unexpected bfp8 DRAM: {mem_bfp8}"
    print(f"DRAM budget verified: bfp8_bfp4={mem_mixed['total_gib']:.2f} GiB, bfp8={mem_bfp8['total_gib']:.2f} GiB")


def test_scheduler_and_two_time() -> None:
    for steps in (4, 6, 8):
        vs = MiniMaxH3Scheduler(shift=VIDEO_SHIFT)
        as_ = MiniMaxH3Scheduler(shift=AUDIO_SHIFT)
        vs.set_flash_steps(steps)
        as_.set_flash_steps(steps)
        assert len(vs.timesteps) == steps
        assert len(vs.endpoints) == steps
        assert vs.sigmas[0].item() == 1.0 and vs.sigmas[-1].item() == 0.0
        assert as_.sigmas[0].item() == 1.0 and as_.sigmas[-1].item() == 0.0

    # Euler step sanity
    sched = MiniMaxH3Scheduler(shift=VIDEO_SHIFT)
    sched.set_flash_steps(6)
    x = torch.zeros(1, 4)
    v = torch.ones(1, 4)
    for i in range(6):
        x = sched.step(v, i, x)
    assert torch.allclose(x, torch.ones(1, 4), atol=1e-5)


def test_packing_and_rope_interleaved_equivalence() -> None:
    assert align_num_frames(124) == 124
    assert video_latent_num_frames(124) == 37
    assert audio_latent_num_frames(124) == 207

    layout = build_t2va_layout(num_text_tokens=32, height=768, width=1344, num_frames=124)
    assert layout.padded_length % 32 == 0
    assert layout.video_indices.numel() == 37 * (48 // 2) * (84 // 2)  # 37 * 24 * 42 = 37296

    # Patchify / unpatchify roundtrip
    lat = torch.randn(1, 24, 37, 48, 84)
    rt = unpatchify_video(patchify_video(lat), 37, 48, 84)
    assert torch.equal(lat, rt)

    # Exact mathematical equivalence between half-split RoPE and interleaved (x * cos + (x @ R) * sin)
    pos = layout.position_ids[:64]
    cos_hs, sin_hs = compute_3d_rope(pos)
    cos_i, sin_i = prepare_interleaved_rope_tables(cos_hs, sin_hs, head_dim=128)
    perm = rope_channel_permutation(128, 96)

    q = torch.randn(1, 4, 64, 128)
    k = torch.randn(1, 4, 64, 128)
    q_ref = apply_halfsplit_rope(q, cos_hs, sin_hs)
    k_ref = apply_halfsplit_rope(k, cos_hs, sin_hs)

    rot = torch.zeros(128, 128)
    for i in range(0, 96, 2):
        rot[i + 1, i] = -1.0
        rot[i, i + 1] = 1.0

    q_p = q[..., perm]
    k_p = k[..., perm]
    q_int = q_p * cos_i.unsqueeze(0).unsqueeze(0) + (q_p @ rot) * sin_i.unsqueeze(0).unsqueeze(0)
    k_int = k_p * cos_i.unsqueeze(0).unsqueeze(0) + (k_p @ rot) * sin_i.unsqueeze(0).unsqueeze(0)

    # Q . K^T must match to float32 precision!
    dots_ref = torch.matmul(q_ref, k_ref.transpose(-1, -2))
    dots_int = torch.matmul(q_int, k_int.transpose(-1, -2))
    max_err = (dots_ref - dots_int).abs().max().item()
    assert max_err < 1e-4, f"RoPE dot-product mismatch: {max_err}"
    print(f"RoPE interleaved equivalence verified: max |Q.K^T diff| = {max_err:.2e}")


def test_tiny_block_forward_dense_and_lowrank() -> None:
    cfg = HyperFlowFlashConfig(
        num_attention_heads=4,
        attention_head_dim=128,
        hidden_size=256,
        num_layers=2,
        ffn_dim=512,
        time_embed_dim=16,
    )
    h, inner, ffn = cfg.hidden_size, cfg.inner_dim, cfg.ffn_dim
    # Low-rank block with rank=70 -> padded to 128 (multiple of 64)
    r = 70
    state = {
        "norm1.weight": torch.ones(h),
        "norm2.weight": torch.ones(h),
        "adaln_proj.linear.weight": torch.randn(3 * 6 * h, 16) * 0.02,
        "adaln_proj.linear.bias": torch.zeros(3 * 6 * h),
        "attn.norm_q.weight": torch.ones(128),
        "attn.norm_k.weight": torch.ones(128),
        "attn.to_q.down.weight": torch.randn(r, h) * 0.02,
        "attn.to_q.up.weight": torch.randn(inner, r) * 0.02,
        "attn.to_k.down.weight": torch.randn(r, h) * 0.02,
        "attn.to_k.up.weight": torch.randn(inner, r) * 0.02,
        "attn.to_v.weight": torch.randn(inner, h) * 0.02,
        "attn.to_out.0.weight": torch.randn(h, inner) * 0.02,
        "ff.net.0.proj.down.weight": torch.randn(r, h) * 0.02,
        "ff.net.0.proj.up.weight": torch.randn(2 * ffn, r) * 0.02,
        "ff.net.2.weight": torch.randn(h, ffn) * 0.02,
    }
    blk_unpadded = HyperFlowBlockRef(state, cfg, pad_multiple=0)
    blk_padded = HyperFlowBlockRef(state, cfg, pad_multiple=64)

    x = torch.randn(1, 32, h)
    temb = torch.randn(3, 16)
    adaln_idx = torch.zeros(32, dtype=torch.int64)
    cos, sin = compute_3d_rope(torch.zeros(32, 3))

    y0 = blk_unpadded.forward(x, temb, adaln_idx, cos, sin)
    y1 = blk_padded.forward(x, temb, adaln_idx, cos, sin)
    diff = (y0 - y1).abs().max().item()
    assert diff < 1e-5, f"64-padding changed low-rank output: {diff}"
    print(f"Low-rank 64-padding invariance verified: max diff = {diff:.2e}")


def test_sparse_route_plan_and_policy() -> None:
    from hyperflow_h3.bh_kernels import adaptive_k_min_for_plan, sparse_sdpa_geometry
    from hyperflow_h3.tt_dit import build_t2va_route_plan, should_use_sparse_step

    # Hybrid dense-early / sparse-late policy
    assert not should_use_sparse_step(10240, 0.5, "auto")
    assert should_use_sparse_step(37632, 0.9, "auto")
    assert not should_use_sparse_step(63488, 0.95, "auto")
    assert should_use_sparse_step(63488, 0.70, "auto")
    assert not should_use_sparse_step(63488, 0.20, "dense")
    assert should_use_sparse_step(10240, 0.95, "sparse")

    for name, (h, w, f) in (
        ("896x512x73f", (512, 896, 73)),
        ("1344x768x124f", (768, 1344, 124)),
        ("1024x576x362f", (576, 1024, 362)),
    ):
        layout = build_t2va_layout(num_text_tokens=64, height=h, width=w, num_frames=f)
        plan = build_t2va_route_plan(layout)
        assert plan["audio_q_range"] is not None, f"missing dense audio_q_range for {name}"
        k_early, k_mid = int(plan["k_early"]), int(plan["k_mid"])
        assert 1 <= k_mid <= k_early <= int(plan["n_k"])
        k_min = adaptive_k_min_for_plan(plan, k_mid)
        assert 1 <= k_min <= k_mid
        geom = sparse_sdpa_geometry(layout.sequence_length, layout.padded_length, k_mid)
        assert geom["q_num_chunks"] > 0 and geom["k_num_super"] > 0
        print(f"Sparse plan {name}: S={layout.padded_length}, n_k={plan['n_k']}, k_early={k_early}, k_mid={k_mid}, k_min={k_min}, audio_q={plan['audio_q_range']}")


if __name__ == "__main__":
    test_config_and_memory_budget()
    test_scheduler_and_two_time()
    test_packing_and_rope_interleaved_equivalence()
    test_tiny_block_forward_dense_and_lowrank()
    test_sparse_route_plan_and_policy()
    print("ALL UNIT TESTS PASSED")
