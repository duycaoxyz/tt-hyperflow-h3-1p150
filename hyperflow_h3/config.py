"""Configuration and memory-budget modeling for HyperFlow H3 Flash on 1x Blackhole p150a."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

RANK_MULTIPLE = 64  # 2 Blackhole Tensix tiles (32 each)
TILE_SIZE = 32


def pad_to_multiple(value: int, multiple: int = RANK_MULTIPLE) -> int:
    return ((value + multiple - 1) // multiple) * multiple


@dataclass(frozen=True)
class HyperFlowFlashConfig:
    num_attention_heads: int = 56
    attention_head_dim: int = 128
    hidden_size: int = 5376
    num_layers: int = 50
    num_refiner_layers: int = 2
    ffn_dim: int = 14336
    in_channels: int = 24
    audio_in_channels: int = 32
    patch_size: tuple[int, int, int] = (1, 2, 2)
    text_dim: int = 5120
    freq_dim: int = 256
    time_embed_hidden_dim: int = 5376
    time_embed_dim: int = 16
    rope_freq_dim: int = 16
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    qk_norm_eps: float = 1e-5
    final_norm_eps: float = 1e-5
    hyperflow_gate: float = 0.25
    dropped_blocks: tuple[int, ...] = (6, 21, 22)
    lowrank_ranks: dict[str, int] = field(default_factory=dict)

    @property
    def inner_dim(self) -> int:
        return self.num_attention_heads * self.attention_head_dim

    @property
    def rotary_dim(self) -> int:
        # 3 axes (t, h, w) * 2 (cos/sin pair) * rope_freq_dim = 96
        return 3 * 2 * self.rope_freq_dim

    @property
    def kept_blocks(self) -> tuple[int, ...]:
        dropped = set(self.dropped_blocks)
        return tuple(i for i in range(self.num_layers) if i not in dropped)

    @property
    def padded_time_embed_dim(self) -> int:
        return pad_to_multiple(self.time_embed_dim, TILE_SIZE)

    def rank_for(self, module_path: str, multiple: int = RANK_MULTIPLE) -> int | None:
        raw = self.lowrank_ranks.get(module_path)
        if raw is None:
            return None
        return pad_to_multiple(int(raw), multiple)

    @classmethod
    def from_json(cls, path: str | Path) -> HyperFlowFlashConfig:
        raw: dict[str, Any] = json.loads(Path(path).read_text())
        return cls(
            num_attention_heads=int(raw["num_attention_heads"]),
            attention_head_dim=int(raw["attention_head_dim"]),
            hidden_size=int(raw["hidden_size"]),
            num_layers=int(raw["num_layers"]),
            num_refiner_layers=int(raw["num_refiner_layers"]),
            ffn_dim=int(raw["ffn_dim"]),
            in_channels=int(raw["in_channels"]),
            audio_in_channels=int(raw["audio_in_channels"]),
            patch_size=tuple(int(x) for x in raw["patch_size"]),
            text_dim=int(raw["text_dim"]),
            freq_dim=int(raw["freq_dim"]),
            time_embed_hidden_dim=int(raw["time_embed_hidden_dim"]),
            time_embed_dim=int(raw["time_embed_dim"]),
            rope_freq_dim=int(raw["rope_freq_dim"]),
            rope_theta=float(raw["rope_theta"]),
            norm_eps=float(raw["norm_eps"]),
            qk_norm_eps=float(raw["qk_norm_eps"]),
            final_norm_eps=float(raw["final_norm_eps"]),
            hyperflow_gate=float(raw["hyperflow_gate"]),
            dropped_blocks=tuple(sorted(int(b) for b in raw.get("dropped_blocks") or ())),
            lowrank_ranks={str(k): int(v) for k, v in (raw.get("lowrank_ranks") or {}).items()},
        )

    def estimate_dram_gb(self, profile: str = "bfp8_bfp4") -> dict[str, float]:
        """Estimate 1x p150a DRAM footprint (GiB) with native factored low-rank projections."""
        # Bytes per element including block-float shared exponent overhead (tile = 1024 elems):
        # BFP8_B = 1088 B / 1024 = 1.0625 B/elem, BFP4_B = 576 B / 1024 = 0.5625 B/elem, BF16 = 2.0 B/elem
        bpe_bfp8 = 1088.0 / 1024.0
        bpe_bfp4 = 576.0 / 1024.0
        bpe_bf16 = 2.0

        attn_bpe = bpe_bfp8 if profile in ("bfp8_bfp4", "bfp8") else bpe_bf16
        ffn_bpe_mid = bpe_bfp4 if profile == "bfp8_bfp4" else (bpe_bfp8 if profile == "bfp8" else bpe_bf16)

        attn_bytes = 0.0
        ffn_bytes = 0.0
        other_bytes = 0.0

        bookends = {self.kept_blocks[0], self.kept_blocks[-1]}
        h, inner, ffn = self.hidden_size, self.inner_dim, self.ffn_dim

        for blk in self.kept_blocks:
            prefix = f"transformer_blocks.{blk}"
            ffn_bpe = bpe_bfp8 if (profile == "bfp8_bfp4" and blk in bookends) else ffn_bpe_mid

            for name, in_d, out_d in (
                ("attn.to_q", h, inner),
                ("attn.to_k", h, inner),
                ("attn.to_v", h, inner),
                ("attn.to_out.0", inner, h),
            ):
                r = self.rank_for(f"{prefix}.{name}")
                elems = (in_d * r + r * out_d) if r is not None else (in_d * out_d)
                attn_bytes += elems * attn_bpe

            for name, in_d, out_d in (
                ("ff.net.0.proj", h, 2 * ffn),
                ("ff.net.2", ffn, h),
            ):
                r = self.rank_for(f"{prefix}.{name}")
                elems = (in_d * r + r * out_d) if r is not None else (in_d * out_d)
                ffn_bytes += elems * ffn_bpe

            # AdaLN proj (time_embed_dim -> 3 * 6 * h) + norms
            other_bytes += (self.padded_time_embed_dim * 18 * h + 18 * h + 2 * h + 2 * self.attention_head_dim) * bpe_bf16

        # TokenRefiner (2 layers) + proj_in/out + audio_proj_in/out + context_embedder + norm_out
        refiner_per_layer = (3 * h * inner + inner * h + h * 2 * ffn + ffn * h) * bpe_bf16
        other_bytes += self.num_refiner_layers * refiner_per_layer
        other_bytes += (self.text_dim * h + 96 * h * 2 + self.audio_in_channels * h * 2 + 32 * 2 * h) * bpe_bf16

        gib = 1024.0**3
        return {
            "attn_gib": attn_bytes / gib,
            "ffn_gib": ffn_bytes / gib,
            "other_gib": other_bytes / gib,
            "total_gib": (attn_bytes + ffn_bytes + other_bytes) / gib,
        }
