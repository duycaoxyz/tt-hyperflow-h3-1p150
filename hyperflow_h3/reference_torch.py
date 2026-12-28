"""Pure PyTorch reference implementation of HyperFlow H3 Flash for exact parity testing."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from .config import HyperFlowFlashConfig, RANK_MULTIPLE, pad_to_multiple


class RMSNormRef(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rms).to(x.dtype) * self.weight.to(x.dtype)


class LowRankLinearRef(nn.Module):
    def __init__(self, down: torch.Tensor, up: torch.Tensor, pad_multiple: int = RANK_MULTIPLE) -> None:
        super().__init__()
        r_raw = down.shape[0]
        r_pad = pad_to_multiple(r_raw, pad_multiple) if pad_multiple > 0 else r_raw
        if r_pad > r_raw:
            down = F.pad(down, (0, 0, 0, r_pad - r_raw))
            up = F.pad(up, (0, r_pad - r_raw))
        self.down = down  # [r_pad, in]
        self.up = up      # [out, r_pad]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(x, self.down.to(x.dtype)), self.up.to(x.dtype))


class FlashTimeEmbeddingRef:
    """Exact two-time embedding: emb_t + gate * (emb_r - emb_t) in float64/float32."""

    def __init__(
        self,
        time_state: dict[str, torch.Tensor],
        endpoint_state: dict[str, torch.Tensor],
        gate: float = 0.25,
        freq_dim: int = 256,
        max_period: float = 10000.0,
    ) -> None:
        self.time = time_state
        self.endpoint = endpoint_state
        self.gate = float(gate)
        self.freq_dim = int(freq_dim)
        self.max_period = float(max_period)

    def _project(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(-torch.log(torch.tensor(self.max_period, dtype=torch.float64)) * torch.arange(half) / half)
        arg = t.double().reshape(-1, 1) * freqs
        return torch.cat([torch.cos(arg), torch.sin(arg)], dim=-1)

    @staticmethod
    def _mlp(state: dict[str, torch.Tensor], freq: torch.Tensor) -> torch.Tensor:
        h = F.silu(freq @ state["linear_1.weight"].double().T + state["linear_1.bias"].double())
        return h @ state["linear_2.weight"].double().T + state["linear_2.bias"].double()

    def __call__(self, t: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        emb_t = self._mlp(self.time, self._project(t))
        emb_r = self._mlp(self.endpoint, self._project(r))
        return (emb_t + self.gate * (emb_r - emb_t)).float()


def apply_halfsplit_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply 96/128 half-split RoPE to x of shape [B, H, S, 128] with cos/sin [S, 96]."""
    rot_dim = cos.shape[-1]
    half = rot_dim // 2
    x_rot = x[..., :rot_dim]
    x_pass = x[..., rot_dim:]
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    c = cos.to(x.dtype).unsqueeze(0).unsqueeze(0)
    s = sin.to(x.dtype).unsqueeze(0).unsqueeze(0)
    return torch.cat([x_rot * c + rotated * s, x_pass], dim=-1)


def _make_linear(state: dict[str, torch.Tensor], key: str, pad_multiple: int = RANK_MULTIPLE):
    if f"{key}.down.weight" in state:
        return LowRankLinearRef(state[f"{key}.down.weight"], state[f"{key}.up.weight"], pad_multiple=pad_multiple)
    w = state[f"{key}.weight"]
    return lambda x, _w=w: F.linear(x, _w.to(x.dtype))


class HyperFlowBlockRef:
    """Single HyperFlow H3 Flash transformer block in pure PyTorch (dense or low-rank)."""

    def __init__(
        self,
        block_state: dict[str, torch.Tensor],
        cfg: HyperFlowFlashConfig,
        pad_multiple: int = RANK_MULTIPLE,
    ) -> None:
        self.cfg = cfg
        self.norm1_w = block_state["norm1.weight"]
        self.norm2_w = block_state["norm2.weight"]
        self.adaln_w = block_state["adaln_proj.linear.weight"]
        self.adaln_b = block_state["adaln_proj.linear.bias"]
        self.norm_q_w = block_state["attn.norm_q.weight"]
        self.norm_k_w = block_state["attn.norm_k.weight"]
        self.to_q = _make_linear(block_state, "attn.to_q", pad_multiple)
        self.to_k = _make_linear(block_state, "attn.to_k", pad_multiple)
        self.to_v = _make_linear(block_state, "attn.to_v", pad_multiple)
        self.to_out = _make_linear(block_state, "attn.to_out.0", pad_multiple)
        self.ff1 = _make_linear(block_state, "ff.net.0.proj", pad_multiple)
        self.ff2 = _make_linear(block_state, "ff.net.2", pad_multiple)

    @staticmethod
    def _rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * w.to(x.dtype)

    @torch.no_grad()
    def forward(
        self,
        hidden: torch.Tensor,        # [1, S, H]
        temb: torch.Tensor,          # [num_slots, time_embed_dim]
        adaln_indices: torch.Tensor, # [S] int64
        cos: torch.Tensor,           # [S, 96]
        sin: torch.Tensor,           # [S, 96]
    ) -> torch.Tensor:
        h_dim = self.cfg.hidden_size
        n_heads = self.cfg.num_attention_heads
        head_dim = self.cfg.attention_head_dim

        # AdaLN projection: [num_slots, 3 * 6 * H] -> [num_slots * 3, 6, H]
        mod = F.linear(F.silu(temb).to(self.adaln_w.dtype), self.adaln_w, self.adaln_b)
        mod = mod.reshape(-1, 3, 6, h_dim).reshape(-1, 6, h_dim).to(hidden.dtype)
        # Per-row select
        m = mod.index_select(0, adaln_indices)  # [S, 6, H]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = m.unbind(dim=1)

        h = self._rms(hidden, self.norm1_w, self.cfg.norm_eps)
        h = h * (1.0 + scale_msa.unsqueeze(0)) + shift_msa.unsqueeze(0)

        q = self.to_q(h).reshape(1, -1, n_heads, head_dim).transpose(1, 2)  # [1, H, S, D]
        k = self.to_k(h).reshape(1, -1, n_heads, head_dim).transpose(1, 2)
        v = self.to_v(h).reshape(1, -1, n_heads, head_dim).transpose(1, 2)

        q = apply_halfsplit_rope(self._rms(q, self.norm_q_w, self.cfg.qk_norm_eps), cos, sin)
        k = apply_halfsplit_rope(self._rms(k, self.norm_k_w, self.cfg.qk_norm_eps), cos, sin)

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attn_out = attn_out.transpose(1, 2).reshape(1, -1, n_heads * head_dim)
        attn_out = self.to_out(attn_out)

        hidden = hidden + gate_msa.unsqueeze(0) * attn_out

        n2 = self._rms(hidden, self.norm2_w, self.cfg.norm_eps)
        n2 = n2 * (1.0 + scale_mlp.unsqueeze(0)) + shift_mlp.unsqueeze(0)
        up, gate = self.ff1(n2).chunk(2, dim=-1)
        ff_out = self.ff2(up * F.silu(gate))
        return hidden + gate_mlp.unsqueeze(0) * ff_out


def load_block_state_from_dir(model_dir: str | Path, block_idx: int) -> dict[str, torch.Tensor]:
    """Load only one transformer block's tensors from sharded fl2va_bf16 safetensors."""
    model_dir = Path(model_dir)
    index = json.loads((model_dir / "diffusion_pytorch_model.safetensors.index.json").read_text())
    prefix = f"transformer_blocks.{block_idx}."
    by_shard: dict[str, list[str]] = {}
    for key, shard in index["weight_map"].items():
        if key.startswith(prefix):
            by_shard.setdefault(shard, []).append(key)
    state: dict[str, torch.Tensor] = {}
    for shard, keys in by_shard.items():
        with safe_open(str(model_dir / shard), framework="pt", device="cpu") as f:
            for k in keys:
                state[k[len(prefix):]] = f.get_tensor(k)
    return state
