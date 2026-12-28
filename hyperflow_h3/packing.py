"""Exact MiniMax-H3 packed-sequence construction, 3D RoPE tables, and video/audio packing.

Matches tenstorrent/tt-metal models/tt_dit/pipelines/minimax_h3/packing.py op-for-op.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

VIDEO_TAG = 0
TEXT_TAG = 1
AUDIO_TAG = 2
MODALITY_NUM = 3

FPS = 24
FRAMES_PER_CHUNK = 17
LATENTS_PER_CHUNK = 5
AUDIO_LATENTS_PER_SECOND = 40
AUDIO_CHANNELS = 2
TILE_SIZE = 32

_ROPE_FRAME_RESCALE = 5.0 / 3.0
_ROPE_FRAMES_PER_LATENT = (1, 4, 4, 4, 4)
_ROPE_SPATIAL_SCALE = 32


@dataclass(frozen=True)
class PackedSequenceLayout:
    sequence_length: int
    padded_length: int
    position_ids: torch.Tensor     # [padded_length, 3] float64
    token_tags: torch.Tensor       # [padded_length] int64
    timestep_indices: torch.Tensor # [padded_length] int64 (0=video/text, 1=audio)
    adaln_indices: torch.Tensor    # [padded_length] int64 (= timestep_indices * 3 + token_tags)
    text_indices: torch.Tensor     # [L] int64
    audio_indices: torch.Tensor    # [2 * T_a] int64 (channel-major)
    video_indices: torch.Tensor    # [V] int64
    num_latent_frames: int
    latent_h: int
    latent_w: int
    num_audio_latents: int


def align_num_frames(num_frames: int) -> int:
    while num_frames % FRAMES_PER_CHUNK != LATENTS_PER_CHUNK:
        num_frames += 1
    return num_frames


def video_latent_num_frames(num_frames: int) -> int:
    aligned = align_num_frames(num_frames)
    chunks = (aligned - LATENTS_PER_CHUNK) // FRAMES_PER_CHUNK
    return chunks * LATENTS_PER_CHUNK + 2


def audio_latent_num_frames(num_frames: int) -> int:
    return int(round(num_frames / FPS * AUDIO_LATENTS_PER_SECOND))


def _spatial_position_grid(dim: int, patch: int, sqrt_area: float) -> torch.Tensor:
    ratio = dim / sqrt_area
    left = (1.0 - ratio) / 2.0
    grid = np.linspace(left, left + ratio, dim // patch, endpoint=False) * _ROPE_SPATIAL_SCALE
    return torch.from_numpy(grid).to(torch.float64)


def _temporal_position_grid(num_latent_frames: int, origin: float) -> torch.Tensor:
    spans = torch.tensor(
        [
            _ROPE_FRAME_RESCALE * _ROPE_FRAMES_PER_LATENT[i % len(_ROPE_FRAMES_PER_LATENT)]
            for i in range(num_latent_frames)
        ],
        dtype=torch.float64,
    )
    return origin + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])


def build_t2va_layout(
    num_text_tokens: int,
    height: int = 768,
    width: int = 1344,
    num_frames: int = 124,
    patch_size: tuple[int, int, int] = (1, 2, 2),
) -> PackedSequenceLayout:
    """Build exact MiniMax-H3 packed sequence layout for t2va: [text | audio | video]."""
    aligned_frames = align_num_frames(num_frames)
    lat_t = video_latent_num_frames(aligned_frames)
    lat_h = height // 16
    lat_w = width // 16
    pt, ph, pw = patch_size
    rows_per_frame = (lat_h // ph) * (lat_w // pw)
    num_video = (lat_t // pt) * rows_per_frame

    num_audio_lat = audio_latent_num_frames(aligned_frames)
    num_audio = num_audio_lat * AUDIO_CHANNELS

    seq_len = num_text_tokens + num_audio + num_video
    # Align to 512 so S is divisible by TILE_SIZE (32), q_chunk_size (256), and k_chunk_size (512)
    padded_len = ((seq_len + 511) // 512) * 512

    pos = torch.zeros((padded_len, 3), dtype=torch.float64)
    tags = torch.zeros((padded_len,), dtype=torch.int64)
    # Two slots for t2va: slot 0 = video (+ text), slot 1 = audio
    t_idx = torch.zeros((padded_len,), dtype=torch.int64)

    text_indices = torch.arange(0, num_text_tokens, dtype=torch.int64)
    audio_start = num_text_tokens
    video_start = audio_start + num_audio
    audio_indices = torch.arange(audio_start, video_start, dtype=torch.int64)
    video_indices = torch.arange(video_start, seq_len, dtype=torch.int64)

    # 1. Text tokens: time = 0..L-1, slot=0, tag=TEXT_TAG (1)
    pos[:num_text_tokens, 0] = torch.arange(num_text_tokens, dtype=torch.float64)
    tags[text_indices] = TEXT_TAG
    t_idx[text_indices] = 0

    # Spatial frame grid (aspect-normalized, scaled by 32)
    sqrt_area = float(np.sqrt(lat_h * lat_w))
    h_grid = _spatial_position_grid(lat_h, ph, sqrt_area)
    w_grid = _spatial_position_grid(lat_w, pw, sqrt_area)
    frame_grid = torch.stack([g.reshape(-1) for g in torch.meshgrid(h_grid, w_grid, indexing="ij")], dim=-1)

    # 2. Audio tokens (channel-major: [L_0..L_{T-1}, R_0..R_{T-1}]): slot=1, tag=AUDIO_TAG (2)
    audio_time = float(num_text_tokens) + torch.arange(num_audio_lat, dtype=torch.float64)
    pos[audio_start:video_start, 0] = audio_time.repeat(AUDIO_CHANNELS)
    pos[audio_start:video_start, 2] = torch.cat(
        [
            torch.full((num_audio_lat,), float(w_grid[0]), dtype=torch.float64),
            torch.full((num_audio - num_audio_lat,), float(w_grid[-1]), dtype=torch.float64),
        ]
    )
    tags[audio_indices] = AUDIO_TAG
    t_idx[audio_indices] = 1

    # 3. Video tokens: non-uniform temporal grid starting at num_text_tokens, slot=0, tag=VIDEO_TAG (0)
    vid_pos = torch.empty((lat_t, rows_per_frame, 3), dtype=torch.float64)
    vid_pos[:, :, 0] = _temporal_position_grid(lat_t, float(num_text_tokens))[:, None]
    vid_pos[:, :, 1:] = frame_grid[None]
    pos[video_start:seq_len] = vid_pos.reshape(-1, 3)
    tags[video_indices] = VIDEO_TAG
    t_idx[video_indices] = 0

    adaln_indices = t_idx * MODALITY_NUM + tags
    return PackedSequenceLayout(
        sequence_length=seq_len,
        padded_length=padded_len,
        position_ids=pos,
        token_tags=tags,
        timestep_indices=t_idx,
        adaln_indices=adaln_indices,
        text_indices=text_indices,
        audio_indices=audio_indices,
        video_indices=video_indices,
        num_latent_frames=lat_t,
        latent_h=lat_h,
        latent_w=lat_w,
        num_audio_latents=num_audio_lat,
    )


def compute_3d_rope(
    position_ids: torch.Tensor,
    rope_freq_dim: int = 16,
    rope_theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact MiniMax-H3 half-split 3D RoPE cos/sin tables of shape [seq, 96]."""
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, 2 * rope_freq_dim, 2, dtype=torch.float32) / (2 * rope_freq_dim)))
    pos_f32 = position_ids.to(torch.float32)
    freqs = pos_f32.unsqueeze(-1) * inv_freq.view(1, 1, -1)
    ft, fh, fw = freqs.unbind(dim=1)
    freqs = torch.cat((ft, fh, fw), dim=-1)
    freqs = torch.cat((freqs, freqs), dim=-1)
    return freqs.cos(), freqs.sin()


def rope_channel_permutation(head_dim: int = 128, rotary_dim: int = 96) -> torch.Tensor:
    """Permute half-split rotary channels to adjacent-pair interleaved layout (pass-through unchanged)."""
    half = rotary_dim // 2
    rotary = torch.stack([torch.arange(half), torch.arange(half) + half], dim=1).flatten()
    return torch.cat([rotary, torch.arange(rotary_dim, head_dim)])


def prepare_interleaved_rope_tables(
    cos: torch.Tensor,
    sin: torch.Tensor,
    head_dim: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert half-split [seq, 96] cos/sin into interleaved [seq, 128] (cos=1, sin=0 on pass-through)."""
    rotary_dim = cos.shape[-1]
    perm = rope_channel_permutation(rotary_dim, rotary_dim)
    cos_i = cos[..., perm]
    sin_i = sin[..., perm]
    pad = head_dim - rotary_dim
    if pad > 0:
        cos_i = torch.cat([cos_i, torch.ones(*cos_i.shape[:-1], pad, dtype=cos_i.dtype)], dim=-1)
        sin_i = torch.cat([sin_i, torch.zeros(*sin_i.shape[:-1], pad, dtype=sin_i.dtype)], dim=-1)
    return cos_i, sin_i


def patchify_video(latents: torch.Tensor, patch_size: tuple[int, int, int] = (1, 2, 2)) -> torch.Tensor:
    """Exact MiniMax-H3 patchify: (B, C, T, H, W) -> (B, V, C*pt*ph*pw)."""
    b, c, t, h, w = latents.shape
    pt, ph, pw = patch_size
    x = latents.reshape(b, c, t // pt, pt, h // ph, ph, w // pw, pw)
    x = x.permute(0, 2, 4, 6, 1, 3, 5, 7).contiguous()
    return x.reshape(b, (t // pt) * (h // ph) * (w // pw), c * pt * ph * pw)


def unpatchify_video(
    tokens: torch.Tensor,
    lat_t: int,
    lat_h: int,
    lat_w: int,
    channels: int = 24,
    patch_size: tuple[int, int, int] = (1, 2, 2),
) -> torch.Tensor:
    """Exact inverse of patchify_video: (B, V, C*pt*ph*pw) -> (B, C, T, H, W)."""
    b = tokens.shape[0]
    pt, ph, pw = patch_size
    gt, gh, gw = lat_t // pt, lat_h // ph, lat_w // pw
    x = tokens.reshape(b, gt, gh, gw, channels, pt, ph, pw)
    x = x.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
    return x.reshape(b, channels, lat_t, lat_h, lat_w)
