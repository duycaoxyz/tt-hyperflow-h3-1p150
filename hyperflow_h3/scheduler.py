"""MiniMax-H3 rectified-flow Euler scheduler and HyperFlow H3 Flash sigma grids."""

from __future__ import annotations

import torch

VIDEO_SHIFT = 12.0
AUDIO_SHIFT = 3.0

# Official distilled HyperFlow H3 Flash raw sigma grids (from Video-Rebirth/hyperflow-h3-flash schedule.py).
# 4 favours speed, 6 balances speed and quality, 8 favours maximum quality.
FLASH_SIGMA_GRIDS: dict[int, tuple[float, ...]] = {
    4: (1.0, 0.681872, 0.205019, 0.036496, 0.0),
    6: (1.0, 0.825217, 0.471725, 0.147401, 0.049626, 0.015517, 0.0),
    8: (1.0, 0.931506, 0.839236, 0.703462, 0.5, 0.296538, 0.160764, 0.068494, 0.0),
}


def shift_sigmas(sigmas: torch.Tensor, shift: float) -> torch.Tensor:
    """Exponential shift ``s * sigma / (1 + (s - 1) * sigma)``, mapping 0->0 and 1->1."""
    if shift <= 0:
        raise ValueError(f"shift must be positive, got {shift}")
    return shift * sigmas / (1.0 + (shift - 1.0) * sigmas)


class MiniMaxH3Scheduler:
    """Rectified-flow Euler scheduler (eta = 0, no CFG) for HyperFlow H3 Flash."""

    def __init__(self, shift: float = VIDEO_SHIFT) -> None:
        if shift <= 0:
            raise ValueError(f"shift must be positive, got {shift}")
        self.shift = float(shift)
        self.sigmas: torch.Tensor | None = None
        self.timesteps: torch.Tensor | None = None
        self.endpoints: torch.Tensor | None = None

    def set_flash_steps(self, num_steps: int = 6) -> None:
        if num_steps not in FLASH_SIGMA_GRIDS:
            raise ValueError(f"num_steps must be one of {sorted(FLASH_SIGMA_GRIDS)}, got {num_steps}")
        raw = torch.tensor(FLASH_SIGMA_GRIDS[num_steps], dtype=torch.float32)
        shifted = shift_sigmas(raw, self.shift)
        self.sigmas = shifted
        self.timesteps = 1.0 - shifted[:-1]
        self.endpoints = 1.0 - shifted[1:]

    def step(self, model_output: torch.Tensor, step_idx: int, sample: torch.Tensor) -> torch.Tensor:
        assert self.sigmas is not None and self.timesteps is not None
        sigma = self.sigmas[step_idx].to(device=sample.device, dtype=torch.float32)
        sigma_next = self.sigmas[step_idx + 1].to(device=sample.device, dtype=torch.float32)
        # Data-ward velocity: x_next = x + (sigma - sigma_next) * v
        out = sample.float() + (sigma - sigma_next) * model_output.float()
        return out.to(dtype=sample.dtype)
