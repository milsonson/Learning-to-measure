"""Task-agnostic differentiable audio frontend: learnable analysis windows."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
from torch import nn


WINDOW_DURATION_MIN_SECONDS = 0.1
WINDOW_DURATION_MAX_SECONDS = 8.0
WINDOW_DURATION_INITIAL_SECONDS = 4.0
WINDOW_HOP_FRACTION = 0.5
WINDOW_TAPER = 0.05
WINDOW_TAPER_STE = 0.25
MAX_ANALYSIS_FRAMES = 128


def _inverse_sigmoid(value: float) -> float:
    value = min(max(float(value), 1e-6), 1.0 - 1e-6)
    return float(math.log(value / (1.0 - value)))


def analysis_frame_count(
    duration_seconds: float,
    window_seconds: float,
    max_frames: Optional[int] = None,
) -> int:
    """Number of half-overlapped windows covering a clip of the given length."""

    if window_seconds <= 0.0:
        raise ValueError("window_seconds must be positive")
    if duration_seconds <= window_seconds:
        count = 1
    else:
        hop = float(window_seconds) * WINDOW_HOP_FRACTION
        count = (
            int(
                math.floor(
                    (float(duration_seconds) - float(window_seconds)) / hop + 1e-9
                )
            )
            + 1
        )
    if max_frames is not None:
        if int(max_frames) < 1:
            raise ValueError("max_frames must be positive")
        count = min(count, int(max_frames))
    return count


class SoftAnalysisWindows(nn.Module):
    """Learnable analysis duration with hop = d/2; frame count is computed."""

    def __init__(
        self,
        sample_rate_hz: float,
        min_seconds: float = WINDOW_DURATION_MIN_SECONDS,
        max_seconds: float = WINDOW_DURATION_MAX_SECONDS,
        initial_seconds: float = WINDOW_DURATION_INITIAL_SECONDS,
        max_frames: int = MAX_ANALYSIS_FRAMES,
    ) -> None:
        super().__init__()
        if sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be positive")
        if not 0.0 < min_seconds < max_seconds:
            raise ValueError("window duration bounds must satisfy 0 < min < max")
        self.sample_rate_hz = float(sample_rate_hz)
        self.min_seconds = float(min_seconds)
        self.max_seconds = float(max_seconds)
        self.max_frames = int(max_frames)
        if self.max_frames < 1:
            raise ValueError("max_frames must be positive")
        initial = min(max(float(initial_seconds), self.min_seconds), self.max_seconds)
        fraction = (initial - self.min_seconds) / (self.max_seconds - self.min_seconds)
        self.duration_raw = nn.Parameter(torch.tensor(_inverse_sigmoid(fraction)))

    def duration_seconds(self) -> torch.Tensor:
        return self.min_seconds + (self.max_seconds - self.min_seconds) * torch.sigmoid(
            self.duration_raw
        )

    def set_duration_seconds(self, seconds: float) -> None:
        clipped = min(max(float(seconds), self.min_seconds), self.max_seconds)
        fraction = (clipped - self.min_seconds) / (self.max_seconds - self.min_seconds)
        with torch.no_grad():
            self.duration_raw.copy_(
                torch.tensor(_inverse_sigmoid(fraction), dtype=self.duration_raw.dtype)
            )

    def forward(
        self, x: torch.Tensor, lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError(f"Expected [batch, channels, time], received {tuple(x.shape)}")
        if lengths.ndim != 1 or int(lengths.shape[0]) != int(x.shape[0]):
            raise ValueError("lengths must provide one sample count per batch item")
        duration = self.duration_seconds()
        window_seconds = float(duration.detach())
        sample_rate = self.sample_rate_hz
        frame_samples = max(8, int(round(window_seconds * sample_rate)))
        batch, channels, max_time = x.shape
        frame_counts = [
            analysis_frame_count(
                float(lengths[index].item()) / sample_rate,
                window_seconds,
                max_frames=self.max_frames,
            )
            for index in range(batch)
        ]
        max_frames = max(frame_counts)
        frames = x.new_zeros(batch, max_frames, channels, frame_samples)
        mask = torch.zeros(batch, max_frames, dtype=torch.bool, device=x.device)
        taper = _ste_tukey(
            frame_samples,
            sample_rate,
            duration,
            WINDOW_TAPER,
            WINDOW_TAPER_STE,
            x.device,
            x.dtype,
        )
        for index in range(batch):
            available = int(lengths[index].item())
            available = max(1, min(available, max_time))
            count = frame_counts[index]
            starts = _frame_starts(available, frame_samples, count)
            for frame_index, start in enumerate(starts):
                crop = _extract_padded(x[index], start, frame_samples, available)
                frames[index, frame_index] = crop * taper
                mask[index, frame_index] = True
        return frames, mask


def _extract_padded(
    wave: torch.Tensor, start: int, length: int, available: int
) -> torch.Tensor:
    cropped = wave.new_zeros(wave.shape[0], length)
    source_start = max(0, start)
    dest_start = max(0, -start)
    copied = min(length - dest_start, available - source_start)
    if copied > 0:
        cropped[:, dest_start : dest_start + copied] = wave[
            :, source_start : source_start + copied
        ]
    return cropped


def _frame_starts(available: int, window_samples: int, count: int) -> List[int]:
    if count <= 1 or available <= window_samples:
        return [0]
    natural_hop = max(1, window_samples // 2)
    natural_count = 1 + (available - window_samples) // natural_hop
    if count >= natural_count:
        return [
            min(index * natural_hop, available - window_samples)
            for index in range(count)
        ]
    span = available - window_samples
    return [int(round(index * span / float(count - 1))) for index in range(count)]


def _ste_tukey(
    length: int,
    sample_rate_hz: float,
    duration: torch.Tensor,
    forward_alpha: float,
    backward_alpha: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Narrow Tukey in the forward pass; wider taper supplies the d gradient."""

    narrow = _differentiable_tukey(
        length, sample_rate_hz, duration, forward_alpha, device, dtype
    )
    if float(forward_alpha) == float(backward_alpha):
        return narrow
    wide = _differentiable_tukey(
        length, sample_rate_hz, duration, backward_alpha, device, dtype
    )
    return narrow.detach() + wide - wide.detach()


def _differentiable_tukey(
    length: int,
    sample_rate_hz: float,
    duration: torch.Tensor,
    alpha: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if length <= 1:
        return duration.new_ones(length)
    positions = torch.arange(length, device=device, dtype=dtype) / sample_rate_hz
    center = duration.new_tensor((length - 1) / (2.0 * sample_rate_hz))
    half = duration * 0.5
    inner = half * (1.0 - min(max(float(alpha), 0.0), 1.0))
    distance = (positions - center).abs()
    width = (half - inner).clamp_min(duration.new_tensor(1.0 / sample_rate_hz))
    tapered = 0.5 * (1.0 + torch.cos(math.pi * (distance - inner) / width))
    return torch.where(
        distance <= inner,
        torch.ones_like(distance),
        torch.where(distance >= half, torch.zeros_like(distance), tapered),
    )


__all__ = [
    "MAX_ANALYSIS_FRAMES",
    "WINDOW_DURATION_INITIAL_SECONDS",
    "WINDOW_DURATION_MAX_SECONDS",
    "WINDOW_DURATION_MIN_SECONDS",
    "WINDOW_TAPER",
    "WINDOW_TAPER_STE",
    "SoftAnalysisWindows",
    "analysis_frame_count",
]
