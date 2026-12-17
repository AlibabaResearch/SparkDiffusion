# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

H3_ANYFLOW_AV_VERSION = "h3-anyflow-av.v1"
H3_ANYFLOW_AV_COUPLINGS = ("joint", "frozen")
H3_VIDEO_SHIFT = 12.0
H3_AUDIO_SHIFT = 3.0
H3_FLOWMAP_GRIDS = ("video_uniform", "progress_uniform")


def shift_sigma(progress: float, shift: float) -> float:
    return shift * progress / (1.0 + (shift - 1.0) * progress)


def unshift_sigma(sigma: float, shift: float) -> float:
    return sigma / (shift - (shift - 1.0) * sigma)


def paired_audio_sigma(video_sigma: float) -> float:
    return shift_sigma(unshift_sigma(video_sigma, H3_VIDEO_SHIFT), H3_AUDIO_SHIFT)


def flowmap_progress_grid(grid: str, num_steps: int) -> list[float]:
    if grid not in H3_FLOWMAP_GRIDS:
        raise ValueError(f"flow-map grid must be one of {H3_FLOWMAP_GRIDS}")
    if num_steps < 1:
        raise ValueError("flow-map sampling needs at least one step")
    uniform = [1.0 - k / num_steps for k in range(num_steps + 1)]
    if grid == "progress_uniform":
        return uniform
    return [unshift_sigma(sigma, H3_VIDEO_SHIFT) for sigma in uniform]


@dataclass(frozen=True)
class SparkARAnyFlowAVConfig:
    coupling: str = "joint"
    frozen_warmup_steps: int = 0

    def __post_init__(self) -> None:
        if self.coupling not in H3_ANYFLOW_AV_COUPLINGS:
            raise ValueError(f"train.anyflow_av.coupling must be one of {list(H3_ANYFLOW_AV_COUPLINGS)}")
        steps = self.frozen_warmup_steps
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise ValueError("train.anyflow_av.frozen_warmup_steps must be a non-negative integer")
        if self.coupling == "frozen" and steps:
            raise ValueError("train.anyflow_av.frozen_warmup_steps applies to coupling: joint")

    @classmethod
    def from_mapping(cls, values: Any) -> SparkARAnyFlowAVConfig:
        values = dict(values or {})
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown train.anyflow_av keys {sorted(unknown)}")
        return cls(**values)

    def mode(self, step: int) -> str:
        if self.coupling == "frozen" or int(step) < self.frozen_warmup_steps:
            return "frozen"
        return "joint"


def check_progress_grid(grid: list[float]) -> None:
    if not all(math.isfinite(value) for value in grid) or grid[0] != 1.0 or grid[-1] != 0.0:
        raise ValueError("flow-map progress grid must run from 1 to 0")
    if any(later >= earlier for earlier, later in zip(grid, grid[1:])):
        raise ValueError("flow-map progress grid must decrease strictly")


__all__ = [
    "H3_ANYFLOW_AV_COUPLINGS",
    "H3_ANYFLOW_AV_VERSION",
    "H3_AUDIO_SHIFT",
    "H3_FLOWMAP_GRIDS",
    "H3_VIDEO_SHIFT",
    "SparkARAnyFlowAVConfig",
    "check_progress_grid",
    "flowmap_progress_grid",
    "paired_audio_sigma",
    "shift_sigma",
    "unshift_sigma",
]
