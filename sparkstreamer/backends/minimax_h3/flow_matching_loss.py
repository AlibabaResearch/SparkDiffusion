# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

FM_TIME_SAMPLINGS = ("uniform", "logit_normal")
FM_WEIGHTINGS = ("trigflow", "none")
FM_AUDIO_COUPLINGS = ("independent", "paired")
H3_VALIDATION_NOISE_LEVELS = (0.5, 0.8, 0.92, 0.97)


@dataclass(frozen=True)
class SparkARFlowMatchingConfig:
    time_sampling: str = "uniform"
    shift: float = 12.0
    logit_mean: float = -0.8
    logit_std: float = 1.6
    weighting: str = "trigflow"
    audio_coupling: str = "independent"

    def __post_init__(self) -> None:
        if self.time_sampling not in FM_TIME_SAMPLINGS:
            raise ValueError(f"flow_matching.time_sampling must be one of {FM_TIME_SAMPLINGS}")
        if self.weighting not in FM_WEIGHTINGS:
            raise ValueError(f"flow_matching.weighting must be one of {FM_WEIGHTINGS}")
        if self.audio_coupling not in FM_AUDIO_COUPLINGS:
            raise ValueError(f"flow_matching.audio_coupling must be one of {FM_AUDIO_COUPLINGS}")
        for name in ("shift", "logit_mean", "logit_std"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"flow_matching.{name} must be a finite number")
        if self.shift <= 0 or self.logit_std <= 0:
            raise ValueError("flow_matching.shift and logit_std must be positive")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None) -> SparkARFlowMatchingConfig:
        values = dict(values or {})
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown flow_matching keys {sorted(unknown)}")
        return cls(**values)


def sample_h3_noise_level(config: SparkARFlowMatchingConfig, *, generator: Any, device: Any) -> Any:
    import torch

    if config.time_sampling == "uniform":
        raw = torch.rand((), generator=generator, device=device, dtype=torch.float32)
    else:
        normal = torch.randn((), generator=generator, device=device, dtype=torch.float32)
        raw = torch.sigmoid(normal * float(config.logit_std) + float(config.logit_mean))
    shift = float(config.shift)
    return (shift * raw / (1.0 + (shift - 1.0) * raw)).reshape(1)


def h3_flow_matching_weight(noise_level: Any, weighting: str) -> Any:
    import torch

    if weighting == "none":
        return torch.ones_like(noise_level, dtype=torch.float32)
    if weighting == "trigflow":
        s = noise_level.float()
        return s.square() + (1.0 - s).square()
    raise ValueError(f"unknown flow-matching weighting {weighting!r}")


def h3_flow_matching_loss(
    prediction: Any,
    clean: Any,
    noise: Any,
    noise_level: Any,
    *,
    weighting: str,
) -> Any:
    if prediction.shape != clean.shape or clean.shape != noise.shape:
        raise ValueError("H3 flow matching prediction/clean/noise shapes disagree")
    if noise_level.numel() != clean.shape[0]:
        raise ValueError("H3 flow matching needs one noise level per sample")
    residual = prediction.float() - (clean.float() - noise.float())
    per_sample = residual.square().flatten(1).mean(1)
    return (per_sample * h3_flow_matching_weight(noise_level.reshape(-1), weighting)).mean()


__all__ = [
    "FM_TIME_SAMPLINGS",
    "FM_WEIGHTINGS",
    "FM_AUDIO_COUPLINGS",
    "H3_VALIDATION_NOISE_LEVELS",
    "SparkARFlowMatchingConfig",
    "h3_flow_matching_loss",
    "h3_flow_matching_weight",
    "sample_h3_noise_level",
]
