# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

H3_CROSSDISTILL_VERSION = "h3-crossdistill.v1"
H3_SGF_NUM_STEPS = 4


@dataclass(frozen=True)
class SparkARCrossDistillConfig:

    crossing_step: int = 1
    pcm_weight: float = 10.0
    dmd_weight: float = 1.0
    pcm_start: str = "fixed"
    pcm_teacher_steps: int = 1
    pcm_total_steps: int = 48
    relay: str = "deterministic"

    def __post_init__(self) -> None:
        for name in ("crossing_step", "pcm_teacher_steps", "pcm_total_steps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"train.crossdistill.{name} must be an integer")
        if not 1 <= self.crossing_step < H3_SGF_NUM_STEPS:
            raise ValueError(f"train.crossdistill.crossing_step must be in [1, {H3_SGF_NUM_STEPS - 1}]")
        for name in ("pcm_weight", "dmd_weight"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"train.crossdistill.{name} must be a finite number")
        if self.pcm_weight < 0 or self.dmd_weight <= 0:
            raise ValueError("train.crossdistill.pcm_weight must be >= 0 and dmd_weight > 0")
        if self.pcm_start != "fixed":
            raise ValueError("train.crossdistill.pcm_start must be 'fixed'")
        if self.relay != "deterministic":
            raise ValueError("train.crossdistill.relay must be 'deterministic'")
        if self.pcm_teacher_steps < 1 or self.pcm_total_steps < 1:
            raise ValueError("train.crossdistill.pcm_teacher_steps and pcm_total_steps must be positive")
        if self.pcm_teacher_steps * H3_SGF_NUM_STEPS >= self.crossing_step * self.pcm_total_steps:
            raise ValueError("train.crossdistill teacher steps must end before the crossing node")

    @classmethod
    def from_mapping(cls, values: Any) -> SparkARCrossDistillConfig:
        values = dict(values or {})
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown train.crossdistill keys {sorted(unknown)}")
        return cls(**values)

    def as_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    def sampler(self) -> dict[str, Any]:
        return {"version": H3_CROSSDISTILL_VERSION, "relay": self.relay, "relay_steps": self.crossing_step}

    def teacher_raw_sigmas(self) -> list[float]:
        return [1.0 - k / self.pcm_total_steps for k in range(self.pcm_teacher_steps + 1)]


def crossdistill_config(train: Any) -> SparkARCrossDistillConfig | None:
    values = train.get("crossdistill") if hasattr(train, "get") else None
    return None if values is None else SparkARCrossDistillConfig.from_mapping(values)


def checkpoint_stage2_sampler(path: str) -> dict[str, Any] | None:
    import json
    from pathlib import Path

    root = Path(str(path))
    if root.is_file():
        root = root.parent
    manifest = root / "checkpoint-manifest.json"
    if not manifest.is_file():
        return None
    extras = json.loads(manifest.read_text(encoding="utf-8")).get("contract", {}).get("extras", {})
    return extras.get("stage2_sampler")


__all__ = [
    "checkpoint_stage2_sampler",
    "H3_CROSSDISTILL_VERSION",
    "H3_SGF_NUM_STEPS",
    "SparkARCrossDistillConfig",
    "crossdistill_config",
]
