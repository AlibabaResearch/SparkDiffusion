# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

H3_AUDIO_DMD_VERSION = "h3-audio-dmd.v1"
H3_SILENCE_SCORE_POLICY = "fixed_noised_silence_per_rollout"
H3_STUDENT_AUDIO_SCORE_POLICY = "student_audio_per_rollout"
H3_SCORE_AUDIO_LATENTS = 263


@dataclass(frozen=True)
class SparkARAudioDMDConfig:

    weight: float
    critic_weight: float = 1.0
    independent_score_fraction: float = 0.0
    require_audio_teacher: bool = True

    def __post_init__(self) -> None:
        for name in ("weight", "critic_weight", "independent_score_fraction"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"train.audio_dmd.{name} must be a finite number")
            if value < 0:
                raise ValueError(f"train.audio_dmd.{name} must be >= 0")
        if self.independent_score_fraction > 1:
            raise ValueError("train.audio_dmd.independent_score_fraction must be in [0, 1]")
        if not isinstance(self.require_audio_teacher, bool):
            raise ValueError("train.audio_dmd.require_audio_teacher must be a boolean")

    @classmethod
    def from_mapping(cls, values: Any) -> SparkARAudioDMDConfig:
        if not isinstance(values, Mapping):
            raise ValueError("train.audio_dmd must be a mapping")
        values = dict(values)
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown train.audio_dmd keys {sorted(unknown)}")
        if "weight" not in values:
            raise ValueError("train.audio_dmd.weight is required (no default: measure it)")
        return cls(**values)

    def as_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


def audio_dmd_config(train: Any) -> SparkARAudioDMDConfig | None:
    values = train.get("audio_dmd") if hasattr(train, "get") else None
    return None if values is None else SparkARAudioDMDConfig.from_mapping(values)


def pack_score_audio(audio: Any) -> Any:

    if audio.ndim != 4 or audio.shape[1] != 2 or audio.shape[2] != 32:
        raise ValueError(f"H3 audio must be [B,2,32,A], got {tuple(audio.shape)}")
    if audio.shape[3] < H3_SCORE_AUDIO_LATENTS:
        raise ValueError(f"H3 scoring needs {H3_SCORE_AUDIO_LATENTS} audio latents, got {audio.shape[3]}")
    clipped = audio[..., :H3_SCORE_AUDIO_LATENTS]
    return clipped.permute(0, 1, 3, 2).reshape(audio.shape[0], -1, 32)


def checkpoint_hears_audio(path: str) -> bool:

    root = Path(str(path)).expanduser()
    if root.is_file():
        root = root.parent
    manifest = root / "checkpoint-manifest.json"
    if not manifest.is_file():
        return False
    extras = json.loads(manifest.read_text(encoding="utf-8")).get("contract", {}).get("extras", {})
    profile = extras.get("audio_profile") or {}
    return float(profile.get("audio_loss_weight", 0.0)) > 0 and profile.get("audio_condition") == "data"


__all__ = [
    "H3_AUDIO_DMD_VERSION",
    "H3_SCORE_AUDIO_LATENTS",
    "H3_SILENCE_SCORE_POLICY",
    "H3_STUDENT_AUDIO_SCORE_POLICY",
    "SparkARAudioDMDConfig",
    "audio_dmd_config",
    "checkpoint_hears_audio",
    "pack_score_audio",
]
