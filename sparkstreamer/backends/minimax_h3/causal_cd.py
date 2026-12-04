# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from sparkstreamer.errors import BackendContractError

CD_TEACHER_PROFILE_KEYS = (
    ("audio_layout", "prefix"),
    ("audio_lag_latents", None),
    ("audio_window_rule", "time_trim"),
    ("video_timestep_shift", None),
    ("audio_timestep_shift", None),
    ("keyframe_noise_augmentation", None),
)


def assert_teacher_profile_matches(path: str, train: Mapping[str, Any]) -> None:

    root = Path(str(path)).expanduser().resolve()
    if root.is_file():
        root = root.parent
    manifest_path = root / "checkpoint-manifest.json"
    if not manifest_path.is_file():
        raise BackendContractError(f"H3 CD teacher has no checkpoint-manifest.json to compare: {root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    profile = manifest.get("contract", {}).get("extras", {}).get("training_profile", {})
    for key, default in CD_TEACHER_PROFILE_KEYS:
        theirs, ours = profile.get(key, default), train.get(key, default)
        if theirs != ours:
            raise BackendContractError(
                f"H3 CD teacher was trained with {key}={theirs!r}, this run uses {ours!r}"
            )


def assert_ema_source_departed(path: str, *, max_residual: float) -> float:

    import torch

    root = Path(str(path)).expanduser().resolve()
    if root.is_file():
        root = root.parent
    payload = torch.load(root / "ema.pt", map_location="cpu", mmap=True, weights_only=True)
    if "decay" not in payload or "num_updates" not in payload:
        raise BackendContractError("H3 CD teacher EMA does not record decay and num_updates")
    residual = float(payload["decay"]) ** int(payload["num_updates"])
    if residual > max_residual:
        raise BackendContractError(
            f"H3 CD teacher EMA still holds {residual:.3f} of its starting point "
            f"(decay={payload['decay']}, updates={payload['num_updates']}); use weight_source: live or a later checkpoint"
        )
    return residual
