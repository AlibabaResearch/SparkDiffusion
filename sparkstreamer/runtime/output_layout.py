# Copyright 2026 SolarWM Contributors.
# Copyright (c) 2026 Alibaba Group Holding Limited. (modifications)
# SPDX-License-Identifier: Apache-2.0
# Modified from SolarWM: https://github.com/Junchao-cs/SolarWM (ce1da4e7705391eda8eeda6016c0fd3f614b975e).


from __future__ import annotations

import os
import re
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from sparkstreamer.errors import BackendContractError
from sparkstreamer.runtime.create_only import publish_directory_no_replace, write_file_create_only

CAMERA_DATASET_TRIPLET_LAYOUT = "dataset_triplet_v1"
CAMERA_TRANSACTION_LAYOUT = "transaction_v1"
_PORTABLE_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


@dataclass(frozen=True)
class CameraInferenceOutputLayout:

    publish_root: Path
    run_root: Path
    run_id: str
    layout: str


def portable_output_component(value: object, *, field: str) -> str:

    component = str(value or "")
    if not _PORTABLE_COMPONENT.fullmatch(component) or component in {".", ".."}:
        raise BackendContractError(
            f"{field} must be a portable ASCII path component, got {component!r}"
        )
    return component


def camera_inference_output_layout(
    config: Mapping[str, Any],
) -> CameraInferenceOutputLayout | None:

    inference = config.get("inference", {})
    runtime = config.get("runtime", {})
    if not isinstance(inference, Mapping) or not isinstance(runtime, Mapping):
        raise BackendContractError("inference and runtime must be mappings")
    camera_length = (
        str(config.get("action", "")).strip().lower() == "infer"
        and str(inference.get("length", "fixed")).strip().lower() == "camera"
    )
    if not camera_length:
        return None
    layout = str(inference.get("output_layout", CAMERA_DATASET_TRIPLET_LAYOUT)).strip().lower()
    if layout not in {CAMERA_DATASET_TRIPLET_LAYOUT, CAMERA_TRANSACTION_LAYOUT}:
        raise BackendContractError(
            "camera-length inference.output_layout must be "
            f"{CAMERA_DATASET_TRIPLET_LAYOUT} or {CAMERA_TRANSACTION_LAYOUT}"
        )
    if layout == CAMERA_TRANSACTION_LAYOUT:
        return None
    raw_root = str(runtime.get("output_dir", "")).strip()
    publish_root = Path(raw_root).expanduser()
    if not raw_root or not publish_root.is_absolute():
        raise BackendContractError(
            "camera-length dataset publication requires an absolute runtime.output_dir"
        )
    run_id = portable_output_component(
        inference.get("run_id", config.get("name")),
        field="inference.run_id",
    )
    publish_root = publish_root.resolve()
    return CameraInferenceOutputLayout(
        publish_root=publish_root,
        run_root=publish_root / "runs" / run_id,
        run_id=run_id,
        layout=layout,
    )


def invocation_output_dir(config: Mapping[str, Any]) -> Path:

    layout = camera_inference_output_layout(config)
    if layout is not None:
        return layout.run_root
    runtime = config.get("runtime", {})
    if not isinstance(runtime, Mapping):
        raise BackendContractError("runtime must be a mapping")
    raw_root = str(runtime.get("output_dir", "")).strip()
    if not raw_root:
        raise BackendContractError("runtime.output_dir is required")
    return Path(raw_root).expanduser()


def _run_root(output_dir: str | Path) -> Path:
    root = Path(output_dir).expanduser()
    if not root.is_absolute():
        raise BackendContractError("training output directory must be absolute")
    return root.resolve()


def checkpoint_model_dir(
    output_dir: str | Path,
    *,
    step: int,
    width: int,
) -> Path:

    if isinstance(step, bool) or not isinstance(step, int) or step < 1:
        raise BackendContractError("checkpoint step must be a positive integer")
    if width not in {6, 8}:
        raise BackendContractError("checkpoint step width must be 6 or 8")
    return _run_root(output_dir) / f"checkpoint_model_{step:0{width}d}"


def probe_training_output_dir(
    output_dir: str | Path, *, require_create_only: bool = False
) -> None:
    root = _run_root(output_dir)
    parent = root
    while not parent.exists():
        parent = parent.parent
    if not parent.is_dir():
        raise BackendContractError(f"training output ancestor is not a directory: {parent}")
    try:
        with tempfile.TemporaryDirectory(prefix=".sparkstreamer-output-probe-", dir=parent) as folder:
            staging = Path(folder) / "staging"
            staging.mkdir()
            temporary = staging / "probe.tmp"
            with temporary.open("wb") as handle:
                handle.write(b"sparkstreamer\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, staging / "probe")
            if require_create_only:
                write_file_create_only(
                    staging / "manifest.json",
                    b"{}\n",
                    error_type=BackendContractError,
                    label="validation output probe file",
                )
                publish_directory_no_replace(
                    staging,
                    Path(folder) / "committed",
                    error_type=BackendContractError,
                    label="validation output probe",
                )
            else:
                os.replace(staging, Path(folder) / "committed")
            descriptor = os.open(folder, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    except (OSError, BackendContractError) as exc:
        if require_create_only:
            raise BackendContractError(
                f"validation output publication probe failed at {root}: {exc}; "
                "set runtime.validation_output_dir to a node-local directory supporting "
                "hard links and renameat2(RENAME_NOREPLACE)"
            ) from exc
        raise BackendContractError(
            f"training output write/rename/fsync probe failed at {root}: {exc}"
        ) from exc


def validation_pass_component(value: object) -> str:

    pass_name = str(value or "").strip()
    path = PurePosixPath(pass_name)
    if (
        not pass_name
        or pass_name in {".", ".."}
        or "/" in pass_name
        or "\\" in pass_name
        or path.parts != (pass_name,)
    ):
        raise BackendContractError("validation pass names must be portable path components")
    return pass_name


def public_validation_dir(
    output_dir: str | Path,
    *,
    step: int,
    pass_name: str,
) -> Path:

    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise BackendContractError("validation step must be a non-negative integer")
    pass_name = validation_pass_component(pass_name)
    return _run_root(output_dir) / "validation" / f"step_{step:06d}_{pass_name}"


def validation_staging_root(output_dir: str | Path) -> Path:

    return _run_root(output_dir) / "validation" / ".staging"


def cleanup_validation_staging(path: str | Path, *, output_dir: str | Path) -> None:

    staging_root = validation_staging_root(output_dir)
    target = Path(os.path.abspath(Path(path).expanduser()))
    if target == staging_root or staging_root not in target.parents:
        raise BackendContractError(
            f"refusing to clean validation path outside private staging: {target}"
        )

    current = target
    while current != staging_root:
        if current.is_symlink():
            raise BackendContractError(
                f"refusing to clean validation path containing a symlink: {target}"
            )
        current = current.parent
    if not target.exists():
        raise BackendContractError(f"validation staging path is missing: {target}")
    if not target.is_dir():
        raise BackendContractError(f"validation staging path is not a directory: {target}")
    shutil.rmtree(target)

    parent = target.parent
    while parent == staging_root or staging_root in parent.parents:
        try:
            parent.rmdir()
        except OSError:
            break
        if parent == staging_root:
            break
        parent = parent.parent


__all__ = [
    "CAMERA_DATASET_TRIPLET_LAYOUT",
    "CAMERA_TRANSACTION_LAYOUT",
    "CameraInferenceOutputLayout",
    "camera_inference_output_layout",
    "checkpoint_model_dir",
    "cleanup_validation_staging",
    "invocation_output_dir",
    "portable_output_component",
    "probe_training_output_dir",
    "public_validation_dir",
    "validation_pass_component",
    "validation_staging_root",
]
