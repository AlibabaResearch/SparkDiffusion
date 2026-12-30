# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from sparkstreamer.data.camera import absolute_c2w, load_camera_npz
from sparkstreamer.errors import DataContractError

_POSE_KEYS = ("vipe_c2w", "c2w", "vipe_w2c", "w2c")
_INTRINSIC_KEYS = ("camera_K", "K", "intrinsics")


def _deterministic_npy(value: np.ndarray) -> bytes:
    payload = io.BytesIO()
    np.lib.format.write_array(payload, np.ascontiguousarray(value), allow_pickle=False)
    return payload.getvalue()


def write_deterministic_npy(path: Path, value: np.ndarray) -> None:

    path.write_bytes(_deterministic_npy(value))


def write_deterministic_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        for name in sorted(arrays):
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.create_system = 3
            info.external_attr = 0o644 << 16
            archive.writestr(info, _deterministic_npy(arrays[name]))
    path.write_bytes(buffer.getvalue())


def default_static_c2w(num_frames: int) -> np.ndarray:

    poses = np.zeros((num_frames, 4, 4), dtype=np.float32)
    poses[:, 0, 0] = poses[:, 1, 1] = poses[:, 2, 2] = poses[:, 3, 3] = 1
    return poses


def _intrinsics_from_vectors(archive: Any, files: set[str]) -> np.ndarray | None:
    if {"fx", "fy"} <= files:
        fx = np.asarray(archive["fx"])
        fy = np.asarray(archive["fy"])
        cx = np.asarray(archive["cx"]) if "cx" in files else 0.5
        cy = np.asarray(archive["cy"]) if "cy" in files else 0.5
        return np.stack(np.broadcast_arrays(fx, fy, cx, cy), axis=-1)
    return None


def load_camera_track(path: Path, *, num_frames: int, sample_id: str) -> np.ndarray:

    try:
        payload = path.read_bytes()
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            files = set(archive.files)
            key = next((name for name in _POSE_KEYS if name in files), None)
            if key is None:
                raise DataContractError(
                    f"camera member {path} declares no pose array; provide one of "
                    f"{', '.join(_POSE_KEYS)}"
                )
            matrices, storage = load_camera_npz(payload, key)
    except (OSError, ValueError) as exc:
        raise DataContractError(f"camera member {path} is not a valid non-pickled NPZ") from exc
    try:
        c2w = absolute_c2w(matrices, storage)
    except DataContractError as exc:
        raise DataContractError(f"camera member {path}: {exc}") from exc
    if c2w.shape[0] < num_frames:
        raise DataContractError(
            f"camera member for {sample_id!r} covers {c2w.shape[0]} frames but the video "
            f"has {num_frames}; per-frame tracks must cover the full clip"
        )
    return np.ascontiguousarray(c2w, dtype=np.float32)


def read_intrinsics_candidate(path: Path) -> tuple[np.ndarray | None, str | None]:

    try:
        value: Any = np.load(path, allow_pickle=False)
        try:
            if not isinstance(value, np.lib.npyio.NpzFile):
                return np.asarray(value), str(path.name)
            files = set(value.files)
            key = next((name for name in _INTRINSIC_KEYS if name in files), None)
            if key is not None:
                return np.asarray(value[key]), f"{path.name}:{key}"
            candidate = _intrinsics_from_vectors(value, files)
            if candidate is not None:
                return candidate, f"{path.name}:fx,fy"
            return None, None
        finally:
            if isinstance(value, np.lib.npyio.NpzFile):
                value.close()
    except (OSError, ValueError) as exc:
        raise DataContractError(f"cannot read camera member {path}: {exc}") from exc


def canonical_intrinsics(
    candidate: np.ndarray | None,
    *,
    num_frames: int,
    sample_id: str,
) -> np.ndarray | None:

    if candidate is None:
        return None
    value = np.asarray(candidate, dtype=np.float64)
    if value.shape == (3, 3):
        matrices = np.broadcast_to(value, (num_frames, 3, 3)).copy()
    elif value.ndim == 3 and value.shape[1:] == (3, 3):
        if value.shape[0] < num_frames:
            raise DataContractError(
                f"intrinsics member for {sample_id!r} covers {value.shape[0]} frames but "
                f"the video has {num_frames}"
            )
        matrices = value[:num_frames].copy()
    elif value.shape == (4,) or (value.ndim == 2 and value.shape[1] == 4):
        vectors = np.broadcast_to(value, (num_frames, 4)) if value.shape == (4,) else value
        if vectors.shape[0] < num_frames:
            raise DataContractError(
                f"intrinsics vectors for {sample_id!r} cover {vectors.shape[0]} frames but "
                f"the video has {num_frames}"
            )
        matrices = np.zeros((num_frames, 3, 3), dtype=np.float64)
        matrices[:, 0, 0] = vectors[:num_frames, 0]
        matrices[:, 1, 1] = vectors[:num_frames, 1]
        matrices[:, 0, 2] = vectors[:num_frames, 2]
        matrices[:, 1, 2] = vectors[:num_frames, 3]
        matrices[:, 2, 2] = 1
    else:
        raise DataContractError(
            f"intrinsics member for {sample_id!r} has unsupported shape {value.shape}"
        )
    if not np.isfinite(matrices).all():
        raise DataContractError(f"intrinsics member for {sample_id!r} contains non-finite values")
    return np.ascontiguousarray(matrices, dtype=np.float32)