# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sparkstreamer.backends.minimax_h3.raw_data import (
    h3_audio_window_plan,
    parse_wav_header,
)
from sparkstreamer.errors import DataContractError
from sparkstreamer.runtime.media import resolve_ffmpeg_executable

FFMPEG_TIMEOUT_SECONDS = 1800


@dataclass(frozen=True)
class VideoProbe:
    container: str
    width: int
    height: int
    num_frames: int
    fps: float


def probe_video(path: Path) -> VideoProbe:

    try:
        import decord
    except ImportError as exc:
        raise DataContractError(
            "video probing requires decord; install requirements-sparkstreamer.txt"
        ) from exc
    decord.bridge.set_bridge("native")
    try:
        reader = decord.VideoReader(str(path), num_threads=1)
        num_frames = len(reader)
        fps = float(reader.get_avg_fps())
        first = reader[0].asnumpy()
    except Exception as exc:
        raise DataContractError(f"cannot probe video {path}: {exc}") from exc
    if num_frames < 1:
        raise DataContractError(f"video {path} contains no frames")
    if not np.isfinite(fps) or fps <= 0:
        raise DataContractError(f"video {path} has an invalid frame rate {fps}")
    height, width = int(first.shape[0]), int(first.shape[1])
    return VideoProbe(
        container=path.suffix.lower(),
        width=width,
        height=height,
        num_frames=int(num_frames),
        fps=float(fps),
    )


def _run_ffmpeg(arguments: list[str], *, label: str) -> None:
    executable = resolve_ffmpeg_executable()
    command = [executable, "-v", "error", "-nostdin", "-y", *arguments]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=FFMPEG_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise DataContractError(f"ffmpeg failed to {label}: {exc}") from exc
    if completed.returncode != 0:
        detail = (completed.stderr or "").strip().splitlines()
        raise DataContractError(
            f"ffmpeg failed to {label}: {'; '.join(detail[-3:]) or 'unknown error'}"
        )


def video_has_audio(path: Path) -> bool:

    executable = resolve_ffmpeg_executable()
    command = [
        executable,
        "-v",
        "error",
        "-nostdin",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-c",
        "copy",
        "-f",
        "null",
        "-",
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=FFMPEG_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise DataContractError(f"ffmpeg failed to probe audio streams of {path}: {exc}") from exc
    if completed.returncode == 0:
        return True
    stderr = completed.stderr or ""
    if "matches no streams" in stderr or "does not contain any stream" in stderr:
        return False
    raise DataContractError(
        f"ffmpeg failed to probe audio streams of {path}: "
        + (stderr.strip().splitlines()[-1:] or ["unknown error"])[0]
    )


def _convert_wav(source: Path, target: Path) -> None:
    _run_ffmpeg(
        [
            "-i",
            str(source),
            "-map",
            "0:a:0?",
            "-vn",
            "-map_metadata",
            "-1",
            "-ar",
            "32000",
            "-c:a",
            "pcm_s16le",
            str(target),
        ],
        label=f"convert audio of {source}",
    )


def _wav_record(path: Path, *, label: str) -> dict[str, Any]:
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise DataContractError(f"cannot read {label} {path}: {exc}") from exc
    header = parse_wav_header(payload)
    if header.num_samples == 0:
        raise DataContractError(f"{label} {path} contains no audio samples")
    if header.channels > 2:
        raise DataContractError(
            f"{label} {path} has {header.channels} channels; mono or stereo is required"
        )
    h3_audio_window_plan(
        sample_rate=header.sample_rate,
        channels=header.channels,
        num_samples=header.num_samples,
        start_frame=0,
    )
    return {
        "sample_rate": int(header.sample_rate),
        "channels": int(header.channels),
        "num_samples": int(header.num_samples),
    }


def prepare_audio_member(
    *,
    video_path: Path,
    requested_audio: Path | None,
    target: Path,
) -> dict[str, Any] | None:

    if requested_audio is not None:
        targeted = "user audio"
        _convert_wav(requested_audio, target)
        return {**_wav_record(target, label=targeted), "source": "user_file"}
    if not video_has_audio(video_path):
        return None
    targeted = "extracted audio"
    _convert_wav(video_path, target)
    try:
        return {**_wav_record(target, label=targeted), "source": "video_container"}
    except DataContractError:
        target.unlink(missing_ok=True)
        raise