# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import os
import shutil
from pathlib import Path

from sparkstreamer.errors import DataContractError


def resolve_ffmpeg_executable() -> str:
    override = os.environ.get("SPARKSTREAMER_FFMPEG")
    if override:
        candidate = Path(override).expanduser()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
        raise DataContractError(f"SPARKSTREAMER_FFMPEG is not an executable file: {candidate}")
    executable = shutil.which("ffmpeg")
    if executable is not None:
        return executable
    try:
        import imageio_ffmpeg

        candidate = Path(imageio_ffmpeg.get_ffmpeg_exe())
    except (ImportError, OSError, RuntimeError) as exc:
        raise DataContractError(
            "Media processing requires ffmpeg; install ffmpeg or imageio-ffmpeg, "
            "or set SPARKSTREAMER_FFMPEG to an executable"
        ) from exc
    if not candidate.is_file() or not os.access(candidate, os.X_OK):
        raise DataContractError(f"imageio-ffmpeg returned a non-executable file: {candidate}")
    return str(candidate)
