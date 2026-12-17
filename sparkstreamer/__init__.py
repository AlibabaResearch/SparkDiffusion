# Copyright 2026 SolarWM Contributors.
# Copyright (c) 2026 Alibaba Group Holding Limited. (modifications)
# SPDX-License-Identifier: Apache-2.0
# Modified from SolarWM: https://github.com/Junchao-cs/SolarWM (ce1da4e7705391eda8eeda6016c0fd3f614b975e).


import os as _os
import sys as _sys

from .version import __version__


def _accept_pre_rename_environment() -> None:
    old, new = "SPARKSTREAM_", "SPARKSTREAMER_"
    moved = []
    for key in [k for k in _os.environ if k.startswith(old)]:
        target = new + key[len(old):]
        if target not in _os.environ:
            _os.environ[target] = _os.environ[key]
            moved.append(key)
    if moved:
        print(f"[sparkstreamer] read pre-rename variables {', '.join(sorted(moved))}; rename them to {new}*",
              file=_sys.stderr)


_accept_pre_rename_environment()

__all__ = ["__version__"]
