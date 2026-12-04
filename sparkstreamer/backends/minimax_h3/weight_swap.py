# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

from contextlib import contextmanager

_depth = 0


def weight_swap_active() -> bool:
    return _depth > 0


@contextmanager
def weight_swap_scope():
    global _depth
    _depth += 1
    try:
        yield
    finally:
        _depth -= 1


def assert_no_weight_swap_active(where: str) -> None:
    if _depth > 0:
        raise RuntimeError(f"H3 weights are swapped (teacher/EMA) at {where}; the live adapter must be in place")
