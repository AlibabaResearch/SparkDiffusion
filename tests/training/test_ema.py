# Copyright 2026 SolarWM Contributors.
# Copyright (c) 2026 Alibaba Group Holding Limited. (modifications)
# SPDX-License-Identifier: Apache-2.0
# Modified from SolarWM: https://github.com/Junchao-cs/SolarWM (ce1da4e7705391eda8eeda6016c0fd3f614b975e).

from __future__ import annotations

import pytest

from sparkstreamer.errors import BackendContractError
from sparkstreamer.training.ema import ema_decay_for_step


def test_ema_warmup_is_copy_then_target_decay() -> None:
    assert ema_decay_for_step(target_decay=0.9999, global_step=9, warmup_steps=10) == 0
    assert ema_decay_for_step(target_decay=0.9999, global_step=10, warmup_steps=10) == 0.9999


def test_ema_decay_validation() -> None:
    with pytest.raises(BackendContractError):
        ema_decay_for_step(target_decay=1.1, global_step=0)
