# Copyright 2026 SolarWM Contributors.
# Copyright (c) 2026 Alibaba Group Holding Limited. (modifications)
# SPDX-License-Identifier: Apache-2.0
# Modified from SolarWM: https://github.com/Junchao-cs/SolarWM (ce1da4e7705391eda8eeda6016c0fd3f614b975e).


from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from sparkstreamer.errors import BackendContractError

from .config import validate_h3_config


@dataclass(frozen=True)
class MiniMaxH3Backend:

    family: str = "minimax_h3"

    def validate_config(self, config: Mapping[str, Any]) -> None:
        validate_h3_config(config)

    def train(self, config: Mapping[str, Any]) -> int:
        self.validate_config(config)
        from .runtime import run_training

        return int(run_training(config))

    def infer(self, config: Mapping[str, Any]) -> int:
        self.validate_config(config)
        from .runtime import run_inference

        return int(run_inference(config))

    def preencode(self, config: Mapping[str, Any]) -> int:
        self.validate_config(config)
        from .preencode_runner import run_preencode

        return int(run_preencode(config))


def create_backend(*, family: str = "minimax_h3") -> MiniMaxH3Backend:

    if family != "minimax_h3":
        raise BackendContractError(f"MiniMax-H3 backend cannot serve family {family!r}")
    return MiniMaxH3Backend(family=family)


__all__ = ["MiniMaxH3Backend", "create_backend"]
