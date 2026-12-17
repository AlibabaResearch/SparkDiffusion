# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")

from sparkstreamer.backends.minimax_h3.config import validate_h3_config
from sparkstreamer.backends.minimax_h3.length_extrapolation import length_extrapolation_config
from sparkstreamer.backends.minimax_h3.sgf_plus import sgf_plus_config

from .test_stage1_av import _example


def test_stage7_example_validates(monkeypatch) -> None:
    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", "/shared/run")
    monkeypatch.setenv("SPARKSTREAMER_VALIDATION_ROOT", "/local/validation")
    config = _example("causal-few-rola-d2-dmd-cd-sgfplus-extrap.yaml")
    student = config["checkpoint"]["initialization"]["student"]
    student["path"] = student["path"].replace("<STAGE6_HANDOFF_STEP>", "000400")
    assert validate_h3_config(config).stage == "stage2"
    assert sgf_plus_config(config["model"]) is not None
    assert length_extrapolation_config(config["train"]).lengths == (50, 75, 100, 145)
    assert config["train"]["qat"] == {"weight_format": "mxfp8", "activation_format": "mxfp8"}
