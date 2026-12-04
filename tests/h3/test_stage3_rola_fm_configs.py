# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")

from sparkstreamer.backends.minimax_h3.config import validate_h3_config

from .test_stage1_av import _example

CONFIGS = {
    "causal-multi-rola-d2-fm.yaml": dict(
        world=32, ga=6, gb=96, steps=412, warmup=21, every=103, saves=[20, 103, 206, 309, 412], samples=48
    ),
}


@pytest.mark.parametrize("name", CONFIGS)
def test_stage3_examples_validate(name, monkeypatch) -> None:
    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", "/shared/run")
    monkeypatch.setenv("SPARKSTREAMER_VALIDATION_ROOT", "/local/validation")
    spec = CONFIGS[name]
    config = _example(name)
    assert validate_h3_config(config).stage == "stage1"
    train, validation, ckpt = config["train"], config["validation"], config["checkpoint"]
    assert config["model"]["rola"]["dense_chunks"] == 2
    assert train["flow_matching"]["audio_coupling"] == "paired"
    assert train["objective"] == "flow_matching"
    assert config["distributed"]["world_size"] == spec["world"]
    assert train["gradient_accumulation_steps"] == spec["ga"] and train["global_batch_size"] == spec["gb"]
    assert train["max_steps"] == spec["steps"] and train["optimizer"]["warmup_steps"] == spec["warmup"]
    assert train["optimizer"]["learning_rate"] == 3.0e-05 and ckpt["ema"]["decay"] == 0.98
    assert ckpt["save_every_steps"] == validation["validate_every_steps"] == spec["every"]
    assert ckpt["save_steps"] == spec["saves"] and validation["sample_count"] == spec["samples"]
    assert validation["eval_sampler"] == {"name": "chunk_euler", "num_steps": 29}
    assert validation["history"] == "gt" and validation["num_inference_steps"] == 29
    assert validation["loss_noise_levels"] == [0.2, 0.5, 0.8, 0.92, 0.97, 0.99, 0.995]
    student = ckpt["initialization"]["student"]
    assert student["weight_source"] == "live" and "<HANDOFF_STEP>" in student["path"]
    assert config["runtime"]["output_dir"].endswith("/causal-multi-rola-d2-fm")
