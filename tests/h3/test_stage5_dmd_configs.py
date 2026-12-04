# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")

from sparkstreamer.backends.minimax_h3.config import validate_h3_config
from sparkstreamer.errors import ConfigurationError

from .test_stage1_av import _example

SCORER = "/shared/run/stage0p5-av/checkpoint_model_<STAGE1_HANDOFF_STEP>"
CONFIGS = {
    "causal-few-rola-d2-dmd-cd.yaml": dict(
        world=32, ga=6, gb=48, samples=48, steps=1036, every=259, saves=[20, 259, 518, 777, 1036], scorer=SCORER
    ),
}


@pytest.mark.parametrize("name", CONFIGS)
def test_stage5_examples_validate(name, monkeypatch) -> None:
    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", "/shared/run")
    monkeypatch.setenv("SPARKSTREAMER_VALIDATION_ROOT", "/local/validation")
    spec = CONFIGS[name]
    config = _example(name)
    assert validate_h3_config(config).stage == "stage2"
    train, validation, ckpt = config["train"], config["validation"], config["checkpoint"]
    assert config["model"]["rola"]["dense_chunks"] == 2
    assert config["distributed"]["world_size"] == spec["world"]
    assert config["distributed"]["sequence_parallel_size"] == 4
    assert train["gradient_accumulation_steps"] == spec["ga"] and train["global_batch_size"] == spec["gb"]
    assert train["max_steps"] == spec["steps"] and train["fsdp"]["frozen_base_shard_size"] == 8
    assert ckpt["save_steps"] == spec["saves"] and ckpt["save_every_steps"] == spec["every"]
    assert validation["validate_every_steps"] == spec["every"] and spec["steps"] % spec["every"] == 0
    assert validation["sample_count"] == spec["samples"]
    assert validation["sample_count"] % (spec["world"] // 4) == 0
    init = ckpt["initialization"]
    assert init["student"]["weight_source"] == "live" and init["student"]["stage"] == "stage1"
    assert init["student"]["stage1_attention"] == "segmented"
    assert init["student"]["path"].endswith("/causal-few-rola-d2-cd/checkpoint_model_<STAGE4_HANDOFF_STEP>")
    for role in ("teacher", "critic"):
        assert init[role] == {"path": spec["scorer"], "weight_source": "ema", "stage": "stage0p5"}
    assert config["runtime"]["output_dir"] == "/shared/run/causal-few-rola-d2-dmd-cd"
    assert config["runtime"]["validation_output_dir"] == "/local/validation/causal-few-rola-d2-dmd-cd"
    assert config["name"] == "minimax-h3-causal-few-rola-d2-dmd-cd"


def test_stage5_inference_example_validates() -> None:
    config = _example("infer-causal-few-rola-d2-dmd-cd-158f-sp4.yaml")
    contract = validate_h3_config(config)
    assert contract.action == "infer" and contract.stage == "stage2"
    assert config["model"]["rola"]["dense_chunks"] == 2
    assert config["checkpoint"]["resume_from"].endswith("/causal-few-rola-d2-dmd-cd/checkpoint_model_001036")


@pytest.mark.parametrize("name", ["causal-few-rola-d2-dmd-cd.yaml", "causal-few-rola-d2-dmd-cd-sgfplus.yaml"])
@pytest.mark.parametrize("device", ["cpu", "cuda", "meta"])
def test_released_ema_device_is_cpu_or_cuda(name, device, monkeypatch) -> None:
    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", "/shared/run")
    monkeypatch.setenv("SPARKSTREAMER_VALIDATION_ROOT", "/local/validation")
    config = _example(name)
    config["checkpoint"]["ema"]["device"] = device
    if device == "meta":
        with pytest.raises(ConfigurationError, match="cpu or cuda"):
            validate_h3_config(config)
    else:
        validate_h3_config(config)
