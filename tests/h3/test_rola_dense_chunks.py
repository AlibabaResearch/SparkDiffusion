# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import json
from collections import OrderedDict
from types import SimpleNamespace
from typing import Any

import pytest

from sparkstreamer.backends.minimax_h3.artifacts import h3_encoder_contract, h3_silence_profile
from sparkstreamer.backends.minimax_h3.codec import H3_PREENCODE_VERSION
from sparkstreamer.backends.minimax_h3.config import _validate_stage1_attention
from sparkstreamer.backends.minimax_h3.rola_config import H3_ROLA_VERSION, SparkARRoLaConfig
from sparkstreamer.backends.minimax_h3.runtime import _checkpoint_contract
from sparkstreamer.checkpoint import CheckpointContract, assert_resume_compatible
from sparkstreamer.errors import BackendContractError, CheckpointError, ConfigurationError


def _profile(version: str) -> dict[str, Any]:
    contract = h3_encoder_contract(
        encoder_identity="official-minimax-h3-codec",
        silence_artifact_profile=h3_silence_profile(),
        format_version=version,
        silence_latents_digest=None,
    )
    return json.loads(json.dumps(contract.as_dict(), sort_keys=True))


def _contract(rola: dict[str, Any] | None) -> CheckpointContract:
    model: dict[str, Any] = {} if rola is None else {"rola": rola}
    config = {"model": model, "train": {"stage": "stage2"}}
    return _checkpoint_contract(
        encoder_profile=_profile(H3_PREENCODE_VERSION),
        silence_profile=h3_silence_profile(),
        base_model={"x": 1},
        config=config,
    )


def _legacy(contract: CheckpointContract) -> CheckpointContract:
    data = json.loads(json.dumps(contract.as_dict()))
    data["extras"]["rola"]["config"].pop("dense_chunks", None)
    return CheckpointContract.from_dict(data)


def test_default_contract_has_no_dense_chunks_and_the_same_version() -> None:
    contract = _contract({})
    assert contract.extras["rola"]["version"] == H3_ROLA_VERSION == "h3-rola.v2-rank128-full-rope"
    assert "dense_chunks" not in contract.extras["rola"]["config"]
    assert _contract({"dense_chunks": 1}).as_dict() == contract.as_dict()
    assert_resume_compatible(contract, _legacy(contract))


def test_resume_rejects_a_dense_chunks_mismatch_in_both_directions() -> None:
    old, new = _contract({}), _contract({"dense_chunks": 2})
    assert new.extras["rola"]["config"]["dense_chunks"] == 2
    assert_resume_compatible(new, _contract({"dense_chunks": 2}))
    for expected, actual in ((new, old), (old, new), (new, _legacy(old)), (_contract({"dense_chunks": 3}), new)):
        with pytest.raises(CheckpointError, match="dense_chunks"):
            assert_resume_compatible(expected, actual)


@pytest.mark.parametrize("value", [0, -1, 1.5, "2", True])
def test_config_validation_rejects_bad_dense_chunks(value) -> None:
    config = {
        "train": {"stage": "stage2", "stage1_attention": "mask"},
        "model": {"rola": {"dense_chunks": value}},
    }
    with pytest.raises(ConfigurationError, match="dense_chunks"):
        _validate_stage1_attention(config, stage="stage2", action="train")
    config["model"]["rola"]["dense_chunks"] = 2
    _validate_stage1_attention(config, stage="stage2", action="train")


def _write_source(root, *, rola: dict[str, Any] | None):
    import torch

    extras: dict[str, Any] = {
        "encoder_profile": {"pixel_frames": 158, "height": 768, "width": 1344},
        "chunk_latents": 5,
        "window_chunks": 6,
        "target_latents": 47,
        "rollout_latents": 50,
        "student_rope_mode": "sliding_local",
    }
    if rola is not None:
        extras["rola"] = rola
    (root / "COMPLETE.json").write_text("{}")
    (root / "checkpoint-manifest.json").write_text(
        json.dumps(
            {
                "step": 7,
                "contract": {
                    "family": "minimax_h3",
                    "stage": "stage2",
                    "camera_translation_transform": "logd4",
                    "parameterization": "peft-lora-r384-alpha384",
                    "extras": extras,
                },
            }
        )
    )
    torch.save({"schema": "sparkstreamer.minimax-h3-ema.v1", "shadow": {"weight": torch.ones(2, 2)}}, root / "ema.pt")


def _rola_lora(dense_chunks: int):
    import torch

    from sparkstreamer.backends.minimax_h3.lora import SparkARLoRARuntime

    model = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
    lora = SparkARLoRARuntime(
        model=model,
        targets=("weight",),
        parameter_by_key=OrderedDict(weight=model.weight),
        peft_config=None,
        peft_module=SimpleNamespace(__version__="0.20.0"),
        base_identity={"architecture": "unit-test"},
        rank=384,
        alpha=384,
    )
    lora.rola_keys = ("rola.unit",)
    lora.rola = {
        "version": H3_ROLA_VERSION,
        "config": SparkARRoLaConfig(dense_chunks=dense_chunks).as_dict(),
    }
    return lora


@pytest.mark.parametrize(
    ("source_config", "target", "ok"),
    [
        ({"rank": 128}, 1, True),
        ({"rank": 128}, 2, False),
        ({"dense_chunks": 2}, 2, True),
        ({"dense_chunks": 2}, 1, False),
    ],
)
def test_initialization_compares_dense_chunks_with_legacy_default(tmp_path, source_config, target, ok) -> None:
    pytest.importorskip("torch")
    from sparkstreamer.backends.minimax_h3.weights import load_initial_weights

    _write_source(tmp_path, rola={"version": H3_ROLA_VERSION, "config": source_config})
    spec = {"path": str(tmp_path), "stage": "stage2", "weight_source": "ema"}
    lora = _rola_lora(target)
    if ok:
        load_initial_weights(spec, lora)
    else:
        with pytest.raises(BackendContractError, match="dense_chunks"):
            load_initial_weights(spec, lora)


def test_initialization_from_a_source_without_rola_ignores_dense_chunks(tmp_path) -> None:
    pytest.importorskip("torch")
    from sparkstreamer.backends.minimax_h3.weights import load_initial_weights

    _write_source(tmp_path, rola=None)
    load_initial_weights({"path": str(tmp_path), "stage": "stage2", "weight_source": "ema"}, _rola_lora(2))
