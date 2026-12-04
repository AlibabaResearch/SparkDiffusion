# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import ast
import copy
import hashlib
import inspect
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from sparkstreamer.backends.minimax_h3 import runtime
from sparkstreamer.backends.minimax_h3.config import validate_h3_config
from sparkstreamer.backends.minimax_h3.eval_sampler import (
    SparkARChunkEuler,
    h3_generation_settings,
    parse_eval_sampler,
)
from sparkstreamer.backends.minimax_h3.runtime import _checkpoint_contract, _inference_contract_view
from sparkstreamer.backends.minimax_h3.sgf import h3_sgf_schedule
from sparkstreamer.config.loader import load_config
from sparkstreamer.errors import BackendContractError, ConfigurationError
from sparkstreamer.inference.validation_plan import validation_plan_key
from sparkstreamer.runtime.serialization import canonical_json_bytes

EXAMPLES = Path(__file__).resolve().parents[2] / "sparkstreamer" / "configs"
ACCEPTED: set[str] = set()


@pytest.fixture(autouse=True)
def _run_roots(monkeypatch):
    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", "/shared/run")
    monkeypatch.setenv("SPARKSTREAMER_VALIDATION_ROOT", "/local/validation")


def _example(name: str) -> dict:
    return load_config(EXAMPLES / name).mutable_copy()


def _infer_stage1_av(rola: bool = False) -> dict:
    name = (
        "causal-multi-rola-d2-fm.yaml"
        if rola
        else "causal-multi-dense-fm.yaml"
    )
    config = _example(name)
    config["action"] = "infer"
    config["distributed"]["world_size"] = 4
    config["distributed"]["sequence_parallel_size"] = 2
    config["checkpoint"] = {"resume_from": "/path/to/stage1-ckpt", "weight_source": "ema"}
    config["runtime"].pop("validation_output_dir", None)
    for key in ("eval_sampler", "history", "loss_camera_conditions", "loss_camera_chunks"):
        config["validation"].pop(key, None)
    config["validation"]["num_inference_steps"] = 4
    config["validation"]["passes"] = ["live", "ema"]
    return config


def _with_block(config: dict, block) -> dict:
    config = copy.deepcopy(config)
    config.setdefault("inference", {})["eval_sampler"] = block
    return config


@pytest.mark.parametrize(
    ("block", "steps"),
    [({"name": "chunk_euler"}, 29), ({"name": "chunk_euler", "num_steps": 2}, 2), ({"name": "chunk_euler", "num_steps": 64}, 64)],
)
def test_parse_accepts_chunk_euler(block, steps) -> None:
    assert parse_eval_sampler({"inference": {"eval_sampler": block}}) == SparkARChunkEuler(steps)


def test_parse_absent_block_is_the_default() -> None:
    assert parse_eval_sampler({}) is None
    assert parse_eval_sampler({"inference": {}}) is None
    assert parse_eval_sampler({"inference": {"length_policy": "fixed"}}) is None


@pytest.mark.parametrize(
    "block",
    [
        None,
        "chunk_euler",
        {},
        {"num_steps": 29},
        {"name": "sgf4"},
        {"name": "euler"},
        {"name": "chunk_euler", "num_steps": 1},
        {"name": "chunk_euler", "num_steps": 65},
        {"name": "chunk_euler", "num_steps": True},
        {"name": "chunk_euler", "num_steps": 29.0},
        {"name": "chunk_euler", "num_steps": "29"},
        {"name": "chunk_euler", "num_steps": 29, "shift": 12},
    ],
)
def test_parse_rejects(block) -> None:
    with pytest.raises(ValueError):
        parse_eval_sampler({"inference": {"eval_sampler": block}})


def test_grids_are_h3_native_and_four_steps_are_the_sgf_grids() -> None:
    video, audio = SparkARChunkEuler(4).schedules()
    sgf_video, sgf_audio = h3_sgf_schedule()
    for ours, theirs in ((video, sgf_video), (audio, sgf_audio)):
        assert torch.equal(ours.sigmas, theirs.sigmas) and torch.equal(ours.timesteps, theirs.timesteps)
    for steps in range(2, 65):
        video, audio = SparkARChunkEuler(steps).schedules()
        assert video.timesteps.numel() == audio.timesteps.numel() == steps
    details = SparkARChunkEuler(29).details()
    assert len(details["video_sigmas"]) == len(details["audio_sigmas"]) == 30 == details["sigma_points"]
    assert details["video_sigmas"][0] == details["audio_sigmas"][0] == 1.0
    assert details["video_sigmas"][-1] == details["audio_sigmas"][-1] == 0.0
    assert details["video_last_eval_sigma"] == pytest.approx(0.3000, abs=1e-4)
    assert details["audio_last_eval_sigma"] == pytest.approx(0.0968, abs=1e-4)
    assert SparkARChunkEuler(16).details()["video_last_eval_sigma"] == pytest.approx(0.4444, abs=1e-4)
    canonical_json_bytes(details)


def test_generation_settings_default_and_chunk_euler() -> None:
    config = _infer_stage1_av(rola=False)
    default = h3_generation_settings(config)
    assert default.num_inference_steps == 4 and dict(default.case_metadata) == {} and default.sampler is None

    class Core:
        def generate(self, *args, **kwargs):
            return args, kwargs

    core = Core()
    assert default.bind(core, core.generate) == core.generate

    euler = h3_generation_settings(_with_block(config, {"name": "chunk_euler", "num_steps": 29}))
    assert euler.num_inference_steps == 29
    assert euler.case_metadata["sample_solver"] == "chunk_euler"
    assert euler.case_metadata["num_inference_steps"] == 29
    assert euler.case_metadata["eval_sampler"]["sigma_points"] == 30
    with pytest.raises(BackendContractError, match=r"cannot sample with inference\.eval_sampler"):
        euler.bind(core, core.generate)
    core.supports_eval_sampler = True
    _, kwargs = euler.bind(core, core.generate)(None, noise_seed=1, num_inference_steps=29)
    assert kwargs["sampler"] == SparkARChunkEuler(29)


def test_only_the_stage1_av_core_accepts_a_sampler() -> None:
    from sparkstreamer.backends.minimax_h3.stage0p5 import SparkARStage0p5Core
    from sparkstreamer.backends.minimax_h3.stage1 import SparkARStage1Core
    from sparkstreamer.backends.minimax_h3.stage1_av import SparkARStage1SegmentedAVCore
    from sparkstreamer.backends.minimax_h3.stage1_segmented import SparkARStage1SegmentedCore
    from sparkstreamer.backends.minimax_h3.stage2 import SparkARSGFCore
    from sparkstreamer.backends.minimax_h3.stage2_av import SparkARSGFAVCore

    assert SparkARStage1SegmentedAVCore.supports_eval_sampler is True
    for core in (SparkARStage0p5Core, SparkARStage1Core, SparkARStage1SegmentedCore, SparkARSGFCore, SparkARSGFAVCore):
        assert not getattr(core, "supports_eval_sampler", False), core


@pytest.mark.parametrize("name", sorted(path.name for path in EXAMPLES.glob("*.yaml")))
def test_config_gate(name) -> None:
    config = _with_block(_example(name), {"name": "chunk_euler", "num_steps": 29})
    if name in ACCEPTED:
        assert validate_h3_config(config).stage == "stage1"
    else:
        with pytest.raises(ConfigurationError, match="applies only to `sparkstreamer infer`"):
            validate_h3_config(config)


def test_config_gate_needs_generated_audio_and_a_valid_block() -> None:
    for rola in (False, True):
        assert validate_h3_config(_with_block(_infer_stage1_av(rola=rola), {"name": "chunk_euler", "num_steps": 29})).stage == "stage1"
    config = _with_block(_infer_stage1_av(rola=True), {"name": "chunk_euler"})
    config["validation"]["generate_audio"] = False
    with pytest.raises(ConfigurationError, match="generate_audio"):
        validate_h3_config(config)
    for block in ({"name": "sgf4"}, {"name": "chunk_euler", "num_steps": 65}, None):
        with pytest.raises(ConfigurationError, match=r"inference\.eval_sampler"):
            validate_h3_config(_with_block(_infer_stage1_av(rola=True), block))


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def _contract(config):
    profile = {"format_version": config["data"].get("preencode_version", "h3.158f.v1")}
    return _checkpoint_contract(encoder_profile=profile, silence_profile={"s": 1}, base_model={"a": 1}, config=config)


@pytest.mark.parametrize(
    "name", sorted(path.name for path in EXAMPLES.glob("*.yaml") if path.name != "preencode-158f.yaml")
)
def test_block_changes_no_contract_and_no_plan_key(name) -> None:
    def identity(config):
        contract = _contract(config)
        return (
            _digest(contract.as_dict()),
            _digest(_inference_contract_view(contract).as_dict()),
            validation_plan_key("minimax_h3", config),
        )

    plain = _example(name)
    assert identity(plain) == identity(_with_block(plain, {"name": "chunk_euler", "num_steps": 29}))


def _function(tree, name):
    return next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name)


def test_run_inference_takes_steps_solver_and_sampler_from_the_settings() -> None:
    tree = ast.parse(inspect.getsource(runtime))
    run_inference = _function(tree, "run_inference")
    source = ast.unparse(run_inference)
    assert source.count("h3_generation_settings(config)") == 1
    assert "config['validation']['num_inference_steps']" not in source
    assert "generation_settings.bind(core, " in source
    case_metadata = [
        node for node in ast.walk(run_inference)
        if isinstance(node, ast.Dict) and any(
            key is None and ast.unparse(value) == "generation_settings.case_metadata"
            for key, value in zip(node.keys, node.values, strict=True)
        )
    ]
    assert len(case_metadata) == 1
    package = [
        node for node in ast.walk(run_inference)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "package_generated"
    ]
    assert len(package) == 1
    steps = {keyword.arg: ast.unparse(keyword.value) for keyword in package[0].keywords}["num_inference_steps"]
    assert steps == "generation_settings.num_inference_steps"
    validation = ast.unparse(_function(tree, "_validation_generation"))
    assert "h3_generation_settings" not in validation and "'inference'" not in validation
    assert validation.count("validation_generation_settings(self.config, history=mode)") == 1
    assert "parse_histories(self.config)" in validation
    assert "config['validation']['num_inference_steps']" not in validation
