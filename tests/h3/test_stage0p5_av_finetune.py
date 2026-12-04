# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import json
import os
import re
import sys
from pathlib import Path

import pytest

from sparkstreamer.backends.minimax_h3.config import validate_h3_config
from sparkstreamer.backends.minimax_h3.runtime import _checkpoint_contract, _inference_contract_view
from sparkstreamer.checkpoint import assert_resume_compatible
from sparkstreamer.config import load_config
from sparkstreamer.errors import BackendContractError, CheckpointError, ConfigurationError

from .test_causal_contracts import _lora

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "sparkstreamer" / "configs"
STAGE1 = EXAMPLES / "stage0p5-av.yaml"
A100 = [
    "distributed.world_size=4",
    "train.gradient_accumulation_steps=1",
    "train.global_batch_size=2",
    "train.stage0p5_av_scratch=false",
    "train.fsdp.execution_profile=training_cpu_state_v1",
    "train.fsdp.prefetch=false",
    "train.optimizer.state_device=cpu",
    "checkpoint.ema.device=cpu",
    "checkpoint.initialization.student.path=/models/stage0p5",
    "checkpoint.initialization.student.weight_source=ema",
    "checkpoint.initialization.student.stage=stage0p5",
    "train.stage0p5_av_finetune=true",
    "train.optimizer.learning_rate=1.0e-4",
    "train.optimizer.warmup_steps=2",
    "train.optimizer.min_lr_ratio=0.1",
    "train.max_steps=6",
    "checkpoint.ema.decay=0.6",
]


@pytest.fixture
def run_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", "/run-root")
    monkeypatch.setenv("SPARKSTREAMER_VALIDATION_ROOT", "/validation-root")


def _config(path: Path, overrides: list[str]) -> dict:
    return load_config(path, overrides).mutable_copy()


@pytest.mark.parametrize(
    "name",
    (
        "causal-multi-dense-fm.yaml",
        "causal-few-rola-d2-dmd-cd.yaml",
        "infer-causal-few-rola-d2-dmd-cd-158f-sp4.yaml",
    ),
)
@pytest.mark.parametrize("value", ("false", "true"))
@pytest.mark.parametrize("key", ("stage0p5_av_finetune", "stage0p5_av_scratch"))
def test_key_outside_stage0p5_training_is_rejected(run_env, name: str, value: str, key: str) -> None:
    config = load_config(EXAMPLES / name, [f"train.{key}={value}"]).mutable_copy()
    with pytest.raises(ConfigurationError, match="Stage0.5 training key"):
        validate_h3_config(config)


def test_explicit_false_keeps_released_stage0p5(run_env) -> None:
    released = _config(STAGE1, [])
    released["train"].pop("stage0p5_av_scratch", None)
    released["train"]["gradient_accumulation_steps"] = 1
    released["train"]["global_batch_size"] = 12
    released["train"]["optimizer"]["warmup_steps"] = 500
    released["checkpoint"]["ema"]["decay"] = 0.9999
    kwargs = dict(encoder_profile={}, silence_profile={}, base_model={})
    for key in ("stage0p5_av_finetune", "stage0p5_av_scratch"):
        explicit = copy.deepcopy(released)
        explicit["train"][key] = False
        assert validate_h3_config(copy.deepcopy(explicit)) == validate_h3_config(copy.deepcopy(released))
        assert _checkpoint_contract(config=explicit, **kwargs) == _checkpoint_contract(config=released, **kwargs)


def _checkpoint(root: Path, *, marker: str | None, decay: float | None, updates: int | None) -> dict[str, str]:
    (root / "COMPLETE.json").write_text("{}")
    extras = {"encoder_profile": {"pixel_frames": 158, "height": 768, "width": 1344}}
    if marker:
        extras["resume_semantics"] = {marker: {"version": f"h3-{marker.replace('_', '-')}.v1"}}
    contract = {
        "family": "minimax_h3",
        "stage": "stage0p5",
        "camera_translation_transform": "logd4",
        "parameterization": "peft-lora-r384-alpha384",
        "extras": extras,
    }
    (root / "checkpoint-manifest.json").write_text(json.dumps({"step": 400, "contract": contract}))
    payload = {"schema": "sparkstreamer.minimax-h3-ema.v1", "shadow": {"weight": torch.full((2, 2), 0.5)}}
    if decay is not None:
        payload.update(decay=decay, num_updates=updates)
    torch.save(payload, root / "ema.pt")
    return {"path": str(root), "stage": "stage0p5", "weight_source": "ema"}


@pytest.mark.parametrize(
    ("marker", "decay", "updates", "error"),
    (
        ("stage0p5_av_finetune", 0.985, 400, None),
        ("stage0p5_av_finetune", 0.985, 100, "warm start"),
        ("stage0p5_av_finetune", 0.9999, 400, "warm start"),
        ("stage0p5_av_finetune", None, None, "does not record decay"),
        ("stage0p5_av_scratch", 0.99, 400, None),
        ("stage0p5_av_scratch", 0.99, 100, "warm start"),
        ("stage0p5_av_scratch", None, None, "does not record decay"),
        (None, 0.9999, 400, None),
        (None, None, None, None),
    ),
)
def test_downstream_reads_only_a_settled_finetune_ema(tmp_path, marker, decay, updates, error) -> None:
    from sparkstreamer.backends.minimax_h3.weights import load_initial_weights

    _model, lora = _lora()
    spec = _checkpoint(tmp_path, marker=marker, decay=decay, updates=updates)
    if error is None:
        assert load_initial_weights(spec, lora)
    else:
        with pytest.raises(BackendContractError, match=error):
            load_initial_weights(spec, lora)


def test_scratch_and_a100_fine_tune_validate(run_env) -> None:
    config = _config(STAGE1, [])
    assert config["train"]["stage0p5_av_scratch"] is True and "initialization" not in config["checkpoint"]
    assert validate_h3_config(config).stage == "stage0p5"
    assert validate_h3_config(_config(STAGE1, A100)).stage == "stage0p5"


@pytest.mark.parametrize(
    ("overrides", "message"),
    (
        (["train.stage0p5_av_finetune=1"], "stage0p5_av_finetune must be a boolean"),
        (["train.audio_condition=silence", "train.audio_loss_weight=0.0"], "requires train.audio_condition=data"),
        (["train.audio_loss_weight=0.0"], "requires a positive train.audio_loss_weight"),
        (["train.optimizer.learning_rate=2.0e-4"], "learning_rate must be in (0, 1e-4]"),
        (["train.optimizer.learning_rate=5e-5"], "learning_rate must be numeric"),
        (["train.optimizer.warmup_steps=400"], "warmup_steps must be an integer in [0, max_steps)"),
        (["train.gradient_accumulation_steps=65", "train.global_batch_size=780"], "must be at most 64"),
        (["train.global_batch_size=96"], "global batch mismatch"),
        (["checkpoint.ema.decay=0.4"], "decay must be in [0.5, 0.9999]"),
        (["checkpoint.ema.decay=0.9999"], "keeps 0.961 of the initial adapter"),
        (["checkpoint.ema.decay=0.995"], "keeps 0.135 of the initial adapter"),
        (["checkpoint.ema.start_step=10"], "start_step"),
        (["train.optimizer.weight_decay=0.0"], "weight_decay"),
        (["train.optimizer.betas=[0.9,0.99]"], "betas must be [0.9, 0.95]"),
    ),
)
def test_fine_tune_recipe_bounds(run_env, overrides: list[str], message: str) -> None:
    with pytest.raises(ConfigurationError, match=re.escape(message)):
        validate_h3_config(_config(STAGE1, overrides))


def test_modes_need_av1_their_initialization_and_an_explicit_min_lr(run_env) -> None:
    fine_tune = ["train.stage0p5_av_scratch=false", "train.stage0p5_av_finetune=true"]
    with pytest.raises(ConfigurationError, match="set checkpoint.initialization.student"):
        validate_h3_config(_config(STAGE1, fine_tune))
    warm = [
        "checkpoint.initialization.student.path=/models/stage0p5",
        "checkpoint.initialization.student.weight_source=ema",
        "checkpoint.initialization.student.stage=stage0p5",
    ]
    assert validate_h3_config(_config(STAGE1, fine_tune + warm)).stage == "stage0p5"
    with pytest.raises(ConfigurationError, match="stage0p5_av_scratch trains a fresh LoRA"):
        validate_h3_config(_config(STAGE1, warm))
    with pytest.raises(ConfigurationError, match="exclude each other"):
        validate_h3_config(_config(STAGE1, ["train.stage0p5_av_finetune=true"] + warm))
    config = _config(STAGE1, [])
    del config["train"]["optimizer"]["min_lr_ratio"]
    with pytest.raises(ConfigurationError, match="min_lr_ratio"):
        validate_h3_config(config)
    with pytest.raises(ConfigurationError, match="h3.158f.av1"):
        validate_h3_config(_config(STAGE1, ["data.preencode_version=h3.158f.v1"]))


def test_cpu_state_profile_keeps_its_batch_pin(run_env) -> None:
    with pytest.raises(ConfigurationError, match="global_batch_size must be 2"):
        validate_h3_config(_config(STAGE1, A100 + ["train.gradient_accumulation_steps=2", "train.global_batch_size=4"]))


def _contract(overrides: list[str]):
    return _checkpoint_contract(
        config=_config(STAGE1, overrides),
        encoder_profile={"format_version": "h3.158f.av1"},
        silence_profile={},
        base_model={},
    )


def test_contract_pins_the_mode_for_exact_resume_only(run_env) -> None:
    on = _contract([])
    assert on.extras["resume_semantics"]["stage0p5_av_scratch"] == {
        "version": "h3-stage0p5-av-scratch.v1",
        "gradient_accumulation_steps": 4,
        "ema_decay": 0.99,
        "ema_start_step": 0,
    }
    assert "stage0p5_av_finetune" not in on.extras["resume_semantics"]
    fine_tune = _contract(["train.stage0p5_av_scratch=false", "train.stage0p5_av_finetune=true"])
    assert fine_tune.extras["resume_semantics"]["stage0p5_av_finetune"]["version"] == "h3-stage0p5-av-finetune.v1"
    assert "stage0p5_av_scratch" not in fine_tune.extras["resume_semantics"]
    off = _contract(["train.stage0p5_av_scratch=false"])
    assert not {"stage0p5_av_finetune", "stage0p5_av_scratch"} & set(off.extras["resume_semantics"])
    assert on != off and _inference_contract_view(on) == _inference_contract_view(off)
    assert_resume_compatible(on, _contract([]))
    for changed in (["checkpoint.ema.decay=0.98"], ["train.gradient_accumulation_steps=8", "train.global_batch_size=96"]):
        with pytest.raises(CheckpointError):
            assert_resume_compatible(on, _contract(changed))


def _launcher_plans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str, smoke: bool, overrides: tuple[str, ...] = ()
) -> list:
    for key in ("LOCAL_RANK", "LOCAL_WORLD_SIZE", "WORLD_SIZE", "RANK", "NPROC_PER_NODE", "MASTER_ADDR", "MASTER_PORT"):
        monkeypatch.delenv(key, raising=False)
    shared = tmp_path / "shared/run"
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", str(shared))
    monkeypatch.setenv("SPARKSTREAMER_VALIDATION_ROOT", "")
    if not os.environ.get("SPARKSTREAMER_NUM_NODES"):
        monkeypatch.setenv("SPARKSTREAMER_NUM_NODES", "3")
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(sys, "argv", ["launcher", stage, "1", str(int(smoke)), "", str(shared), "0", "", "40001", *overrides])
    launcher = (ROOT / "scripts/sparkstreamer/launch_av_training.sh").read_text()
    planning = launcher.split("<<'PY'\n", 1)[1].split("\ndef preflight(", 1)[0]
    namespace: dict = {}
    exec(compile(planning, "launch_av_training.sh", "exec"), namespace)
    return namespace["plans"]


@pytest.mark.parametrize("smoke", [False, True])
def test_launcher_plans_stage0p5_av(tmp_path, monkeypatch, smoke: bool) -> None:
    (plan,) = _launcher_plans(tmp_path, monkeypatch, "stage0p5-av", smoke)
    stage, path, config, _checkpoint, command, rescaled_from = plan
    assert stage == "stage0p5-av" and Path(path).name == STAGE1.name and rescaled_from is None
    assert config["train"]["stage0p5_av_scratch"] is True and "initialization" not in config["checkpoint"]
    if smoke:
        assert "checkpoint.ema.decay=0.86" in command and "train.max_steps=21" in command
        assert 0.86**21 <= 0.05
    else:
        assert "checkpoint.ema.decay" not in command


def test_launcher_refuses_a_gpu_count_that_cannot_keep_the_stage0p5_av_batch(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("SPARKSTREAMER_NUM_NODES", "25")
    with pytest.raises(SystemExit, match="cannot keep the global batch 48"):
        _launcher_plans(tmp_path, monkeypatch, "stage0p5-av", False)
    monkeypatch.setenv("SPARKSTREAMER_NUM_NODES", "3")
    with pytest.raises(ValueError, match="not a AV-curriculum stage"):
        _launcher_plans(tmp_path, monkeypatch, "stage1-av", False)


@pytest.mark.parametrize(("nodes", "gpus", "accumulation"), [("1", "8", 12), ("2", "8", 6), ("4", "8", 3), ("2", "4", 12)])
def test_launcher_rescales_stage0p5_av_to_other_gpu_counts(tmp_path, monkeypatch, nodes, gpus, accumulation) -> None:
    monkeypatch.setenv("SPARKSTREAMER_NUM_NODES", nodes)
    monkeypatch.setenv("SPARKSTREAMER_GPUS_PER_NODE", gpus)
    (plan,) = _launcher_plans(tmp_path, monkeypatch, "stage0p5-av", False)
    _stage, path, config, _checkpoint, command, rescaled_from = plan
    world = int(nodes) * int(gpus)
    assert Path(path).name == STAGE1.name and rescaled_from == 24
    assert config["distributed"]["world_size"] == world and f"--nproc-per-node={gpus}" in command
    assert config["train"]["gradient_accumulation_steps"] == accumulation
    assert config["train"]["global_batch_size"] == 48
    assert config["validation"]["sample_count"] % (world // 2) == 0


@pytest.mark.parametrize("nodes", ["3", "4"])
def test_launcher_rounds_a_user_sample_count_to_whole_dp_waves(tmp_path, monkeypatch, nodes) -> None:
    monkeypatch.setenv("SPARKSTREAMER_NUM_NODES", nodes)
    (plan,) = _launcher_plans(tmp_path, monkeypatch, "stage0p5-av", False, ("validation.sample_count=5",))
    dp = int(nodes) * 8 // 2
    assert plan[2]["validation"]["sample_count"] == dp


def test_launcher_requires_a_node_count(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("SPARKSTREAMER_NUM_NODES", "")
    original = os.environ.get
    monkeypatch.setattr(os.environ, "get", lambda key, default=None: "" if key == "SPARKSTREAMER_NUM_NODES" else original(key, default))
    with pytest.raises(SystemExit, match="--nodes N"):
        _launcher_plans(tmp_path, monkeypatch, "stage0p5-av", False)

STAGE1_AV = EXAMPLES / "causal-multi-dense-fm.yaml"
STAGE1R_AV = EXAMPLES / "causal-multi-rola-d2-fm.yaml"


def test_dense_stage1_av_starts_from_a_stage0p5_ema(run_env) -> None:
    student = _config(STAGE1_AV, [])["checkpoint"]["initialization"]["student"]
    assert (student["stage"], student["weight_source"]) == ("stage0p5", "ema")
    assert validate_h3_config(_config(STAGE1_AV, [])).stage == "stage1"
    stage1 = [
        "checkpoint.initialization.student.stage=stage1",
        "checkpoint.initialization.student.path=/models/stage1",
    ]
    assert validate_h3_config(_config(STAGE1_AV, stage1)).stage == "stage1"
    with pytest.raises(ConfigurationError, match="weight_source must be ema"):
        validate_h3_config(_config(STAGE1_AV, ["checkpoint.initialization.student.weight_source=live"]))
    with pytest.raises(ConfigurationError, match="names only a Stage1-trained source"):
        validate_h3_config(_config(STAGE1_AV, ["checkpoint.initialization.student.stage1_attention=segmented"]))


def test_stage1r_av_still_starts_from_a_stage1_checkpoint(run_env) -> None:
    assert validate_h3_config(_config(STAGE1R_AV, [])).stage == "stage1"
    with pytest.raises(ConfigurationError, match="must be 'stage1'"):
        validate_h3_config(
            _config(
                STAGE1R_AV,
                ["checkpoint.initialization.student.stage=stage0p5", "checkpoint.initialization.student.weight_source=ema"],
            )
        )
