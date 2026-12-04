# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import pytest

from sparkstreamer.backends.minimax_h3.checkpoint_eval import (
    EvalRun,
    checkpoint_eval_plan,
    checkpoint_kind,
    checkpoint_runs,
    checkpoint_step,
    generation_settings,
)
from sparkstreamer.backends.minimax_h3.config import validate_h3_config
from sparkstreamer.backends.minimax_h3.eval_sampler import (
    SparkARChunkEuler,
    parse_histories,
    parse_history,
    validation_generation_settings,
    validation_pass_label,
)
from sparkstreamer.config import load_config
from sparkstreamer.errors import ConfigurationError

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "sparkstreamer" / "configs"
SCRIPT = ROOT / "scripts/sparkstreamer/eval_checkpoints.py"
STAGES = {
    "causal-multi-dense-fm.yaml": ("flow_matching", "stage1", 29, ("gt",)),
    "causal-multi-rola-d2-fm.yaml": ("flow_matching", "stage1", 29, ("gt",)),
    "causal-few-rola-d2-cd.yaml": ("causal_cd", "stage1", 4, ("gt",)),
    "causal-few-rola-d2-dmd-cd.yaml": ("sgf", "stage2", 4, ("self",)),
    "causal-few-rola-d2-dmd-cd-sgfplus.yaml": ("sgf", "stage2", 4, ("self",)),
}


@pytest.fixture(autouse=True)
def _run_roots(monkeypatch):
    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", "/shared/run")
    monkeypatch.setenv("SPARKSTREAMER_VALIDATION_ROOT", "/local/validation")


def _example(name: str) -> dict:
    return load_config(EXAMPLES / name).mutable_copy()


def test_history_accepts_one_mode_or_a_list() -> None:
    assert parse_histories({}) == ("self",)
    assert parse_histories({"validation": {"history": "gt"}}) == ("gt",)
    assert parse_histories({"validation": {"history": ["gt", "self"]}}) == ("gt", "self")
    assert parse_history({"validation": {"history": ["gt"]}}) == "gt"
    for bad, match in (([], "non-empty list"), (["gt", "gt"], "twice"), (["teacher"], "must be one of"), (3, "non-empty")):
        with pytest.raises(ValueError, match=match):
            parse_histories({"validation": {"history": bad}})
    with pytest.raises(ValueError, match="samples one"):
        parse_history({"validation": {"history": ["gt", "self"]}})


def test_pass_names_change_only_when_several_histories_are_sampled() -> None:
    assert validation_pass_label("live", "gt", ("gt",)) == "live"
    assert validation_pass_label("ema", "self", ("self",)) == "ema"
    assert [validation_pass_label(w, h, ("gt", "self")) for w in ("live", "ema") for h in ("gt", "self")] == [
        "live-gt", "live-self", "ema-gt", "ema-self"
    ]


def test_validation_settings_pick_one_listed_history() -> None:
    config = {"validation": {"num_inference_steps": 29, "eval_sampler": {"name": "chunk_euler", "num_steps": 29},
                             "history": ["gt", "self"]}}
    gt = validation_generation_settings(config, history="gt")
    own = validation_generation_settings(config, history="self")
    assert gt.history == "gt" and gt.case_metadata["diag_history"] == "gt"
    assert own.history == "self" and "diag_history" not in own.case_metadata
    assert gt.sampler == own.sampler == SparkARChunkEuler(29)
    with pytest.raises(ValueError, match="samples one"):
        validation_generation_settings(config)


@pytest.mark.parametrize("name", list(STAGES))
def test_every_stage_config_takes_a_history_list_for_training(name) -> None:
    config = _example(name)
    config["validation"]["history"] = ["gt", "self"]
    validate_h3_config(config)
    config["validation"]["history"] = ["gt", "gt"]
    with pytest.raises(ConfigurationError, match="twice"):
        validate_h3_config(config)


def test_native_infer_refuses_a_history_list() -> None:
    config = _example("infer-causal-few-rola-d2-dmd-cd-158f-sp4.yaml")
    config["validation"]["history"] = "gt"
    validate_h3_config(config)
    config["validation"]["history"] = ["gt", "self"]
    with pytest.raises(ConfigurationError, match="only for training validation"):
        validate_h3_config(config)


@pytest.mark.parametrize("name", list(STAGES))
def test_each_stage_samples_with_its_training_sampler(name) -> None:
    kind, load_stage, steps, histories = STAGES[name]
    config = _example(name)
    assert checkpoint_kind(config) == kind
    plan = checkpoint_eval_plan(config)
    assert plan.load_stage == load_stage and plan.sampler == ("chunk_euler" if kind == "flow_matching" else "sgf")
    assert plan.runs == tuple(EvalRun("live", mode, steps) for mode in histories)
    four = checkpoint_eval_plan(config, weights=["live", "ema"], histories=["gt", "self"])
    assert [run.name for run in four.runs] == [
        f"live-gt-{steps}step", f"live-self-{steps}step", f"ema-gt-{steps}step", f"ema-self-{steps}step"
    ]
    assert four.weights == ("live", "ema") and [run.history for run in four.runs_for("ema")] == ["gt", "self"]


@pytest.mark.parametrize("name", [n for n, v in STAGES.items() if v[0] == "flow_matching"])
def test_multi_step_stages_take_any_euler_step_count(name) -> None:
    config = _example(name)
    plan = checkpoint_eval_plan(config, steps=8)
    assert {run.steps for run in plan.runs} == {8}
    settings = generation_settings(plan, plan.runs[0])
    assert settings.sampler == SparkARChunkEuler(8) and settings.num_inference_steps == 8
    assert settings.case_metadata["eval_sampler"]["num_steps"] == 8
    for bad in (1, 65):
        with pytest.raises(ValueError, match=r"\[2,64\]"):
            checkpoint_eval_plan(config, steps=bad)


@pytest.mark.parametrize("name", [n for n, v in STAGES.items() if v[0] != "flow_matching"])
def test_four_step_stages_refuse_other_step_counts(name) -> None:
    config = _example(name)
    assert {run.steps for run in checkpoint_eval_plan(config, steps=4).runs} == {4}
    with pytest.raises(ValueError, match="--steps must be 4"):
        checkpoint_eval_plan(config, steps=8)
    plan = checkpoint_eval_plan(config, histories=["gt", "self"])
    gt, own = (generation_settings(plan, run) for run in plan.runs)
    assert gt.sampler is None and gt.num_inference_steps == 4 and gt.history == "gt"
    assert gt.case_metadata == {"diag_history": "gt"} and own.case_metadata == {} and own.history == "self"


def test_plan_rejects_bad_switches() -> None:
    config = _example("causal-multi-rola-d2-fm.yaml")
    for kwargs, match in (
        ({"weights": ["both"]}, "--weights must be among"),
        ({"weights": ["live", "live"]}, "twice"),
        ({"weights": []}, "at least one"),
        ({"histories": ["teacher"]}, "must be one of"),
        ({"histories": ["gt", "gt"]}, "twice"),
        ({"steps": True}, "integer"),
    ):
        with pytest.raises(ValueError, match=match):
            checkpoint_eval_plan(config, **kwargs)


@pytest.mark.parametrize(
    ("name", "mutate", "match"),
    [
        ("stage0p5-av.yaml", None, "chunk-causal AV"),
        (
            "causal-few-rola-d2-dmd-cd.yaml",
            lambda cfg: cfg["train"].__setitem__("crossdistill", {}),
            "CrossDistill",
        ),
        (
            "causal-multi-rola-d2-fm.yaml",
            lambda cfg: cfg["train"].__setitem__("audio_layout", "prefix"),
            "chunk-causal AV",
        ),
    ],
)
def test_other_stages_are_refused(name, mutate, match) -> None:
    config = _example(name)
    if mutate is not None:
        mutate(config)
    with pytest.raises(ValueError, match=match):
        checkpoint_kind(config)
    anyflow = _example("causal-multi-rola-d2-fm.yaml")
    anyflow["train"]["objective"] = "anyflow_forward_map"
    with pytest.raises(ValueError, match="not a AV-curriculum stage"):
        checkpoint_kind(anyflow)
    anyflow["train"]["stage1_attention"] = "mask"
    with pytest.raises(ValueError, match="is not a AV-curriculum stage 2-7 config"):
        checkpoint_kind(anyflow)


STAGE5 = "causal-few-rola-d2-dmd-cd.yaml"


def test_qat_switch_follows_each_checkpoint() -> None:
    config = _example(STAGE5)
    plan = checkpoint_eval_plan(config, weights=["live", "ema"], histories=["self"])
    assert plan.qat_modes == ("auto",)
    assert [run.name for run in checkpoint_runs(plan, True)[0]] == ["live-self-4step-qat", "ema-self-4step-qat"]
    assert checkpoint_runs(plan, False) == ((EvalRun("live", "self", 4), EvalRun("ema", "self", 4)), False)
    both = checkpoint_eval_plan(config, weights=["live"], histories=["gt", "self"], qat=["off", "on"])
    assert [run.name for run in checkpoint_runs(both, True)[0]] == [
        "live-gt-4step", "live-gt-4step-qat", "live-self-4step", "live-self-4step-qat"
    ]
    runs, dropped = checkpoint_runs(both, False)
    assert [run.name for run in runs] == ["live-gt-4step", "live-self-4step"] and dropped
    only_on = checkpoint_eval_plan(config, qat=["on"])
    assert checkpoint_runs(only_on, False) == ((), True)


def test_qat_switch_rejects_what_cannot_be_quantized() -> None:
    config = _example(STAGE5)
    for qat, match in ((["auto", "off"], "give it alone"), (["int8"], "--qat must be among"), (["on", "on"], "twice")):
        with pytest.raises(ValueError, match=match):
            checkpoint_eval_plan(config, qat=qat)
    for name, match in (
        ("causal-few-rola-d2-cd.yaml", "stage 4"),
    ):
        checkpoint_eval_plan(_example(name), qat=["off"])
        with pytest.raises(ValueError, match=match):
            checkpoint_eval_plan(_example(name), qat=["off", "on"])
    checkpoint_eval_plan(_example("causal-few-rola-d2-dmd-cd-sgfplus.yaml"), qat=["off", "on"])
    checkpoint_eval_plan(_example("causal-multi-rola-d2-fm.yaml"), qat=["on"])


def test_ptq_mode_is_gone() -> None:
    config = _example("causal-few-rola-d2-dmd-cd.yaml")
    with pytest.raises(ValueError, match="--qat must be among"):
        checkpoint_eval_plan(config, qat=["ptq"])


def test_seed_offset_names_the_runs_and_defaults_to_the_plan_seed() -> None:
    config = _example("causal-few-rola-d2-dmd-cd.yaml")
    plain = checkpoint_eval_plan(config, weights=("ema",), histories=("self",))
    assert [run.name for run in plain.runs] == ["ema-self-4step"]
    assert plain.runs[0].seed_offset == 0
    shifted = checkpoint_eval_plan(config, weights=("live", "ema"), histories=("gt", "self"), seed_offset=7)
    assert [run.name for run in shifted.runs] == [
        "live-gt-4step-seed+7", "live-self-4step-seed+7", "ema-gt-4step-seed+7", "ema-self-4step-seed+7"
    ]
    runs, _ = checkpoint_runs(checkpoint_eval_plan(config, qat=("off", "on"), seed_offset=-3), True)
    assert [run.name for run in runs] == ["live-self-4step-seed-3", "live-self-4step-qat-seed-3"]
    for bad in (True, 1.5, "2"):
        with pytest.raises(ValueError, match="noise-seed-offset"):
            checkpoint_eval_plan(config, seed_offset=bad)


def test_checkpoint_step() -> None:
    assert checkpoint_step("/run/causal-few-rola-d2-cd/checkpoint_model_000412") == 412
    assert checkpoint_step(Path("/r/checkpoint_model_001036/")) == 1036
    with pytest.raises(ValueError, match="checkpoint_model_<step>"):
        checkpoint_step("/run/ema")


def _script():
    spec = importlib.util.spec_from_file_location("infer_scheme_a_checkpoints", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _args(
    tmp_path, *, steps=None, weights=("live", "ema"), history=("gt", "self"), name=None, qat=("auto",), seed_offset=0
):
    checkpoint = tmp_path / "stage" / "checkpoint_model_000020"
    checkpoint.mkdir(parents=True, exist_ok=True)
    (checkpoint / "COMPLETE.json").write_text("{}")
    return argparse.Namespace(
        config=str(EXAMPLES / (name or "causal-multi-rola-d2-fm.yaml")),
        checkpoint=[str(checkpoint)],
        output_dir=str(tmp_path / "out"),
        weights=list(weights),
        history=list(history),
        qat=list(qat),
        steps=steps,
        noise_seed_offset=seed_offset,
        overrides=[],
        sample_count=2,
        plan="",
        training_shards=0,
        staging_root="",
        fsdp_frozen_base_shard_size=None,
        prepare_only=False,
        export_vllm_cases="",
    )


def test_driver_checks_switches_before_loading_anything(tmp_path) -> None:
    script = _script()
    with pytest.raises(SystemExit, match="--steps must be 4"):
        script._run(_args(tmp_path, steps=8, name="causal-few-rola-d2-cd.yaml"))
    with pytest.raises(SystemExit, match="--weights must be among"):
        script._run(_args(tmp_path, weights=("final",)))
    args = _args(tmp_path)
    args.checkpoint.append(str(tmp_path / "stage" / "checkpoint_model_000040"))
    with pytest.raises(SystemExit, match="incomplete checkpoint"):
        script._run(args)


def test_driver_skips_ema_runs_of_checkpoints_without_an_ema(tmp_path, monkeypatch, capsys) -> None:
    torch = pytest.importorskip("torch")
    script = _script()
    args = _args(tmp_path)
    stage = tmp_path / "stage"
    torch.save(None, stage / "checkpoint_model_000020" / "ema.pt")
    for step, ema in ((30, False), (40, True)):
        checkpoint = stage / f"checkpoint_model_{step:06d}"
        checkpoint.mkdir()
        (checkpoint / "COMPLETE.json").write_text("{}")
        if ema:
            torch.save({"schema": "sparkstreamer.minimax-h3-ema.v1", "shadow": {}}, checkpoint / "ema.pt")
        args.checkpoint.append(str(checkpoint))
    sampled = []

    def sample(args, config, plan, checkpoints, steps_of, todo, output, sample_count):
        sampled.extend((checkpoint.name[-2:], run.name) for checkpoint, run in todo)
        return 0

    monkeypatch.setattr(script, "_sample", sample)
    assert script._run(args) == 0
    live = [(step, f"live-{mode}-29step") for step in ("20", "30", "40") for mode in ("gt", "self")]
    assert sorted(sampled) == sorted(live + [("40", "ema-gt-29step"), ("40", "ema-self-29step")])
    out = capsys.readouterr().out
    assert "checkpoint_model_000020 has no EMA yet" in out and "checkpoint_model_000030 has no EMA yet" in out
    assert "checkpoint_model_000040 has no EMA" not in out


def test_driver_skips_complete_runs_and_stops_at_interrupted_ones(tmp_path, capsys) -> None:
    script = _script()
    args = _args(tmp_path)
    out = Path(args.output_dir) / "checkpoint_model_000020"
    for run in ("live-gt-29step", "live-self-29step", "ema-gt-29step", "ema-self-29step"):
        (out / run).mkdir(parents=True)
        (out / run / "COMPLETE.json").write_text("{}")
    assert script._run(args) == 0
    assert "every run is complete" in capsys.readouterr().out
    args.steps = 8
    (out / "live-gt-8step").mkdir()
    with pytest.raises(SystemExit, match="interrupted run"):
        script._run(args)


def _record_qat(checkpoint: Path, mapping: dict) -> None:
    from sparkstreamer.backends.minimax_h3.qat import SparkARQATConfig

    extras = {"qat": {"version": "h3-qat.v1", "config": SparkARQATConfig.from_mapping(mapping).as_dict()}}
    (checkpoint / "checkpoint-manifest.json").write_text(json.dumps({"contract": {"extras": extras}}))


def test_driver_resolves_the_qat_switch_per_checkpoint(tmp_path, monkeypatch, capsys) -> None:
    script = _script()
    args = _args(tmp_path, name=STAGE5, weights=("live",), history=("self",), qat=("off", "on"))
    stage = tmp_path / "stage"
    trained = stage / "checkpoint_model_000040"
    trained.mkdir()
    (trained / "COMPLETE.json").write_text("{}")
    _record_qat(trained, {"weight_format": "int8", "activation_format": "int8"})
    args.checkpoint.append(str(trained))
    sampled = []

    def sample(args, config, plan, checkpoints, steps_of, todo, output, sample_count):
        sampled.extend((checkpoint.name[-2:], run.name) for checkpoint, run in todo)
        return 0

    monkeypatch.setattr(script, "_sample", sample)
    assert script._run(args) == 0
    assert sampled == [("20", "live-self-4step"), ("40", "live-self-4step"), ("40", "live-self-4step-qat")]
    out = capsys.readouterr().out
    assert "checkpoint_model_000020 was trained without QAT" in out and "000040 was trained without" not in out
    sampled.clear()
    args.qat = ["auto"]
    assert script._run(args) == 0
    assert sampled == [("20", "live-self-4step"), ("40", "live-self-4step-qat")]
    other = stage / "checkpoint_model_000060"
    other.mkdir()
    (other / "COMPLETE.json").write_text("{}")
    _record_qat(other, {"weight_format": "mxfp8", "activation_format": "mxfp8"})
    args.checkpoint.append(str(other))
    with pytest.raises(SystemExit, match="different train.qat settings"):
        script._run(args)
