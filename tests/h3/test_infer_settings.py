# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import json
from pathlib import Path

import pytest

from sparkstreamer.backends.minimax_h3.infer_settings import STAGES, SettingsError, main, resolve
from sparkstreamer.config import load_config

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "sparkstreamer" / "configs"
CONFIGS = {
    "2": "causal-multi-dense-fm.yaml",
    "3": "causal-multi-rola-d2-fm.yaml",
    "4": "causal-few-rola-d2-cd.yaml",
    "5": "causal-few-rola-d2-dmd-cd.yaml",
    "6": "causal-few-rola-d2-dmd-cd-sgfplus.yaml",
    "7": "causal-few-rola-d2-dmd-cd-sgfplus-extrap.yaml",
}


@pytest.fixture(autouse=True)
def _run_roots(monkeypatch):
    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", "/shared/run")
    monkeypatch.setenv("SPARKSTREAMER_VALIDATION_ROOT", "/local/validation")


def _stage(run_root: Path, stage: str, steps=(20, 40), *, qat=False, ema=True, edit=None) -> Path:
    stage_dir = run_root / STAGES[stage][0]
    stage_dir.mkdir(parents=True)
    config = load_config(EXAMPLES / CONFIGS[stage]).mutable_copy()
    if edit:
        edit(config)
    (stage_dir / "resolved-config.json").write_text(json.dumps(config))
    for step in steps:
        checkpoint = stage_dir / f"checkpoint_model_{step:06d}"
        checkpoint.mkdir()
        (checkpoint / "COMPLETE.json").write_text("{}")
        extras = {"qat": {"version": "h3-qat.v1", "config": {"weight_format": "mxfp8"}}} if qat else {}
        files = [{"path": "adapter.pt", "size": 4_154_428_354}, {"path": "ema.pt", "size": 8_308_856_708 if ema else 848}]
        (checkpoint / "checkpoint-manifest.json").write_text(json.dumps({"contract": {"extras": extras}, "files": files}))
    return stage_dir


def _env(tmp_path, stage, **switches):
    return {"STAGE": stage, "RUN_ROOT": str(tmp_path), **{key: str(value) for key, value in switches.items()}}


def _argv(resolved, index=0):
    return list(resolved.launches[index].argv)


def _after(argv, flag):
    index = argv.index(flag)
    values = []
    for item in argv[index + 1:]:
        if item.startswith("--"):
            break
        values.append(item)
    return values


def _sets(argv):
    return dict(argv[i + 1].split("=", 1) for i, item in enumerate(argv) if item == "--set")


@pytest.mark.parametrize("stage", ["2", "3", "4", "5", "6", "7"])
def test_each_stage_defaults_to_its_last_checkpoint_both_weights_as_trained(tmp_path, stage) -> None:
    stage_dir = _stage(tmp_path, stage)
    resolved = resolve(_env(tmp_path, stage), native_dir=ROOT)
    assert len(resolved.launches) == 1
    argv = _argv(resolved)
    assert argv[:3] == ["torchrun", "--standalone", "--nproc-per-node=8"]
    assert argv[3] == str(ROOT / "scripts/sparkstreamer/eval_checkpoints.py")
    assert _after(argv, "--config") == [str(stage_dir / "resolved-config.json")]
    assert _after(argv, "--checkpoint") == [str(stage_dir / "checkpoint_model_000040")]
    assert _after(argv, "--weights") == ["live", "ema"]
    assert _after(argv, "--qat") == ["auto"]
    assert _after(argv, "--sample-count") == ["8"]
    assert _after(argv, "--output-dir") == [str(stage_dir / "offline-eval")]
    for flag in ("--history", "--steps", "--noise-seed-offset", "--plan"):
        assert flag not in argv
    assert resolved.env["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] == "0"


def test_machine_default_and_its_pre_release_name(tmp_path) -> None:
    _stage(tmp_path, "5")
    default = resolve(_env(tmp_path, "5"), native_dir=ROOT)
    assert resolve(_env(tmp_path, "5", MACHINE="default"), native_dir=ROOT).env == default.env
    assert resolve(_env(tmp_path, "5", MACHINE="dlc"), native_dir=ROOT).env == default.env
    with pytest.raises(SettingsError, match="MACHINE must be one of"):
        resolve(_env(tmp_path, "5", MACHINE="unsupported-machine"), native_dir=ROOT)


def test_checkpoint_selection(tmp_path) -> None:
    stage_dir = _stage(tmp_path, "3", steps=(206, 412, 618))
    pick = lambda value: [
        Path(item).name for i, item in enumerate(_argv(resolve(_env(tmp_path, "3", CKPT=value), native_dir=ROOT)))
        if i and _argv(resolve(_env(tmp_path, "3", CKPT=value), native_dir=ROOT))[i - 1] == "--checkpoint"
    ]
    assert pick("all") == ["checkpoint_model_000206", "checkpoint_model_000412", "checkpoint_model_000618"]
    assert pick("206, 618") == ["checkpoint_model_000206", "checkpoint_model_000618"]
    assert pick(str(stage_dir / "checkpoint_model_000412")) == ["checkpoint_model_000412"]
    with pytest.raises(SettingsError, match="CKPT step 300"):
        resolve(_env(tmp_path, "3", CKPT="300"), native_dir=ROOT)
    with pytest.raises(SettingsError, match="twice"):
        resolve(_env(tmp_path, "3", CKPT="206 206"), native_dir=ROOT)
    (stage_dir / "checkpoint_model_000800").mkdir()
    assert pick("last") == ["checkpoint_model_000618"]


def test_history_steps_seed_and_extras_pass_through(tmp_path) -> None:
    _stage(tmp_path, "3")
    argv = _argv(resolve(_env(tmp_path, "3", HISTORY="gt,self", STEPS=8, WEIGHTS="ema", SAMPLES=4, SEED_OFFSET=5,
                              SHARD=4, STAGING="/tmp/stage", SETS="a.b=1; c=2"), native_dir=ROOT))
    assert _after(argv, "--history") == ["gt", "self"]
    assert _after(argv, "--steps") == ["8"]
    assert _after(argv, "--weights") == ["ema"]
    assert _after(argv, "--sample-count") == ["4"]
    assert _after(argv, "--noise-seed-offset") == ["5"]
    assert _after(argv, "--fsdp-frozen-base-shard-size") == ["4"]
    assert _after(argv, "--staging-root") == ["/tmp/stage"]
    assert _sets(argv) == {"a.b": "1", "c": "2"}
    assert "--training-shards" not in argv
    argv = _argv(resolve(_env(tmp_path, "3", TRAINING_SHARDS=2), native_dir=ROOT))
    assert _after(argv, "--training-shards") == ["2"]


def test_steps_are_for_the_multi_step_stages_only(tmp_path) -> None:
    _stage(tmp_path, "4")
    with pytest.raises(SettingsError, match="STEPS is for stages 2-3"):
        resolve(_env(tmp_path, "4", STEPS=8), native_dir=ROOT)


def test_quantization_is_a_switch_of_the_final_stages(tmp_path) -> None:
    for stage in ("2", "3", "4", "5", "6", "7"):
        _stage(tmp_path, stage)
    for stage in ("2", "3", "4"):
        with pytest.raises(SettingsError, match="sample as their checkpoint was trained"):
            resolve(_env(tmp_path, stage, QUANT="on"), native_dir=ROOT)
    for stage in ("2", "3"):
        assert _after(_argv(resolve(_env(tmp_path, stage, QUANT="off"), native_dir=ROOT)), "--qat") == ["off"]
    for stage in ("5", "6", "7"):
        assert _after(_argv(resolve(_env(tmp_path, stage, QUANT="both"), native_dir=ROOT)), "--qat") == ["off", "on"]
        assert _after(_argv(resolve(_env(tmp_path, stage, QUANT="off"), native_dir=ROOT)), "--qat") == ["off"]


@pytest.mark.parametrize("stage", ["5", "6", "7"])
def test_ptq_is_gone_from_the_switchboard(tmp_path, stage) -> None:
    _stage(tmp_path, stage, steps=(1036,))
    with pytest.raises(SettingsError, match="QUANT must be one of"):
        resolve(_env(tmp_path, stage, QUANT="ptq"), native_dir=ROOT)
    with pytest.raises(SettingsError, match="QUANT must be one of"):
        resolve(_env(tmp_path, stage, QUANT="mxfp8_attn_nvfp4_ffn"), native_dir=ROOT)
    long = dict(FRAMES="source", TEST_PLAN=_plan(tmp_path), TEST_SET_ROOT="/data/test", WEIGHTS="live")
    with pytest.raises(SettingsError, match="QUANT must be one of"):
        resolve(_env(tmp_path, stage, QUANT="ptq", **long), native_dir=ROOT)


def test_vllm_and_opt_switch_rules(tmp_path) -> None:
    for stage in ("3", "5"):
        _stage(tmp_path, stage)
    with pytest.raises(SettingsError, match="VLLM_CASES"):
        resolve(_env(tmp_path, "3", BACKEND="vllm"), native_dir=ROOT)
    with pytest.raises(SettingsError, match="final stages 5, 6 and 7 only"):
        resolve(_env(tmp_path, "3", OPT="on"), native_dir=ROOT)
    with pytest.raises(SettingsError, match="set BACKEND=vllm"):
        resolve(_env(tmp_path, "5", OPT="on"), native_dir=ROOT)
    for key in ("TP", "SP", "VLLM_PYTHON", "ROLA_PROVIDER"):
        with pytest.raises(SettingsError, match=f"{key} is a switch of BACKEND=vllm"):
            resolve(_env(tmp_path, "5", **{key: "2"}), native_dir=ROOT)
    rows = dict((name, value) for name, value, _ in resolve(_env(tmp_path, "5"), native_dir=ROOT).rows)
    assert rows["BACKEND"] == "native" and rows["OPT"] == "off"


def _vllm_tree(tmp_path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    (repo / "sparkstreamer" / "serving").mkdir(parents=True)
    (repo / "sparkstreamer" / "configs").symlink_to(ROOT / "sparkstreamer" / "configs")
    (repo / "scripts" / "sparkstreamer").mkdir(parents=True)
    (repo / "scripts" / "sparkstreamer" / "vllm_infer.py").write_text("")
    return repo


@pytest.mark.parametrize("stage", ["5", "6", "7"])
def test_vllm_backend_prepares_natively_then_runs_each_checkpoint_and_weights(tmp_path, stage) -> None:
    stage_dir = _stage(tmp_path, stage, steps=(1036,))
    native = _vllm_tree(tmp_path)
    plan = _plan(tmp_path)
    switches = dict(BACKEND="vllm", FRAMES="source", TEST_PLAN=plan, TEST_SET_ROOT="/data/test",
                    VLLM_PYTHON="/envs/vllm/bin/python")
    resolved = resolve(_env(tmp_path, stage, **switches), native_dir=native)
    labels = [launch.label for launch in resolved.launches]
    assert "prepare" in labels[0] and [label.split(": ")[0].split()[-1] for label in labels[1:]] == ["vllm-live", "vllm-ema"]
    prepare = _sets(_argv(resolved, 0))
    out = stage_dir / "long-video"
    assert prepare["inference.phase"] == "prepare" and prepare["runtime.output_dir"] == str(out / "prepare")
    assert prepare["inference.work_dir"] == str(out / "condition-cache")
    assert prepare["inference.stream_decode"] == "true"
    argv = _argv(resolved, 1)
    assert argv[:3] == ["env", f"PYTHONPATH={native}", "/envs/vllm/bin/torchrun"]
    assert argv[5] == str(native / "scripts/sparkstreamer/vllm_infer.py")
    assert _after(argv, "--checkpoint") == [str(stage_dir / "checkpoint_model_001036")]
    assert _after(argv, "--weights") == ["live"]
    assert _after(argv, "--cases") == [str(out / "condition-cache" / "cases")]
    assert _after(argv, "--tp") == ["4"] and _after(argv, "--sp") == ["2"]
    assert _after(argv, "--frames") == ["source"] and _after(argv, "--provider") == ["auto"]
    assert _after(argv, "--output-dir") == [str(out / "checkpoint_model_001036" / "vllm-live")]
    assert _after(argv, "--seed") == [str(load_config(EXAMPLES / CONFIGS[stage]).mutable_copy()["validation"]["noise_seed"])]
    assert "--silence" not in argv
    resolved = resolve(_env(tmp_path, stage, **{**switches, "WEIGHTS": "live", "QUANT": "both"}), native_dir=native)
    assert resolved.launches[1].label.split(": ")[0].split()[-1] == "vllm-live"
    assert _after(_argv(resolved, 1), "--quant") == ["off"]
    with pytest.raises(SettingsError, match="nothing to run"):
        resolve(_env(tmp_path, stage, **{**switches, "WEIGHTS": "live", "QUANT": "on"}), native_dir=native)
    argv = _argv(resolve(_env(tmp_path, stage, **{**switches, "FRAMES": "158", "TP": 8, "SP": 1}), native_dir=native), 1)
    assert _after(argv, "--frames") == ["158"] and _after(argv, "--tp") == ["8"] and _after(argv, "--sp") == ["1"]
    assert _after(argv, "--opt") == ["off"]
    resolved = resolve(_env(tmp_path, stage, **{**switches, "OPT": "on"}), native_dir=native)
    assert _after(_argv(resolved, 1), "--opt") == ["on"] and resolved.launches[1].label.split(": ")[0].endswith("vllm-live-opt")


def test_vllm_backend_rules(tmp_path) -> None:
    _stage(tmp_path, "5", qat=True)
    native = _vllm_tree(tmp_path)
    base = dict(BACKEND="vllm", FRAMES="source", TEST_PLAN=_plan(tmp_path), TEST_SET_ROOT="/data/test")
    with pytest.raises(SettingsError, match="TP x SP must equal NPROC"):
        resolve(_env(tmp_path, "5", TP=3, **base), native_dir=native)
    with pytest.raises(SettingsError, match="must divide the 56 attention heads"):
        resolve(_env(tmp_path, "5", NPROC=6, TP=3, SP=2, **base), native_dir=native)
    labels = lambda resolved: [launch.label.split(": ")[0].split()[-1] for launch in resolved.launches[1:]]
    resolved = resolve(_env(tmp_path, "5", WEIGHTS="live", **base), native_dir=native)
    assert labels(resolved) == ["vllm-live-qat"] and _after(_argv(resolved, 1), "--quant") == ["auto"]
    resolved = resolve(_env(tmp_path, "5", WEIGHTS="live", QUANT="both", **base), native_dir=native)
    assert labels(resolved) == ["vllm-live", "vllm-live-qat"]
    assert [_after(_argv(resolved, i), "--quant") for i in (1, 2)] == [["off"], ["on"]]
    resolved = resolve(_env(tmp_path, "5", WEIGHTS="live", QUANT="on", **base), native_dir=native)
    assert labels(resolved) == ["vllm-live-qat"] and _after(_argv(resolved, 1), "--quant") == ["on"]
    with pytest.raises(SettingsError, match="QUANT must be one of"):
        resolve(_env(tmp_path, "5", QUANT="ptq", **base), native_dir=native)
    with pytest.raises(SettingsError, match="SAVE_LATENTS is a switch of the native backend"):
        resolve(_env(tmp_path, "5", QUANT="off", SAVE_LATENTS=1, **base), native_dir=native)
    with pytest.raises(SettingsError, match="needs TEST_PLAN"):
        resolve(_env(tmp_path, "5", QUANT="off", BACKEND="vllm"), native_dir=native)
    with pytest.raises(SettingsError, match="needs the SparkStreamer serving package"):
        resolve(_env(tmp_path, "5", QUANT="off", **base), native_dir=tmp_path / "elsewhere" / "sparkstreamer_native")
    resolved = resolve(_env(tmp_path, "5", QUANT="off", NPROC=4, MACHINE="a100", **base), native_dir=native)
    assert _after(_argv(resolved, 1), "--tp") == ["2"] and _after(_argv(resolved, 1), "--sp") == ["2"]


def test_the_stage_must_match_its_config(tmp_path) -> None:
    stage_dir = _stage(tmp_path, "5")
    with pytest.raises(SettingsError, match="stage-5 config, not stage 6"):
        resolve({"STAGE": "6", "STAGE_DIR": str(stage_dir)}, native_dir=ROOT)
    with pytest.raises(SettingsError, match="stage-5 config, not stage 4"):
        resolve({"STAGE": "4", "STAGE_DIR": str(stage_dir)}, native_dir=ROOT)
    with pytest.raises(SettingsError, match="no training config"):
        resolve(_env(tmp_path, "3"), native_dir=ROOT)
    with pytest.raises(SettingsError, match="STAGE must be one of"):
        resolve(_env(tmp_path, "8"), native_dir=ROOT)


def test_stage_7_is_sgf_plus_trained_with_mixed_lengths(tmp_path) -> None:
    six = _stage(tmp_path / "a", "6")
    seven = _stage(tmp_path / "b", "7")
    with pytest.raises(SettingsError, match="stage-6 config, not stage 7"):
        resolve({"STAGE": "7", "STAGE_DIR": str(six)}, native_dir=ROOT)
    off = _stage(tmp_path / "c", "7", edit=lambda c: c["train"]["length_extrapolation"].update(enabled=False))
    with pytest.raises(SettingsError, match="stage-6 config, not stage 7"):
        resolve({"STAGE": "7", "STAGE_DIR": str(off)}, native_dir=ROOT)
    assert resolve({"STAGE": "6", "STAGE_DIR": str(seven)}, native_dir=ROOT).launches
    with pytest.raises(SettingsError, match="stage-6 or 7 config, not stage 5"):
        resolve({"STAGE": "5", "STAGE_DIR": str(seven)}, native_dir=ROOT)


def test_clip_runs_refuse_long_video_switches(tmp_path) -> None:
    _stage(tmp_path, "5")
    for key in ("TEST_PLAN", "SEED", "BASE_MODEL"):
        with pytest.raises(SettingsError, match=f"{key} is a switch of FRAMES=source"):
            resolve(_env(tmp_path, "5", **{key: "x"}), native_dir=ROOT)


def _plan(tmp_path, frames=3840) -> Path:
    path = tmp_path / "plan.json"
    path.write_text(json.dumps([{"key": "a", "num_frames": 960}, {"key": "b", "num_frames": frames}]))
    return path


@pytest.mark.parametrize("stage", ["5", "6", "7"])
def test_long_video_runs_once_per_checkpoint_weights_and_quantization(tmp_path, stage) -> None:
    stage_dir = _stage(tmp_path, stage, steps=(1036,), qat=True)
    plan = _plan(tmp_path)
    resolved = resolve(_env(tmp_path, stage, FRAMES="source", TEST_PLAN=plan, TEST_SET_ROOT="/data/test", NPROC=4,
                            QUANT="both", MACHINE="a100", SAVE_LATENTS=1),
                       native_dir=ROOT)
    labels = [launch.label.split(": ")[0].split()[-1] for launch in resolved.launches]
    assert labels == ["live", "live-qat", "ema", "ema-qat"]
    argv = _argv(resolved, 1)
    assert argv[3:6] == ["-m", "sparkstreamer", "infer"]
    assert Path(_after(argv, "--config")[0]).name.startswith("infer-causal-few-rola-d2-dmd-cd")
    sets = _sets(argv)
    checkpoint = stage_dir / "checkpoint_model_001036"
    assert sets["checkpoint.resume_from"] == str(checkpoint)
    assert sets["checkpoint.weight_source"] == "live"
    assert sets["inference.expected_step"] == "1036"
    assert sets["inference.qat"] == "checkpoint"
    assert sets["inference.stream_decode"] == "true"
    assert sets["inference.save_latents"] == "true"
    assert "inference.steprelay_stages" not in sets
    assert sets["inference.plan"] == str(plan)
    assert sets["distributed.world_size"] == sets["distributed.sequence_parallel_size"] == "4"
    assert sets["train.fsdp.frozen_base_shard_size"] == "4"
    assert sets["runtime.output_dir"] == str(stage_dir / "long-video" / "checkpoint_model_001036" / "live-qat")
    assert sets["model.checkpoint_path"] == load_config(EXAMPLES / CONFIGS[stage]).mutable_copy()["model"]["checkpoint_path"]
    assert resolved.env["NCCL_BUFFSIZE"] == "1048576"


@pytest.mark.parametrize("stages,sp", [(2, 4), (3, 1), (4, 2)])
def test_steprelay_launch_matches_native_config(tmp_path, stages, sp):
    from sparkstreamer.backends.minimax_h3.config import validate_h3_config

    _stage(tmp_path, "7", qat=True)
    base = _env(tmp_path, "7", FRAMES="source", TEST_PLAN=_plan(tmp_path), TEST_SET_ROOT="/data/test")
    resolved = resolve(dict(base, NPROC=str(stages * sp), STEPRELAY_STAGES=str(stages)), native_dir=ROOT)
    assert "STEPRELAY_STAGES" in resolved.table()
    argv = _argv(resolved)
    assert "--nnodes=1" in argv and "--node-rank=0" in argv
    assert f"--nproc-per-node={stages * sp}" in argv
    sets = _sets(argv)
    assert sets["inference.steprelay_stages"] == str(stages)
    assert sets["train.fsdp.frozen_base_shard_size"] == sets["distributed.sequence_parallel_size"] == str(sp)
    assert sets["runtime.output_dir"].endswith(f"/live-qat-steprelay{stages}-sp{sp}")
    assert sets["inference.work_dir"] == _sets(_argv(resolve(base, native_dir=ROOT)))["inference.work_dir"]
    config = load_config(_after(argv, "--config")[0], [f"{k}={v}" for k, v in sets.items()])
    assert validate_h3_config(config.mutable_copy()).sequence_parallel_size == sp


def test_steprelay_switch_rejects_unsupported_modes_and_topologies(tmp_path):
    _stage(tmp_path, "5")
    base = _env(tmp_path, "5", FRAMES="source", TEST_PLAN=_plan(tmp_path), TEST_SET_ROOT="/data/test")
    assert resolve(base, native_dir=ROOT) == resolve(dict(base, STEPRELAY_STAGES="1"), native_dir=ROOT)
    for invalid in (
        {"FRAMES": "158"}, {"BACKEND": "vllm"}, {"NPROC": "1"}, {"NPROC": "5"},
        {"NPROC": "6"}, {"SHARD": "8"}, {"STEPRELAY_STAGES": "5"}, {"SETS": "inference.steprelay_stages=1"},
    ):
        with pytest.raises(SettingsError, match="STEPRELAY_STAGES|StepRelay"):
            resolve({**base, "STEPRELAY_STAGES": "2", **invalid}, native_dir=ROOT)


def test_long_video_rules(tmp_path) -> None:
    _stage(tmp_path, "3")
    _stage(tmp_path, "5", qat=False, ema=False)
    plan = _plan(tmp_path, frames=900)
    base = {"FRAMES": "source", "TEST_PLAN": plan, "TEST_SET_ROOT": "/data/test"}
    with pytest.raises(SettingsError, match="FRAMES=source.*stages 5, 6 and 7; stages 2-4 use FRAMES=158"):
        resolve(_env(tmp_path, "3", **base), native_dir=ROOT)
    with pytest.raises(SettingsError, match="HISTORY must be self"):
        resolve(_env(tmp_path, "5", HISTORY="gt", **base), native_dir=ROOT)
    with pytest.raises(SettingsError, match="SEED_OFFSET is a switch of FRAMES=158"):
        resolve(_env(tmp_path, "5", SEED_OFFSET=3, **base), native_dir=ROOT)
    with pytest.raises(SettingsError, match="needs TEST_PLAN"):
        resolve(_env(tmp_path, "5", FRAMES="source"), native_dir=ROOT)
    resolved = resolve(_env(tmp_path, "5", QUANT="both", SEED=7, **base), native_dir=ROOT)
    assert [launch.label.split(": ")[0].split()[-1] for launch in resolved.launches] == ["live"]
    sets = _sets(_argv(resolved))
    assert sets["inference.stream_decode"] == "false" and sets["validation.noise_seed"] == "7"
    with pytest.raises(SettingsError, match="nothing to run"):
        resolve(_env(tmp_path, "5", WEIGHTS="ema", **base), native_dir=ROOT)
    with pytest.raises(SettingsError, match="above 960 frames STREAM_DECODE must be on"):
        resolve(_env(tmp_path, "5", STREAM_DECODE=0, **{**base, "TEST_PLAN": _plan(tmp_path, 3840)}), native_dir=ROOT)


def test_long_video_template_must_match_the_trained_model(tmp_path) -> None:
    def one_dense_chunk(config):
        config["model"]["rola"]["dense_chunks"] = 1

    _stage(tmp_path, "5", edit=one_dense_chunk)
    with pytest.raises(SettingsError, match="model.rola.dense_chunks"):
        resolve(_env(tmp_path, "5", FRAMES="source", TEST_PLAN=_plan(tmp_path), TEST_SET_ROOT="/t"), native_dir=ROOT)


def test_data_root_override(tmp_path) -> None:
    _stage(tmp_path, "5")
    sets = _sets(_argv(resolve(_env(tmp_path, "5", FRAMES="source", TEST_PLAN=_plan(tmp_path), TEST_SET_ROOT="/t",
                                    DATA_ROOT="/path/to/data", BASE_MODEL="/path/to/base"), native_dir=ROOT)))
    assert sets["data.index_root"] == sets["data.transport.root"] == "/path/to/data"
    assert sets["data.silence_latents_path"].startswith("/path/to/data/latent-wds/")
    assert sets["model.checkpoint_path"] == "/path/to/base"


def test_main_takes_key_value_arguments_and_dry_runs(tmp_path, capsys) -> None:
    _stage(tmp_path, "4")
    assert main(["STAGE=4", f"RUN_ROOT={tmp_path}", "DRY_RUN=1"], env={}) == 0
    out = capsys.readouterr().out
    assert "H3 inference settings" in out and "eval_checkpoints.py" in out and "four-step SGF" in out
    assert main(["stage=4"], env={}) == 2
    assert main(["STAGE=4", f"RUN_ROOT={tmp_path}", "QUANT=on"], env={}) == 2
    assert "sample as their checkpoint was trained" in capsys.readouterr().err


@pytest.mark.parametrize("stage", ["2", "3", "4", "5", "6", "7"])
@pytest.mark.parametrize("history", ["self", "gt", "gt_video", "gt_audio"])
@pytest.mark.parametrize("nproc,tp,sp", [(1,1,1), (4,4,1), (4,2,2)])
def test_vllm_prepared_cases_all_stages_weights_histories(tmp_path, stage, history, nproc, tp, sp):
    _stage(tmp_path, stage)
    result = resolve(_env(tmp_path, stage, BACKEND="vllm", VLLM_CASES=tmp_path / "export",
                          HISTORY=history, WEIGHTS="live ema", NPROC=nproc, TP=tp, SP=sp), native_dir=ROOT)
    assert len(result.launches) == 2
    for index, weights in enumerate(("live", "ema")):
        argv = _argv(result, index)
        assert _after(argv, "--stage") == [{"7": "6"}.get(stage, stage)]
        assert _after(argv, "--weights") == [weights]
        assert _after(argv, "--history") == [history]
        assert _after(argv, "--tp") == [str(tp)]
        assert _after(argv, "--sp") == [str(sp)]
        assert _after(argv, "--steps") == ["29" if stage in ("2", "3") else "4"]
        assert _after(argv, "--opt") == ["off"]


@pytest.mark.parametrize("stage", ["5", "6", "7"])
def test_vllm_final_prepared_cases_keep_opt_and_qat(tmp_path, stage):
    _stage(tmp_path, stage, qat=True)
    result = resolve(_env(tmp_path, stage, BACKEND="vllm", VLLM_CASES=tmp_path / "export",
                          OPT="on", QUANT="on", HISTORY="self", WEIGHTS="live"), native_dir=ROOT)
    argv = _argv(result)
    assert _after(argv, "--opt") == ["on"]
    assert _after(argv, "--quant") == ["on"]


def test_frozen_case_export_preserves_conditions_and_gt(tmp_path, monkeypatch):
    import importlib.util
    from types import SimpleNamespace

    import torch
    from safetensors.torch import load_file
    from sparkstreamer.backends.minimax_h3 import artifacts, runtime

    spec = importlib.util.spec_from_file_location("_h3_case_export", ROOT / "scripts/sparkstreamer/eval_checkpoints.py")
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    plan = tmp_path / "frozen-plan.json"
    plan.write_text(json.dumps({"cases": [{"sample_id": "sample"}]}))
    case = SimpleNamespace(sample_id="sample", start_frame=0, noise_seed=42, prompt="test")
    batch = SimpleNamespace(
        sample_id="sample", start_frame=0, validation_noise_seed=42,
        camera_viewmats=torch.eye(4).repeat(47, 1, 1), camera_K=torch.eye(3).repeat(47, 1, 1),
        rollout_camera_viewmats=None, rollout_camera_K=None,
        prompt_embeds=torch.zeros(2, 5120, dtype=torch.bfloat16), text_token_tags=torch.tensor([1, 0]),
        anchor_latents=torch.zeros(24, 1, 2, 2), target_latents=torch.ones(24, 47, 2, 2),
        audio_present=True, audio_latents=torch.ones(2, 32, 263),
    )
    closed = []
    stream = SimpleNamespace(
        encoder_profile={}, candidates=[None], _select=lambda *args: batch,
        bind_silence_latents=lambda *args: None, close=lambda: closed.append(True),
    )
    monkeypatch.setattr(driver, "_read_plan", lambda *args: ("digest", [case], ("sample",)))
    monkeypatch.setattr(artifacts, "load_silence_latents", lambda *args, **kwargs: (None, {}))
    monkeypatch.setattr(runtime, "_reader", lambda *args, **kwargs: stream)
    monkeypatch.setattr(runtime, "_assert_encoder_silence_identity", lambda *args: None)
    out = tmp_path / "export"
    args = SimpleNamespace(sample_count=1, plan=str(plan), export_vllm_cases=str(out))
    config = {"validation": {"sample_count": 1}, "data": {"silence_latents_path": "unused", "width": 32, "height": 32}}
    assert driver._export_vllm_cases(args, config) == 0
    condition = load_file(str(out / "cases/slot-0000/condition.safetensors"))
    history = load_file(str(out / "cases/slot-0000/history.safetensors"))
    assert set(condition) == {"prompt_embeds", "text_token_tags", "anchor_latents", "viewmats", "K"}
    assert condition["viewmats"].shape == (50, 4, 4)
    assert torch.equal(history["target_latents"], batch.target_latents)
    assert history["audio_present"].dtype == torch.bool
    assert closed == [True]
    assert json.loads((out / "plan.json").read_text())[0]["validation_noise_seed"] == 42
    with pytest.raises(SystemExit, match="case export exists"):
        driver._export_vllm_cases(args, config)
