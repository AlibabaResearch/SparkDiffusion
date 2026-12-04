# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import sparkstreamer.backends.minimax_h3.runtime as runtime_module
import sparkstreamer.backends.minimax_h3.stage0p5_validation as validation_module
from sparkstreamer.backends.minimax_h3.config import validate_h3_config
from sparkstreamer.backends.minimax_h3.runtime import SparkARTrainingRuntime
from sparkstreamer.config import load_config
from sparkstreamer.errors import ConfigurationError

from .test_av_stage0p5_loss import _batch, _core, _loss_and_grads, _silence

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "sparkstreamer" / "configs"
AV = ["data.preencode_version=h3.158f.av1", "train.audio_condition=data", "train.audio_loss_weight=1.0"]


@pytest.mark.parametrize("seed", (0, 7, 1234))
@pytest.mark.parametrize("present", (True, False))
def test_default_arguments_are_bitwise_the_released_call(seed: int, present: bool) -> None:
    core = _core()
    batch = _batch(audio=_silence() + (0.5 if present else 0.0), present=present)
    reference, reference_grads = _loss_and_grads(
        core, lambda: core.forward_losses(batch, noise_seed=seed, audio_loss_weight=1.0).total
    )
    loss, grads = _loss_and_grads(
        core,
        lambda: core.forward_losses(
            batch,
            noise_seed=seed,
            audio_loss_weight=1.0,
            noise_level=None,
            audio_noise_level=None,
            fused_prope=True,
        ).total,
    )
    assert torch.equal(loss, reference)
    for left, right in zip(reference_grads, grads, strict=True):
        assert torch.equal(left, right)


def _capture(core: Any) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    original = core._row_times
    forward = core.model.forward

    def row_times(layout: Any, video_t: Any, audio_t: Any, device: Any) -> Any:
        calls.append({"video_t": float(video_t), "audio_t": float(audio_t)})
        return original(layout, video_t, audio_t, device)

    def model_forward(**kwargs: Any) -> Any:
        calls[-1]["fused_prope"] = kwargs["fused_prope"]
        calls[-1]["audio_rows"] = kwargs["audio_hidden_states"].detach().clone()
        calls[-1]["video_rows"] = kwargs["hidden_states"].detach().clone()
        return forward(**kwargs)

    core._row_times = row_times
    core.model.forward = model_forward
    return calls


def test_fixed_levels_reuse_the_seed_noise_and_rng_stream() -> None:
    core = _core()
    calls = _capture(core)
    batch = _batch(audio=_silence() + 0.5, present=True)
    torch.manual_seed(3)
    core.forward_losses(batch, noise_seed=11, audio_loss_weight=1.0)
    after_random = torch.get_rng_state()
    torch.manual_seed(3)
    core.forward_losses(batch, noise_seed=11, audio_loss_weight=1.0, noise_level=0.8, audio_noise_level=0.5)
    assert torch.equal(torch.get_rng_state(), after_random)
    drawn, fixed = calls
    assert fixed["video_t"] == pytest.approx(0.2) and fixed["audio_t"] == pytest.approx(0.5)
    clean = batch.audio_latents.float().permute(0, 2, 1).reshape(1, -1, 32)

    def audio_noise(call: dict[str, Any]) -> Any:
        t = call["audio_t"]
        return (call["audio_rows"] - t * clean) / (1.0 - t)

    assert torch.allclose(audio_noise(drawn), audio_noise(fixed), atol=1e-4)
    assert torch.equal(drawn["video_rows"][:, :1008], fixed["video_rows"][:, :1008])


def test_prope_switch_reaches_the_model() -> None:
    core = _core()
    calls = _capture(core)
    batch = _batch()
    core.forward_losses(batch, noise_seed=0, audio_loss_weight=0.0)
    core.forward_losses(batch, noise_seed=0, audio_loss_weight=0.0, fused_prope=False)
    assert [call["fused_prope"] for call in calls] == [True, False]


@pytest.fixture(autouse=True)
def _run_roots(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", "/shared/run")
    monkeypatch.setenv("SPARKSTREAMER_VALIDATION_ROOT", "/local/validation")


def _config(overrides: list[str], name: str | None = None) -> dict[str, Any]:
    if name is not None:
        return load_config(EXAMPLES / name, overrides).mutable_copy()
    values = load_config(EXAMPLES / "stage0p5-av.yaml", overrides).mutable_copy()
    keys = {item.split("=", 1)[0] for item in overrides}
    values["train"].pop("stage0p5_av_scratch", None)
    values["train"]["gradient_accumulation_steps"] = 1
    values["train"]["global_batch_size"] = 12
    values["train"]["optimizer"]["warmup_steps"] = 500
    values["checkpoint"]["ema"]["decay"] = 0.9999
    if "validation.stage0p5_loss" not in keys:
        values["validation"].pop("stage0p5_loss", None)
    if "data.preencode_version" not in keys:
        values["data"]["preencode_version"] = "h3.158f.v1"
        values["data"]["silent_v1_rows"] = False
    if "train.audio_condition" not in keys:
        values["train"].pop("audio_condition", None)
    if "train.audio_loss_weight" not in keys:
        values["train"]["audio_loss_weight"] = 0.0
    return values


LOSS = (
    'validation.stage0p5_loss={"noise_levels":[0.5,0.8],"audio_noise_levels":[0.2,0.5],'
    '"audio_conditions":["data","silence"],"skip_generation":true}'
)


def test_absent_key_keeps_the_released_result() -> None:
    released = _config(AV)
    assert validate_h3_config(copy.deepcopy(released)) == validate_h3_config(copy.deepcopy(_config(AV + [LOSS])))


@pytest.mark.parametrize(
    ("name", "overrides"),
    (
        ("causal-multi-dense-fm.yaml", []),
        ("causal-few-rola-d2-dmd-cd.yaml", []),
        ("infer-causal-few-rola-d2-dmd-cd-158f-sp4.yaml", []),
    ),
)
def test_other_stages_and_actions_reject_the_key(name: str, overrides: list[str]) -> None:
    with pytest.raises(ConfigurationError, match="Stage0.5 training key"):
        validate_h3_config(_config(overrides + [LOSS], name))


@pytest.mark.parametrize(
    "value",
    (
        '{"noise_levels":[]}',
        '{"noise_levels":[1.0]}',
        '{"noise_levels":[0.5],"audio_noise_levels":[0.2,0.3]}',
        '{"noise_levels":[0.5,0.5]}',
        '{"noise_levels":[0.5,0.8],"audio_noise_levels":[0.2,0.2]}',
        '{"noise_levels":[0.5],"audio_conditions":["data","data"]}',
        '{"noise_levels":[0.5],"audio_conditions":["noise"]}',
        '{"noise_levels":[0.5],"disable_prope":1}',
        '{"noise_levels":[0.5],"passes":[]}',
        '{"noise_levels":[0.5],"passes":["live","live"]}',
        '{"noise_levels":[0.5],"passes":["base"]}',
        '{"noise_levels":[0.5],"extra":true}',
        '{"noise_levels":[0.5],"camera_conditions":["static"]}',
        '{"noise_levels":[0.5],"camera_conditions":["own","own"]}',
        '{"noise_levels":[0.5],"camera_conditions":["own","left"]}',
        '{"noise_levels":[0.5],"camera_conditions":"own"}',
        "[0.5]",
    ),
)
def test_bad_settings_are_rejected(value: str) -> None:
    with pytest.raises(ConfigurationError):
        validate_h3_config(_config(AV + [f"validation.stage0p5_loss={value}"]))


def test_data_condition_requires_av1() -> None:
    with pytest.raises(ConfigurationError, match="requires h3.158f.av1"):
        validate_h3_config(_config(['validation.stage0p5_loss={"noise_levels":[0.5],"audio_conditions":["data"]}']))
    validate_h3_config(_config(['validation.stage0p5_loss={"noise_levels":[0.5]}']))


class _Ema:
    decay = 0.5
    num_updates = 3

    def __init__(self, model: Any) -> None:
        self.model = model

    @contextmanager
    def swapped_into(self, model: Any):
        saved = model.video_scale.data.clone()
        model.video_scale.data.mul_(2.0)
        try:
            yield
        finally:
            model.video_scale.data.copy_(saved)


class _Stream:
    def __init__(self, batches: list[Any]) -> None:
        self.batches = list(batches)
        self.silence = None

    def bind_silence_latents(self, silence: Any) -> None:
        self.silence = silence

    def close(self) -> None:
        pass


def _runtime(monkeypatch: pytest.MonkeyPatch, settings: dict[str, Any], sp_rank: int = 0) -> Any:
    core = _core()
    present = _batch(audio=_silence() + 0.5, present=True)
    absent = _batch(audio=_silence(), present=False)
    batches = [
        SimpleNamespace(**{**present.__dict__, "sample_id": "a", "validation_noise_seed": 42}),
        SimpleNamespace(**{**absent.__dict__, "sample_id": "b", "validation_noise_seed": 43}),
    ]
    runtime = object.__new__(SparkARTrainingRuntime)
    runtime.config = {"validation": {"passes": ["live", "ema"], "sample_count": 2, "stage0p5_loss": settings}}
    runtime.topology = SimpleNamespace(dp_world_size=1)
    runtime.dist = SimpleNamespace(is_initialized=lambda: False)
    runtime.torch = torch
    runtime.model = core.model
    runtime.core = core
    runtime.ema = _Ema(core.model)
    runtime.audio_visual = True
    runtime.audio_condition = "data"
    runtime.silence = _silence()
    runtime._weights_id = "w"
    runtime.stage = "stage0p5"
    runtime.train_cfg = {"stage1_attention": "mask"}
    stream = _Stream(batches)
    runtime._next_batch_collective = lambda opened: opened.batches.pop(0)
    runtime.assert_sp_peer_identity = lambda identity: None
    runtime.generations = []
    runtime._validation_generation = lambda step: runtime.generations.append(step) or {"step": step}
    monkeypatch.setattr(runtime_module, "_validation_schedule", lambda validation, topology: (2, 2))
    monkeypatch.setattr(runtime_module, "_load_h3_validation_plan", lambda *a, **k: (None, None, "", ""))
    monkeypatch.setattr(runtime_module, "_reader", lambda *a, **k: stream)
    monkeypatch.setattr(runtime_module, "_collective_call", lambda fn, **k: fn())
    import sparkstreamer.backends.minimax_h3.distributed as distributed

    monkeypatch.setattr(distributed, "get_sp_rank", lambda: sp_rank)
    return runtime


SETTINGS = {
    "noise_levels": [0.5, 0.8],
    "audio_noise_levels": [0.2, 0.5],
    "audio_conditions": ["data", "silence"],
    "skip_generation": True,
}


def test_report_layout_and_determinism(monkeypatch: pytest.MonkeyPatch) -> None:
    first = validation_module.stage0p5_validation_loss(_runtime(monkeypatch, SETTINGS))
    second = validation_module.stage0p5_validation_loss(_runtime(monkeypatch, SETTINGS))
    assert first == second
    assert first["cases"] == 2 and first["sample_ids"] == ["a", "b"]
    assert first["ema_residual"] == 0.125
    for name in ("live", "ema"):
        assert first[name]["data"]["cases_with_audio"] == 1
        assert set(first[name]["data"]["audio_by_audio_noise_level"]) == {"0.2", "0.5"}
        assert "audio_by_audio_noise_level" not in first[name]["silence"]
        assert set(first[name]["video_data_minus_silence"]) == {"0.5", "0.8"}
    assert first["live"]["data"] != first["ema"]["data"]
    assert len(first["per_case"]) == 2 * 2 * 2


def test_case_values_match_direct_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = _runtime(monkeypatch, SETTINGS)
    report = validation_module.stage0p5_validation_loss(runtime)
    batch = _batch(audio=_silence() + 0.5, present=True)
    with torch.no_grad():
        direct = runtime.core.forward_losses(
            batch, noise_seed=42, audio_loss_weight=1.0, noise_level=0.8, audio_noise_level=0.5
        )
    row = next(r for r in report["per_case"] if (r["pass"], r["condition"], r["sample_id"]) == ("live", "data", "a"))
    assert row["video"][1] == float(direct.video.double()) and row["audio"][1] == float(direct.audio.double())
    assert runtime.model.training is True


def test_sp_peers_do_not_double_count(monkeypatch: pytest.MonkeyPatch) -> None:
    report = validation_module.stage0p5_validation_loss(_runtime(monkeypatch, SETTINGS, sp_rank=1))
    assert report["cases"] == 0 and report["per_case"] == []


def test_nonfinite_values_are_reported_not_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    runtime = _runtime(monkeypatch, SETTINGS)
    runtime.model.video_scale.data.fill_(float("nan"))
    report = validation_module.stage0p5_validation_loss(runtime)
    assert report["nonfinite"] > 0
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize(("skip", "generated"), ((True, []), (False, [5])))
def test_dispatch(monkeypatch: pytest.MonkeyPatch, skip: bool, generated: list[int]) -> None:
    runtime = _runtime(monkeypatch, {**SETTINGS, "skip_generation": skip})
    report = runtime._validate(5)
    assert "loss" in report and runtime.generations == generated


def test_dispatch_without_the_key_is_generation_only(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = _runtime(monkeypatch, SETTINGS)
    del runtime.config["validation"]["stage0p5_loss"]
    assert runtime._validate(5) == {"step": 5}


def test_pass_subset(monkeypatch: pytest.MonkeyPatch) -> None:
    report = validation_module.stage0p5_validation_loss(_runtime(monkeypatch, {**SETTINGS, "passes": ["live"]}))
    assert "live" in report and "ema" not in report
    assert {row["pass"] for row in report["per_case"]} == {"live"}


CAMERAS = {**SETTINGS, "camera_conditions": ["own", "static", "reversed"]}


def test_camera_conditions_validate() -> None:
    value = '{"noise_levels":[0.5],"camera_conditions":["own","static","reversed"]}'
    assert validate_h3_config(_config(AV + [f"validation.stage0p5_loss={value}"])).stage == "stage0p5"


@pytest.mark.parametrize("per_latent", (1, 3))
def test_camera_variants_move_whole_latents(per_latent: int) -> None:
    views = torch.arange(47 * per_latent * 16, dtype=torch.float32).reshape(47 * per_latent, 4, 4)
    K = torch.arange(47 * per_latent * 9, dtype=torch.float32).reshape(47 * per_latent, 3, 3)
    batch = SimpleNamespace(camera_viewmats=views, camera_K=K, sample_id="a")
    assert validation_module.camera_variant(batch, "own") is batch
    static = validation_module.camera_variant(batch, "static")
    reversed_ = validation_module.camera_variant(batch, "reversed")
    for value, original in ((static.camera_viewmats, views), (static.camera_K, K)):
        grouped = value.reshape(47, per_latent, *value.shape[1:])
        assert torch.equal(grouped, original.reshape(47, per_latent, *value.shape[1:])[:1].expand_as(grouped))
    for value, original in ((reversed_.camera_viewmats, views), (reversed_.camera_K, K)):
        grouped = original.reshape(47, per_latent, *original.shape[1:])
        assert torch.equal(value, grouped.flip(0).reshape(original.shape))
    assert torch.equal(batch.camera_viewmats, views)
    frozen = _batch(audio=_silence(), present=True)
    moved = validation_module.camera_variant(frozen, "reversed")
    assert torch.equal(moved.camera_viewmats, frozen.camera_viewmats.flip(0))
    with pytest.raises(ValueError, match="latent aligned"):
        validation_module.camera_variant(SimpleNamespace(camera_viewmats=views[:5], camera_K=K[:5]), "static")


def test_camera_report_pairs_against_the_own_camera(monkeypatch: pytest.MonkeyPatch) -> None:
    plain = validation_module.stage0p5_validation_loss(_runtime(monkeypatch, SETTINGS))
    runtime = _runtime(monkeypatch, CAMERAS)
    report = validation_module.stage0p5_validation_loss(runtime)
    for name in ("live", "ema"):
        for condition in ("data", "silence"):
            assert report[name][condition] == plain[name][condition]
    assert report["camera_conditions"] == ["own", "static", "reversed"]
    assert len(report["per_case"]) == 2 * (2 + 2) * 2
    entry = report["live"]["camera"]
    assert entry["condition"] == "data"
    for camera in ("static", "reversed"):
        assert set(entry[camera]["video_minus_own"]) == {"0.5", "0.8"}
    batch = _batch(audio=_silence() + 0.5, present=True)
    with torch.no_grad():
        direct = runtime.core.forward_losses(
            validation_module.camera_variant(batch, "static"),
            noise_seed=42,
            audio_loss_weight=0.0,
            audio_condition="data",
            noise_level=0.8,
            audio_noise_level=0.5,
        )
    row = next(
        r for r in report["per_case"] if (r["pass"], r["camera"], r["sample_id"]) == ("live", "static", "a")
    )
    assert row["video"][1] == float(direct.video.double()) and row["audio"] is None
    own = next(
        r
        for r in report["per_case"]
        if (r["pass"], r["condition"], r["camera"], r["sample_id"]) == ("live", "data", "own", "a")
    )
    assert row["video"][1] != own["video"][1]
