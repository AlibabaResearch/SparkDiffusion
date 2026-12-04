# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import json
import random
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")

from sparkstreamer.backends.minimax_h3 import weight_swap
from sparkstreamer.backends.minimax_h3.causal_cd import (
    assert_ema_source_departed,
    assert_teacher_profile_matches,
)
from sparkstreamer.backends.minimax_h3.causal_cd_config import SparkARCausalCDConfig, SparkARCDValidation
from sparkstreamer.backends.minimax_h3.config import validate_h3_config
from sparkstreamer.backends.minimax_h3.crossdistill import SparkARSharedBasePCMTeacher
from sparkstreamer.backends.minimax_h3.ema import SparkARShardedEMA
from sparkstreamer.backends.minimax_h3.runtime import SparkARTrainingRuntime, _checkpoint_contract, _uses_anyflow
from sparkstreamer.backends.minimax_h3.sgf import h3_sgf_schedule
from sparkstreamer.backends.minimax_h3.torch_flow import make_shifted_schedule
from sparkstreamer.errors import BackendContractError, ConfigurationError

from .test_stage1_av import _batch, _core, _example, _flash_stub, _tiny_model

CONFIGS = ("causal-few-rola-d2-cd.yaml",)
CD = {"num_intervals": 48}


def cd_core(model, **train):
    return _core(model, objective="causal_cd", causal_cd=dict(CD), **train)


class StubTeacher:

    def __init__(self, events):
        self.events = events

    @contextmanager
    def active(self):
        self.events.append("teacher_in")
        with weight_swap.weight_swap_scope():
            yield
        self.events.append("teacher_out")


def install(core, events, *, guard=None):

    original = core.replay_forward
    core.cd_teacher = StubTeacher(events)

    @contextmanager
    def target():
        events.append("target_in")
        with weight_swap.weight_swap_scope():
            yield
        events.append("target_out")

    core.cd_target = target
    core.finite_guard = guard

    def spy(*args, **kwargs):
        out = original(*args, **kwargs)
        events.append(("fwd", kwargs.get("use_rola", True), weight_swap.weight_swap_active(), out[0].requires_grad))
        return out

    core.replay_forward = spy
    return core


def test_config_defaults_and_validation() -> None:
    config = SparkARCausalCDConfig.from_mapping(None)
    assert config.as_dict() == {
        "num_intervals": 48,
        "include_boundary": True,
        "teacher_solver": "euler",
        "teacher_guidance": "none",
        "teacher_placement": "shared_base",
        "target": "ema",
        "loss_space": "x0",
    }
    assert config.level_count() == 48 and SparkARCausalCDConfig(include_boundary=False).level_count() == 47
    for bad in ({"num_intervals": 50}, {"num_intervals": 0}, {"teacher_guidance": "cfg"}, {"target": "x"}, {"grid": "u"}):
        with pytest.raises(ValueError):
            SparkARCausalCDConfig.from_mapping(bad)
    spec = SparkARCDValidation.from_mapping({}, config, 48)
    assert spec.node_levels == (0, 12, 24, 36) and spec.pair_levels == (0, 12, 24, 36, 47) and spec.reference_cases == 12
    for bad in ({"node_levels": [5]}, {"pair_levels": [48]}, {"reference_cases": 49}, {"extra": 1}):
        with pytest.raises(ValueError):
            SparkARCDValidation.from_mapping(bad, config, 48)


def test_grid_is_the_shifted_schedule_and_contains_the_sgf_nodes_bit_for_bit() -> None:
    core = cd_core(_tiny_model())
    sgf_v, sgf_a = h3_sgf_schedule()
    assert torch.equal(core.cd_sigma_v, make_shifted_schedule(49, shift=12.0).sigmas)
    assert torch.equal(core.cd_sigma_a, make_shifted_schedule(49, shift=3.0).sigmas)
    assert torch.equal(core.cd_sigma_v[::12], sgf_v.sigmas) and torch.equal(core.cd_sigma_a[::12], sgf_a.sigmas)
    assert core.cd_sigma_v.numel() == 49 and float(core.cd_sigma_v[-1]) == 0.0
    with pytest.raises(ValueError, match="multiple of 4"):
        _core(_tiny_model(), objective="causal_cd", causal_cd={"num_intervals": 50})


def test_causal_cd_is_not_anyflow_anywhere(monkeypatch) -> None:
    _flash_stub(monkeypatch)
    model = _tiny_model()
    core = cd_core(model)
    assert core.anyflow is False and core.joint_anyflow is False and core.anyflow_av is None
    assert core.sample_solver == "self_forcing" and core.cd is not None
    assert _uses_anyflow({"stage": "stage1", "objective": "causal_cd"}) is False
    assert _uses_anyflow({"stage": "stage1", "objective": "flow_matching"}) is False
    assert _uses_anyflow({"stage": "stage1", "objective": "anyflow_forward_map"}) is True
    assert _uses_anyflow({"stage": "stage1"}) is True

    train = {"stage": "stage1", "objective": "causal_cd", "causal_cd": dict(CD), "fsdp": {}}
    made = _checkpoint_contract(
        config={"train": train},
        encoder_profile={},
        silence_profile={},
        base_model={},
        initialization={"student": "s", "cd_teacher": "t:shared_base"},
    )
    assert made.objective == "causal_cd" and made.objective_variant == "data_ward_velocity"
    assert made.extras["causal_cd"]["version"] == "h3-causal-cd.v1"
    assert made.extras["causal_cd"]["config"]["num_intervals"] == 48
    assert made.extras["initialization"] == {"student": "s", "cd_teacher": "t:shared_base"}
    flow = _checkpoint_contract(
        config={"train": {**train, "objective": "flow_matching"}}, encoder_profile={}, silence_profile={}, base_model={}
    )
    assert "causal_cd" not in flow.extras and "initialization" not in flow.extras

    seen = {}
    original = model.forward

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(model, "forward", spy)
    install(core, [])
    core.forward_losses(_batch(), noise_seed=3, cd_level=2)
    assert "r_timestep" not in seen


def test_use_rola_false_equals_a_model_without_rola_bit_for_bit(monkeypatch) -> None:
    _flash_stub(monkeypatch)
    plain, rola = _tiny_model(), _tiny_model(rola=True)
    plain_core, rola_core = _core(plain), _core(rola)
    batch = _batch()
    layout = plain_core.layout(batch.text_token_tags)
    views, intrinsics, frame_ids = plain_core._camera(batch, layout)
    generator = torch.Generator().manual_seed(0)
    video = torch.randn(1, layout.noisy_video_indices.numel(), 96, generator=generator)
    clean = torch.randn(1, layout.clean_video_indices.numel(), 96, generator=generator)
    anchor = torch.randn(1, layout.condition_video_indices.numel(), 96, generator=generator)
    audio_clean = torch.randn(1, 2, 32, layout.num_audio_latents, generator=generator)
    audio_noisy = torch.randn_like(audio_clean)
    args = (layout, anchor, clean, video, audio_clean, audio_noisy, torch.tensor(0.4), torch.tensor(0.6),
            batch.prompt_embeds.unsqueeze(0), views, intrinsics, frame_ids)
    with torch.no_grad():
        base_v, base_a = plain_core.replay_forward(*args)
        off_v, off_a = rola_core.replay_forward(*args, use_rola=False)
        on_v, _ = rola_core.replay_forward(*args)
    assert torch.equal(base_v, off_v) and torch.equal(base_a, off_a)
    assert not torch.equal(base_v, on_v)


@pytest.mark.parametrize("level", [0, 47])
def test_three_forwards_in_a_fixed_order_at_every_level(monkeypatch, level) -> None:
    _flash_stub(monkeypatch)
    events: list = []
    core = install(cd_core(_tiny_model()), events)
    parts = core.forward_losses(_batch(), noise_seed=5, cd_level=level)
    forwards = [e for e in events if isinstance(e, tuple)]
    assert len(forwards) == 3
    assert [f[1] for f in forwards] == [False, True, True]
    assert [f[2] for f in forwards] == [True, True, False]
    assert [f[3] for f in forwards] == [False, False, True]
    assert [e if isinstance(e, str) else "fwd" for e in events] == [
        "teacher_in", "fwd", "teacher_out", "target_in", "fwd", "target_out", "fwd",
    ]
    assert torch.isfinite(parts.total) and parts.total.requires_grad
    assert parts.diagnostics["cd_level"] == level and weight_swap.weight_swap_active() is False


def test_the_last_level_targets_the_euler_point_even_if_the_target_output_is_nan(monkeypatch) -> None:
    _flash_stub(monkeypatch)
    core = install(cd_core(_tiny_model()), [])
    records = []
    original = core.cd_forward

    def spy(draw, video, audio, sv, sa, **kw):
        out = original(draw, video, audio, sv, sa, **kw)
        records.append((video, audio, sv, sa, out))
        if len(records) == 2:
            out = (torch.full_like(out[0], float("nan")), torch.full_like(out[1], float("nan")))
        return out

    core.cd_forward = spy
    parts = core.forward_losses(_batch(), noise_seed=5, cd_level=47)
    a_v, a_a, sv, sa, (teacher_v, teacher_a) = records[0]
    student_v, student_a = records[2][4]
    assert float(core.cd_sigma_v[48]) == 0.0 and torch.isfinite(parts.total)
    expected_video = ((sv * student_v) - (sv * teacher_v)).square().flatten(1).mean(1).mean()
    torch.testing.assert_close(parts.video, expected_video, rtol=1e-5, atol=1e-9)
    expected_audio = ((sa * student_a) - (sa * teacher_a)).square().flatten(1).mean(1).mean()
    torch.testing.assert_close(parts.audio, expected_audio, rtol=1e-5, atol=1e-9)


def test_nan_after_the_first_forward_trips_the_guard_before_the_second(monkeypatch) -> None:
    _flash_stub(monkeypatch)
    events: list = []
    model = _tiny_model()
    core = cd_core(model)
    calls = []

    def guard(*values, label):
        calls.append((label, sum(1 for e in events if isinstance(e, tuple))))
        if not all(bool(torch.isfinite(v).all()) for v in values):
            raise FloatingPointError(label)

    install(core, events, guard=guard)
    inner = core.replay_forward

    def poisoned(*args, **kwargs):
        video, audio = inner(*args, **kwargs)
        if sum(1 for e in events if isinstance(e, tuple)) == 1:
            video = video * float("nan")
        return video, audio

    core.replay_forward = poisoned
    with pytest.raises(FloatingPointError, match="teacher Euler"):
        core.forward_losses(_batch(), noise_seed=5, cd_level=3)
    assert calls[-1][1] == 1 and sum(1 for e in events if isinstance(e, tuple)) == 1

    events.clear()
    calls.clear()
    core.replay_forward = inner
    core.forward_losses(_batch(), noise_seed=5, cd_level=3)
    assert [label for label, _ in calls] == ["H3 CD teacher Euler", "H3 CD target", "H3 CD loss"]
    assert [count for _, count in calls] == [1, 2, 3]


def real_swap_pair(model, delta=0.05):

    for name, parameter in model.named_parameters():
        parameter.requires_grad_("proj_out" in name or name.endswith("to_q.weight"))
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    assert trainable
    teacher = SparkARSharedBasePCMTeacher.__new__(SparkARSharedBasePCMTeacher)
    teacher.parameters = trainable
    teacher.snapshot = {k: (p.detach().clone() + delta * torch.randn_like(p)) for k, p in trainable.items()}
    teacher.stash = {k: torch.empty_like(v) for k, v in teacher.snapshot.items()}
    ema = SparkARShardedEMA(model, decay=0.9, device="cpu")
    with torch.no_grad():
        for k in ema.shadow:
            ema.shadow[k] += delta * torch.randn_like(ema.shadow[k])
    return teacher, ema, trainable


def test_swaps_leave_the_student_untouched_and_gradients_come_from_the_student_only(monkeypatch) -> None:
    _flash_stub(monkeypatch)
    model = _tiny_model()
    core = cd_core(model)
    teacher, ema, trainable = real_swap_pair(model)
    core.cd_teacher = teacher
    core.cd_target = lambda: ema.swapped_into(model)
    before = {k: p.detach().clone() for k, p in trainable.items()}
    flags, records = [], []
    original = core.cd_forward

    def spy(draw, video, audio, sv, sa, **kwargs):
        out = original(draw, video, audio, sv, sa, **kwargs)
        flags.append((weight_swap.weight_swap_active(), out[0].requires_grad, out[1].requires_grad))
        records.append((draw, video, audio, sv, sa, out))
        return out

    core.cd_forward = spy
    parts = core.forward_losses(_batch(), noise_seed=9, cd_level=10)
    assert flags == [(True, False, False), (True, False, False), (False, True, True)]
    for k, p in trainable.items():
        assert torch.equal(p.detach(), before[k]), k
    parts.total.backward()
    grads = {k: p.grad.clone() for k, p in trainable.items() if p.grad is not None}
    assert grads and all(bool(g.abs().sum() > 0) for g in grads.values())
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)

    for p in trainable.values():
        p.grad = None
    (draw, a_v, a_a, sv, sa, _), (_, b_v, b_a, sv2, sa2, (ev, ea)) = records[0], records[1]
    student_v, student_a = original(draw, a_v, a_a, sv, sa)
    target_v, target_a = b_v + sv2 * ev, b_a + sa2 * ea
    video = (a_v + sv * student_v - target_v).square().flatten(1).mean(1).mean()
    audio = (a_a + sa * student_a - target_a).square().flatten(1).mean(1).mean()
    (video + audio).backward()
    for k, g in grads.items():
        torch.testing.assert_close(trainable[k].grad, g, rtol=1e-5, atol=1e-9)
    with weight_swap.weight_swap_scope():
        with pytest.raises(RuntimeError, match="swapped"):
            weight_swap.assert_no_weight_swap_active("test")
    weight_swap.assert_no_weight_swap_active("test")


def test_weight_swap_mark_is_set_by_both_context_managers_and_cleared_on_error() -> None:
    model = _tiny_model()
    teacher, ema, _ = real_swap_pair(model)
    with torch.no_grad():
        with teacher.active():
            assert weight_swap.weight_swap_active()
        assert not weight_swap.weight_swap_active()
        with ema.swapped_into(model):
            assert weight_swap.weight_swap_active()
        assert not weight_swap.weight_swap_active()
        with pytest.raises(KeyError):
            with ema.swapped_into(model):
                raise KeyError("x")
        assert not weight_swap.weight_swap_active()


def test_the_level_comes_from_the_objective_stream_not_python_random(monkeypatch) -> None:
    _flash_stub(monkeypatch)
    core = install(cd_core(_tiny_model()), [])
    state = random.getstate()
    levels = []
    for seed in (1, 1, 2, 3, 4, 5, 6, 7):
        levels.append(core.forward_losses(_batch(), noise_seed=seed).diagnostics["cd_level"])
    assert random.getstate() == state
    assert levels[0] == levels[1] and len(set(levels)) > 1 and all(0 <= n < 48 for n in levels)
    core.cd = SparkARCausalCDConfig(include_boundary=False)
    drawn = {core.forward_losses(_batch(), noise_seed=s).diagnostics["cd_level"] for s in range(12)}
    assert max(drawn) <= 46


def test_cd_loss_falls_when_the_student_is_fitted(monkeypatch) -> None:
    _flash_stub(monkeypatch)
    torch.manual_seed(0)
    model = _tiny_model()
    core = cd_core(model)
    teacher, ema, trainable = real_swap_pair(model, delta=0.02)
    core.cd_teacher = teacher
    core.cd_target = lambda: ema.swapped_into(model)
    optimizer = torch.optim.Adam(list(trainable.values()), lr=3e-3)
    batch, history = _batch(), []
    for _ in range(20):
        optimizer.zero_grad()
        parts = core.forward_losses(batch, noise_seed=11, cd_level=6)
        parts.total.backward()
        optimizer.step()
        ema.update(model)
        history.append(float(parts.total))
    assert all(map(lambda x: x == x, history))
    assert sum(history[-3:]) / 3 < 0.8 * sum(history[:3]) / 3, history


def test_node_errors_and_self_consistency_are_zero_for_an_exact_flow(monkeypatch) -> None:

    _flash_stub(monkeypatch)
    core = install(cd_core(_tiny_model()), [])

    def exact(draw, video, audio, sv, sa, **kw):
        return (0.3 - video) / sv, (0.3 - audio) / sa

    core.cd_forward = exact
    batch = _batch()
    draw = core.cd_case(batch, noise_seed=4)
    nodes = (0, 12, 24, 36)
    states = core.cd_reference(draw, nodes)
    assert set(states) == {0, 12, 24, 36, 48}
    assert torch.allclose(states[48][0], torch.full_like(states[48][0], 0.3), atol=1e-4)
    errors = core.cd_node_errors(draw, states, nodes)
    assert all(float(v) < 1e-8 and float(a) < 1e-8 for v, a in errors.values())
    pairs = core.cd_consistency_pairs(draw, (0, 12, 24, 36, 47))
    residuals = core.cd_self_consistency(draw, pairs)
    assert set(residuals) == {0, 12, 24, 36, 47}
    assert all(float(v) < 1e-8 and float(a) < 1e-8 for v, a, _, _ in residuals.values())
    assert residuals[47][2] == pytest.approx(float(core.cd_sigma_v[47]))

    def off(draw, video, audio, sv, sa, **kw):
        v, a = exact(draw, video, audio, sv, sa)
        return v + 0.5 * (sv < 0.9), a

    core.cd_forward = off
    assert float(core.cd_node_errors(draw, states, nodes)[36][0]) > 1e-3


def test_cd_diagnostics_reduce_into_four_level_segments() -> None:
    runtime = SparkARTrainingRuntime.__new__(SparkARTrainingRuntime)
    runtime.torch = torch
    runtime.device = torch.device("cpu")
    runtime.dist = SimpleNamespace(is_initialized=lambda: False)
    runtime.core = SimpleNamespace(cd=SparkARCausalCDConfig())
    out = runtime._reduce_cd_diagnostics(
        {"cd_level": 30, "cd_video": 0.2, "cd_audio": 0.1, "cd_dsigma_v": 0.1, "cd_dsigma_a": 0.2, "audio_present": True}
    )
    assert out["cd_samples_24_36"] == 1.0 and out["cd_samples_0_12"] == 0.0
    assert out["cd_video_sum_0_12"] == 0.0 and out["cd_audio_samples_0_12"] == 0.0
    assert out["cd_video_sum_24_36"] == pytest.approx(0.2) and out["cd_video_over_dsigma2_sum_24_36"] == pytest.approx(20.0)
    assert out["cd_audio_samples_24_36"] == 1.0 and out["cd_audio_over_dsigma2_sum_24_36"] == pytest.approx(2.5)
    silent = runtime._reduce_cd_diagnostics(
        {"cd_level": 47, "cd_video": 0.2, "cd_audio": 0.0, "cd_dsigma_v": 0.2, "cd_dsigma_a": 0.06, "audio_present": False}
    )
    assert silent["cd_samples_36_48"] == 1.0 and silent["cd_audio_samples_36_48"] == 0.0 and silent["cd_audio_sum_36_48"] == 0.0
    assert set(out) == set(silent)


def test_cd_diagnostics_survive_gradient_accumulation_across_segments() -> None:
    from sparkstreamer.training.engine import MicrobatchResult, _mean_losses

    runtime = SparkARTrainingRuntime.__new__(SparkARTrainingRuntime)
    runtime.torch = torch
    runtime.device = torch.device("cpu")
    runtime.dist = SimpleNamespace(is_initialized=lambda: False)
    runtime.core = SimpleNamespace(cd=SparkARCausalCDConfig())
    draws = [(3, 0.4, 0.3, True), (30, 0.2, 0.1, True), (30, 0.6, 0.0, False), (47, 0.1, 0.05, True)]
    results = [
        MicrobatchResult(
            identity=None,
            losses=runtime._reduce_cd_diagnostics(
                {"cd_level": level, "cd_video": video, "cd_audio": audio, "cd_dsigma_v": 0.1, "cd_dsigma_a": 0.2, "audio_present": present}
            ),
        )
        for level, video, audio, present in draws
    ]
    step = _mean_losses(results)
    assert step["cd_video_sum_24_36"] / step["cd_samples_24_36"] == pytest.approx((0.2 + 0.6) / 2)
    assert step["cd_audio_sum_24_36"] / step["cd_audio_samples_24_36"] == pytest.approx(0.1)
    assert step["cd_samples_12_24"] == 0.0


def write_manifest(root, profile):
    root.mkdir(parents=True, exist_ok=True)
    (root / "checkpoint-manifest.json").write_text(json.dumps({"contract": {"extras": {"training_profile": profile}}}))


def test_teacher_profile_must_match_the_run(tmp_path) -> None:
    train = {"audio_layout": "chunk_causal", "audio_lag_latents": 12, "audio_window_rule": "time_trim",
             "video_timestep_shift": 12.0, "audio_timestep_shift": 3.0, "keyframe_noise_augmentation": 0.999}
    write_manifest(tmp_path / "ok", dict(train))
    assert_teacher_profile_matches(str(tmp_path / "ok"), train)
    for key, value in (("audio_lag_latents", 8), ("audio_window_rule", "shift"), ("audio_layout", "prefix")):
        write_manifest(tmp_path / key, {**train, key: value})
        with pytest.raises(BackendContractError, match=key):
            assert_teacher_profile_matches(str(tmp_path / key), train)
    with pytest.raises(BackendContractError, match="manifest"):
        assert_teacher_profile_matches(str(tmp_path / "missing"), train)


def test_an_ema_teacher_must_have_left_its_start(tmp_path) -> None:
    torch.save({"decay": 0.999, "num_updates": 413}, tmp_path / "ema.pt")
    with pytest.raises(BackendContractError, match="still holds"):
        assert_ema_source_departed(str(tmp_path), max_residual=0.05)
    torch.save({"decay": 0.98, "num_updates": 413}, tmp_path / "ema.pt")
    assert assert_ema_source_departed(str(tmp_path), max_residual=0.05) < 0.05


def load(name, monkeypatch):
    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", "/shared/run")
    monkeypatch.setenv("SPARKSTREAMER_VALIDATION_ROOT", "/local/validation")
    return _example(name)


@pytest.mark.parametrize("name", CONFIGS)
def test_stage4_examples_validate(name, monkeypatch) -> None:
    config = load(name, monkeypatch)
    assert validate_h3_config(config).stage == "stage1"
    train, validation, ckpt = config["train"], config["validation"], config["checkpoint"]
    assert train["objective"] == "causal_cd" and "flow_matching" not in train
    assert SparkARCausalCDConfig.from_mapping(train["causal_cd"]) == SparkARCausalCDConfig()
    assert train["optimizer"]["learning_rate"] == 3.0e-05 and ckpt["ema"]["decay"] == 0.98
    assert config["model"]["rola"]["dense_chunks"] == 2
    assert ckpt["initialization"]["student"]["weight_source"] == "live"
    assert "<STAGE3_HANDOFF_STEP>" in ckpt["initialization"]["student"]["path"]
    teacher = ckpt["initialization"]["cd_teacher"]
    assert teacher["weight_source"] == "live" and "<STAGE2_HANDOFF_STEP>" in teacher["path"]
    assert validation["num_inference_steps"] == 4 and "eval_sampler" not in validation
    assert validation["cd"]["node_levels"] == [0, 12, 24, 36] and validation["cd"]["pair_levels"] == [0, 12, 24, 36, 47]
    assert validation["loss_noise_levels"] == [0.2, 0.5, 0.8, 0.92, 0.97, 0.99, 0.995]
    assert train["max_steps"] == 412
    assert ckpt["save_every_steps"] == validation["validate_every_steps"] == 103
    assert train["max_steps"] % ckpt["save_every_steps"] == 0
    assert config["runtime"]["output_dir"].endswith("/causal-few-rola-d2-cd")


def mutated(monkeypatch, mutate):
    config = load(CONFIGS[0], monkeypatch)
    mutate(config)
    return config


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda c: c["train"].update(causal_cd={"num_intervals": 50}), "multiple of 4"),
        (lambda c: c["train"]["causal_cd"].update(grid="uniform"), "unknown causal_cd keys"),
        (lambda c: c["train"].update(flow_matching={"time_sampling": "uniform"}), "flow_matching does not apply"),
        (lambda c: c["train"].update(anyflow_av={}), "anyflow_av does not apply"),
        (lambda c: c["train"].update(anyflow_gate=0.25), "anyflow_gate does not apply"),
        (lambda c: c["train"].update(qat={}), "qat"),
        (lambda c: c["model"]["adapter"].update(dropout=0.1), "dropout"),
        (lambda c: c["train"].update(audio_layout="prefix"), "chunk_causal"),
        (lambda c: c["train"].update(stage1_attention="mask"), "stage1_attention=segmented"),
        (lambda c: c["train"].update(video_timestep_shift=5.0), "video_timestep_shift"),
        (lambda c: c["checkpoint"]["initialization"].pop("cd_teacher"), "cd_teacher"),
        (lambda c: c["checkpoint"]["initialization"]["cd_teacher"].update(stage="stage0p5"), "cd_teacher"),
        (lambda c: c["checkpoint"]["initialization"]["cd_teacher"].pop("stage1_attention"), "cd_teacher.stage1_attention"),
        (lambda c: c["checkpoint"]["initialization"].update(critic=dict(c["checkpoint"]["initialization"]["student"])), "unknown roles"),
        (lambda c: c["validation"].pop("cd"), "validation.cd must be a mapping"),
        (lambda c: c["validation"]["cd"].update(node_levels=[5]), "node_levels"),
        (lambda c: c["validation"]["cd"].update(pair_levels=[48]), "pair_levels"),
        (lambda c: c["checkpoint"]["ema"].update(decay=0.99), "decay"),
    ],
)
def test_stage4_config_rejects(mutate, match, monkeypatch) -> None:
    with pytest.raises(ConfigurationError, match=match):
        validate_h3_config(mutated(monkeypatch, mutate))


def test_causal_cd_keys_do_not_leak_into_other_objectives(monkeypatch) -> None:
    config = load("causal-multi-rola-d2-fm.yaml", monkeypatch)
    config["train"]["causal_cd"] = dict(CD)
    with pytest.raises(ConfigurationError, match="requires train.objective=causal_cd"):
        validate_h3_config(config)
    config = load("causal-multi-rola-d2-fm.yaml", monkeypatch)
    config["validation"]["cd"] = {}
    with pytest.raises(ConfigurationError, match="validation.cd requires"):
        validate_h3_config(config)
    config = load("causal-multi-rola-d2-fm.yaml", monkeypatch)
    config["checkpoint"]["initialization"]["cd_teacher"] = dict(config["checkpoint"]["initialization"]["student"])
    with pytest.raises(ConfigurationError, match="unknown roles"):
        validate_h3_config(config)
