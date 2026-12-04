# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0

import copy
from pathlib import Path

import pytest
import torch

from sparkstreamer.backends.minimax_h3 import crossdistill as cd_module
from sparkstreamer.backends.minimax_h3 import sgf_rollout
from sparkstreamer.backends.minimax_h3.config import validate_h3_config
from sparkstreamer.backends.minimax_h3.crossdistill import (
    crossing_timestep,
    h3_pcm_loss,
    pcm_teacher_timesteps,
)
from sparkstreamer.backends.minimax_h3.crossdistill_config import SparkARCrossDistillConfig
from sparkstreamer.backends.minimax_h3.runtime import _checkpoint_contract
from sparkstreamer.backends.minimax_h3.sgf import h3_sgf_schedule
from sparkstreamer.backends.minimax_h3.sgf_rollout import SparkARSGFInputs, h3_relay_update, h3_sgf_rollout
from sparkstreamer.backends.minimax_h3.torch_flow import check_finite, scale_noise
from sparkstreamer.config import load_config
from sparkstreamer.errors import ConfigurationError

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "sparkstreamer" / "configs"
STAGE2_BASE = "causal-few-rola-d2-dmd-cd.yaml"
STAGE2_CONFIGS = [
    "causal-few-rola-d2-dmd-cd.yaml",
    "causal-few-rola-d2-dmd-cd-sgfplus.yaml",
]


@pytest.fixture(autouse=True)
def _run_roots(monkeypatch):
    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", "/shared/run")
    monkeypatch.setenv("SPARKSTREAMER_VALIDATION_ROOT", "/local/validation")


def config(name):
    return load_config(EXAMPLES / name).mutable_copy()


def _sgf_config(four_gpu: bool = False):
    c = config(STAGE2_BASE)
    c["train"].pop("qat", None)
    if four_gpu:
        c["distributed"]["world_size"] = 4
        c["train"]["gradient_accumulation_steps"] = 1
        c["train"]["global_batch_size"] = 1
        c["train"]["fsdp"].update(
            execution_profile="training_cpu_state_v1",
            prefetch=False,
            frozen_base_shard_size=4,
            cpu_offload_roles=["teacher"],
            activation_input_offload_blocks=50,
            activation_input_pin_memory=True,
        )
        c["train"]["optimizer"]["state_device"] = "cpu"
        c["train"]["critic_optimizer"]["state_device"] = "cpu"
        c["checkpoint"]["ema"]["device"] = "cpu"
    return c


def _crossdistill_config(four_gpu: bool = False):
    c = _sgf_config(four_gpu=four_gpu)
    c["train"].pop("audio_dmd", None)
    c["train"]["audio_condition_policy"] = "fixed_noised_silence_per_rollout"
    c["train"]["crossdistill"] = {"crossing_step": 1}
    c["checkpoint"]["initialization"]["pcm_teacher"] = copy.deepcopy(
        c["checkpoint"]["initialization"]["student"]
    )
    if four_gpu:
        c["train"]["fsdp"]["pcm_teacher_placement"] = "shared_base"
    return c


def contract(c):
    return _checkpoint_contract(config=c, encoder_profile={}, silence_profile={}, base_model={})


def inputs():
    zero = torch.zeros(1)
    return SparkARSGFInputs(zero, zero, zero, zero, zero, torch.zeros(1, 51, 4, 4), torch.zeros(1, 51, 3, 3), 2, 2)


def fake_student(calls):

    def forward(student, inputs, noisy, timestep, *, chunk_index=0, cache=None, commit_cache=False, **_):
        if not commit_cache:
            calls.append((chunk_index, float(timestep), noisy.clone()))
        return 0.5 * noisy + 0.1 * (chunk_index + 1)

    return forward


def test_default_settings_are_the_agreed_ones():
    cd = SparkARCrossDistillConfig()
    assert (cd.crossing_step, cd.pcm_weight, cd.dmd_weight) == (1, 10.0, 1.0)
    assert (cd.pcm_start, cd.pcm_teacher_steps, cd.pcm_total_steps, cd.relay) == ("fixed", 1, 48, "deterministic")
    assert cd.sampler() == {"version": "h3-crossdistill.v1", "relay": "deterministic", "relay_steps": 1}


@pytest.mark.parametrize(
    "values",
    [
        {"crossing_step": 0},
        {"crossing_step": 4},
        {"crossing_step": True},
        {"pcm_teacher_steps": 12},
        {"pcm_weight": -1.0},
        {"dmd_weight": 0.0},
        {"pcm_start": "random"},
        {"relay": "stochastic"},
        {"unknown": 1},
    ],
)
def test_invalid_settings_are_rejected(values):
    with pytest.raises(ValueError):
        SparkARCrossDistillConfig.from_mapping(values)


def test_teacher_times_are_uniform_raw_steps_through_the_shift():
    cd = SparkARCrossDistillConfig()
    times = pcm_teacher_timesteps(cd, video_shift=12.0, device="cpu")
    raw = 1 - 1 / 48
    assert times[0] == 0.0
    assert times[1].item() == pytest.approx(1 - 12 * raw / (1 + 11 * raw), abs=1e-6)
    schedule, _ = h3_sgf_schedule(video_shift=12.0)
    assert crossing_timestep(cd, video_shift=12.0, device="cpu") == schedule.timesteps[1]
    assert times[1] < schedule.timesteps[1]


def test_relay_update_recovers_the_input_noise():
    x0, noise = torch.randn(1, 2, 5, 2, 2), torch.randn(1, 2, 5, 2, 2)
    t, nxt = torch.tensor(0.3), torch.tensor(0.6)
    assert torch.allclose(h3_relay_update(scale_noise(x0, noise, t), x0, t, nxt), scale_noise(x0, noise, nxt), atol=1e-6)
    pure = h3_relay_update(noise, x0, torch.tensor(0.0), nxt)
    assert torch.equal(pure, scale_noise(x0, noise, nxt))


def test_relay_makes_the_crossing_state_a_function_of_the_starting_noise(monkeypatch):
    calls = []
    monkeypatch.setattr(sgf_rollout, "h3_student_forward", fake_student(calls))
    noise = torch.randn(1, 2, 50, 2, 2)
    rollout = h3_sgf_rollout(student=None, inputs=inputs(), noise=noise, exit_index=1, relay_steps=1, min_exit_index=1)
    schedule, _ = h3_sgf_schedule(video_shift=12.0)
    for chunk in range(10):
        start, stop = 5 * chunk, 5 * chunk + 5
        x0 = 0.5 * noise[:, :, start:stop] + 0.1 * (chunk + 1)
        expected = scale_noise(x0, noise[:, :, start:stop], schedule.timesteps[1])
        assert torch.allclose(rollout.noisy_at_exit[:, :, start:stop], expected, atol=1e-6)
    assert rollout.initial_noise is noise


def test_native_rollout_keeps_fresh_noise_and_random_number_order(monkeypatch):
    calls = []
    monkeypatch.setattr(sgf_rollout, "h3_student_forward", fake_student(calls))
    noise = torch.randn(1, 2, 50, 2, 2)
    generator = torch.Generator().manual_seed(7)
    rollout = h3_sgf_rollout(student=None, inputs=inputs(), noise=noise, exit_index=1, generator=generator)
    replay = torch.Generator().manual_seed(7)
    schedule, _ = h3_sgf_schedule(video_shift=12.0)
    for chunk in range(10):
        start = 5 * chunk
        fresh = [torch.randn((1, 2, 5, 2, 2), generator=replay) for _ in range(3)]
        x0 = 0.5 * noise[:, :, start : start + 5] + 0.1 * (chunk + 1)
        expected = scale_noise(x0, fresh[0], schedule.timesteps[1])
        assert torch.allclose(rollout.noisy_at_exit[:, :, start : start + 5], expected, atol=1e-6)
    assert rollout.initial_noise is None


def test_exit_is_drawn_from_the_crossing_on(monkeypatch):
    monkeypatch.setattr(sgf_rollout, "h3_student_forward", fake_student([]))
    seen = set()
    for seed in range(40):
        generator = torch.Generator().manual_seed(seed)
        rollout = h3_sgf_rollout(
            student=None, inputs=inputs(), noise=torch.randn(1, 2, 50, 2, 2), generator=generator,
            relay_steps=1, min_exit_index=2,
        )
        seen.add(rollout.exit_index)
    assert seen == {2, 3}
    with pytest.raises(ValueError):
        h3_sgf_rollout(student=None, inputs=inputs(), noise=torch.randn(1, 2, 50, 2, 2), exit_index=0, min_exit_index=1)


class _Rollout:
    def __init__(self, noise):
        self.initial_noise = noise
        self.cache_target = torch.zeros_like(noise)


def patch_velocities(monkeypatch, teacher, student):
    def forward(model, inputs, sample, timestep, *, clean=None, return_velocity=False, **_):
        assert return_velocity and clean is not None
        return (teacher if model == "teacher" else student)(sample, timestep)

    monkeypatch.setattr(cd_module, "h3_student_forward", forward)


def test_straight_flows_have_zero_pcm_loss(monkeypatch):
    direction = torch.randn(1, 2, 50, 2, 2)
    patch_velocities(monkeypatch, lambda x, t: direction, lambda x, t: direction)
    result = h3_pcm_loss(
        student="student", teacher="teacher", inputs=None, rollout=_Rollout(torch.randn(1, 2, 50, 2, 2)),
        config=SparkARCrossDistillConfig(),
    )
    assert result.loss.item() == pytest.approx(0.0, abs=1e-12)


def test_pcm_loss_and_gradient_match_the_closed_form(monkeypatch):
    a = torch.tensor(0.7, requires_grad=True)
    b = 0.4
    patch_velocities(monkeypatch, lambda x, t: b * x, lambda x, t: a * x)
    noise = torch.randn(1, 2, 50, 2, 2, dtype=torch.float64).float()
    cd = SparkARCrossDistillConfig()
    result = h3_pcm_loss(student="student", teacher="teacher", inputs=None, rollout=_Rollout(noise), config=cd)
    t0, tk = pcm_teacher_timesteps(cd, video_shift=12.0, device="cpu")
    star = crossing_timestep(cd, video_shift=12.0, device="cpu")
    with torch.no_grad():
        x_k = noise + (tk - t0) * b * noise
        target = x_k + (star - tk) * a * x_k
    prediction = noise + (star - t0) * a * noise
    expected = 0.5 * (prediction - target)[:, :, :47].square().mean()
    assert result.loss.item() == pytest.approx(expected.item(), rel=1e-6)
    (grad,) = torch.autograd.grad(result.loss, a)
    (expected_grad,) = torch.autograd.grad(expected, a)
    assert grad.item() == pytest.approx(expected_grad.item(), rel=1e-5)
    sizes = [5] * 9 + [2]
    assert sum(value * size for value, size in zip(result.per_chunk, sizes, strict=True)) / 47 == pytest.approx(
        result.loss.item(), rel=1e-6
    )


def test_check_finite_delegates_values_and_label_without_local_check():
    value = object()
    calls = []

    def guard(*values, label):
        calls.append((values, label))

    assert check_finite(value, label="delegated", guard=guard) is None
    assert calls == [((value,), "delegated")]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_check_finite_keeps_local_errors(bad):
    check_finite(torch.tensor(1.0), torch.zeros(2), label="local")
    with pytest.raises(FloatingPointError, match="non-finite local"):
        check_finite(torch.tensor(1.0), torch.tensor(bad), label="local")


def test_pcm_guard_order_precedes_next_forward_and_backward(monkeypatch):
    events = []
    parameter = torch.tensor(0.7, requires_grad=True)

    def velocity(model):
        def forward(sample, timestep):
            events.append((model, torch.is_grad_enabled()))
            return parameter * sample if model == "student" else 0.4 * sample
        return forward

    patch_velocities(monkeypatch, velocity("teacher"), velocity("student"))

    def guard(*values, label):
        events.append((label, torch.is_grad_enabled()))
        check_finite(*values, label=label)

    result = h3_pcm_loss(
        student="student", teacher="teacher", inputs=None,
        rollout=_Rollout(torch.ones(1, 2, 50, 2, 2)),
        config=SparkARCrossDistillConfig(pcm_teacher_steps=2), finite_guard=guard,
    )
    assert events == [
        ("teacher", False), ("H3 PCM teacher Euler step=0", False),
        ("teacher", False), ("H3 PCM teacher Euler step=1", False),
        ("student", False), ("H3 PCM student target", False),
        ("student", True), ("H3 PCM prediction or target", True), ("H3 PCM loss", True),
    ]
    assert parameter.grad is None
    result.loss.backward()
    assert torch.isfinite(parameter.grad)


@pytest.mark.parametrize(
    "label,forwards",
    [
        ("H3 PCM teacher Euler step=0", [("teacher", False)]),
        ("H3 PCM teacher Euler step=1", [("teacher", False)] * 2),
        ("H3 PCM student target", [("teacher", False)] * 2 + [("student", False)]),
        ("H3 PCM prediction or target", [("teacher", False)] * 2 + [("student", False), ("student", True)]),
        ("H3 PCM loss", [("teacher", False)] * 2 + [("student", False), ("student", True)]),
    ],
)
def test_pcm_guard_abort_stops_next_forward_or_backward(monkeypatch, label, forwards):
    calls = []
    parameter = torch.tensor(0.7, requires_grad=True)

    def velocity(model):
        def forward(sample, timestep):
            calls.append((model, torch.is_grad_enabled()))
            return parameter * sample
        return forward

    patch_velocities(monkeypatch, velocity("teacher"), velocity("student"))

    def guard(*values, label):
        check_finite(*values, label=label)
        if label == fail_label:
            raise RuntimeError("peer non-finite")

    fail_label = label
    with pytest.raises(RuntimeError, match="peer non-finite"):
        h3_pcm_loss(
            student="student", teacher="teacher", inputs=None,
            rollout=_Rollout(torch.ones(1, 2, 50, 2, 2)),
            config=SparkARCrossDistillConfig(pcm_teacher_steps=2), finite_guard=guard,
        )
    assert calls == forwards
    assert parameter.grad is None


@pytest.mark.parametrize("failure", ["teacher", "target", "prediction", "loss"])
def test_pcm_local_nonfinite_aborts_at_the_earliest_safe_boundary(monkeypatch, failure):
    calls = []

    def velocity(model):
        def forward(sample, timestep):
            grad = torch.is_grad_enabled()
            calls.append((model, grad))
            bad = model == "teacher" if failure == "teacher" else model == "student" and (grad == (failure != "target"))
            value = 1e30 if failure == "loss" else float("nan")
            return torch.full_like(sample, value if bad else 0.0)
        return forward

    patch_velocities(monkeypatch, velocity("teacher"), velocity("student"))
    with pytest.raises(FloatingPointError, match="H3 PCM"):
        h3_pcm_loss(
            student="student", teacher="teacher", inputs=None,
            rollout=_Rollout(torch.ones(1, 2, 50, 2, 2)), config=SparkARCrossDistillConfig(),
        )
    expected = [("teacher", False)]
    if failure != "teacher":
        expected.append(("student", False))
    if failure in ("prediction", "loss"):
        expected.append(("student", True))
    assert calls == expected


def test_sgf_core_guard_is_per_call_and_preserves_rng(monkeypatch):
    from sparkstreamer.backends.minimax_h3.stage2 import SparkARSGFCore

    calls = []
    monkeypatch.setattr(sgf_rollout, "h3_student_forward", fake_student(calls))
    core = SparkARSGFCore(None, None, "cpu")
    checks = []

    def guard(*values, label):
        assert not torch.is_grad_enabled()
        checks.append(label)
        check_finite(*values, label=label)

    rollout = core.rollout(inputs(), generator=torch.Generator().manual_seed(7), exit_index=1, finite_guard=guard)
    assert len(checks) == 80
    assert checks[:8] == [
        "H3 SGF chunk=0, denoise=0", "H3 SGF chunk=0, next input=1",
        "H3 SGF chunk=0, denoise=1", "H3 SGF chunk=0, next input=2",
        "H3 SGF chunk=0, denoise=2", "H3 SGF chunk=0, next input=3",
        "H3 SGF chunk=0, denoise=3", "H3 SGF chunk=0, commit",
    ]
    local = core.rollout(inputs(), generator=torch.Generator().manual_seed(7), exit_index=1)
    assert len(checks) == 80
    assert torch.equal(local.cache_target, rollout.cache_target)
    assert torch.equal(local.noisy_at_exit, rollout.noisy_at_exit)


@pytest.mark.parametrize("guarded", [False, True])
@pytest.mark.parametrize("failure", ["denoise", "next input", "commit"])
def test_sgf_nonfinite_stops_before_the_following_forward(monkeypatch, guarded, failure):
    calls, caches = [], []

    def forward(student, inputs, noisy, timestep, *, cache, commit_cache=False, **_):
        calls.append(commit_cache)
        caches.append(cache)
        bad = (commit_cache if failure == "commit" else not commit_cache) and failure != "next input"
        return torch.full_like(noisy, float("nan") if bad else 1.0)

    monkeypatch.setattr(sgf_rollout, "h3_student_forward", forward)
    if failure == "next input":
        monkeypatch.setattr(sgf_rollout, "h3_relay_update", lambda *args: torch.full_like(args[0], float("inf")))

    def guard(*values, label):
        check_finite(*values, label=label)

    with pytest.raises(FloatingPointError, match="H3 SGF"):
        h3_sgf_rollout(
            student=None, inputs=inputs(), noise=torch.ones(1, 2, 50, 2, 2),
            exit_index=1, relay_steps=1, finite_guard=guard if guarded else None,
        )
    assert calls == ([False] * 4 + [True] if failure == "commit" else [False])
    assert all(not cache.layers for cache in caches)


def test_sgf_guard_can_abort_on_a_peer_failure_before_next_forward(monkeypatch):
    calls = []
    monkeypatch.setattr(sgf_rollout, "h3_student_forward", fake_student(calls))

    def guard(*values, label):
        check_finite(*values, label=label)
        raise RuntimeError("peer non-finite")

    with pytest.raises(RuntimeError, match="peer non-finite"):
        h3_sgf_rollout(
            student=None, inputs=inputs(), noise=torch.ones(1, 2, 50, 2, 2), exit_index=1, finite_guard=guard,
        )
    assert len(calls) == 1


@pytest.mark.parametrize("objective", ["sgf", "crossdistill"])
@pytest.mark.parametrize("four_gpu", [False, True])
def test_deliverable_configs_validate(objective, four_gpu):
    c = _crossdistill_config(four_gpu=four_gpu) if objective == "crossdistill" else _sgf_config(four_gpu=four_gpu)
    assert validate_h3_config(c).stage == "stage2"
    extras = contract(c).extras
    assert extras["rola"]["config"]["topk_ratio"] == 0.1
    if objective == "crossdistill":
        assert extras["stage2_sampler"] == SparkARCrossDistillConfig().sampler()
    else:
        assert "stage2_sampler" not in extras and "crossdistill" not in extras


def test_released_stage2_contract_has_no_crossdistill_fields():
    extras = contract(config(STAGE2_BASE)).extras
    assert "stage2_sampler" not in extras and "crossdistill" not in extras


def edit(c, path, value):
    target = c
    for key in path.split(".")[:-1]:
        target = target[key]
    if value is KeyError:
        del target[path.split(".")[-1]]
    else:
        target[path.split(".")[-1]] = value
    return c


@pytest.mark.parametrize(
    "path,value",
    [
        ("checkpoint.initialization.pcm_teacher", KeyError),
        ("checkpoint.initialization.pcm_teacher.stage", "stage0p5"),
        ("checkpoint.initialization.teacher.weight_source", "live"),
        ("checkpoint.initialization.critic.weight_source", "live"),
        ("checkpoint.initialization.teacher.stage1_attention", "segmented"),
        ("checkpoint.initialization.student.stage1_attention", "sparse"),
        ("train.crossdistill.crossing_step", 0),
        ("train.crossdistill", [1]),
    ],
)
def test_crossdistill_config_errors(path, value):
    c = edit(_crossdistill_config(four_gpu=True), path, value)
    with pytest.raises(ConfigurationError):
        validate_h3_config(c)


def test_crossdistill_only_fields_need_crossdistill():
    sgf = _sgf_config(four_gpu=True)
    with_teacher = copy.deepcopy(sgf)
    with_teacher["checkpoint"]["initialization"]["pcm_teacher"] = copy.deepcopy(
        sgf["checkpoint"]["initialization"]["student"]
    )
    offload = edit(copy.deepcopy(sgf), "train.fsdp.cpu_offload_roles", ["teacher", "pcm_teacher"])
    placement = edit(copy.deepcopy(sgf), "train.fsdp.pcm_teacher_placement", "shared_base")
    for c in (with_teacher, offload, placement):
        with pytest.raises(ConfigurationError):
            validate_h3_config(c)
    stage1 = config("causal-multi-rola-d2-fm.yaml")
    stage1["train"]["crossdistill"] = {}
    with pytest.raises(ConfigurationError):
        validate_h3_config(stage1)


def test_four_gpu_crossdistill_shares_the_student_base_and_large_cluster_does_not():
    a100 = _crossdistill_config(four_gpu=True)
    large = _crossdistill_config(four_gpu=False)
    assert a100["train"]["fsdp"]["pcm_teacher_placement"] == "shared_base"
    assert "pcm_teacher" not in a100["train"]["fsdp"]["cpu_offload_roles"]
    assert "pcm_teacher_placement" not in large["train"]["fsdp"]
    for path, value in (
        ("train.fsdp.pcm_teacher_placement", "elsewhere"),
        ("train.fsdp.cpu_offload_roles", ["teacher", "pcm_teacher"]),
    ):
        with pytest.raises(ConfigurationError):
            validate_h3_config(edit(copy.deepcopy(a100), path, value))


class _LoRA:
    def __init__(self):
        self.parameter_by_key = {
            "a.lora_A.weight": torch.nn.Parameter(torch.full((2, 3), 1.0)),
            "a.lora_B.weight": torch.nn.Parameter(torch.full((3, 2), 2.0)),
            "blocks.0.attn.rola.gate_bias": torch.nn.Parameter(torch.full((2,), 5.0)),
        }
        self.rola_keys = ("blocks.0.attn.rola.gate_bias",)
        self.rank = 384


def test_shared_base_teacher_swaps_lora_values_only_under_no_grad(monkeypatch):
    from sparkstreamer.backends.minimax_h3 import weights

    def fake_load(spec, lora):
        assert set(lora.parameter_by_key) == {"a.lora_A.weight", "a.lora_B.weight"} and lora.rola_keys == ()
        for value in lora.parameter_by_key.values():
            value.fill_(-7.0)
        return "stage1:ema:step=1"

    monkeypatch.setattr(weights, "load_initial_weights", fake_load)
    lora = _LoRA()
    student = {key: value for key, value in lora.parameter_by_key.items()}
    teacher = cd_module.SparkARSharedBasePCMTeacher(lora, {"path": "x"})
    assert teacher.identity == "stage1:ema:step=1"
    with pytest.raises(RuntimeError):
        with teacher.active():
            pass
    with torch.no_grad():
        with teacher.active():
            assert all((lora.parameter_by_key[k] == -7.0).all() for k in ("a.lora_A.weight", "a.lora_B.weight"))
            assert (lora.parameter_by_key["blocks.0.attn.rola.gate_bias"] == 5.0).all()
    assert all(lora.parameter_by_key[k] is student[k] for k in student)
    assert all(value.device.type == "cpu" for value in teacher.snapshot.values())
    assert (lora.parameter_by_key["a.lora_A.weight"] == 1.0).all() and (lora.parameter_by_key["a.lora_B.weight"] == 2.0).all()
    grad = torch.full((2, 3), 3.0)
    lora.parameter_by_key["a.lora_A.weight"].grad = grad
    with torch.no_grad():
        with teacher.active():
            pass
    assert lora.parameter_by_key["a.lora_A.weight"].grad is grad and (grad == 3.0).all()


def test_shared_base_pcm_teacher_binds_actual_same_step_weights(tmp_path):
    from sparkstreamer.checkpoint import CheckpointTransaction
    from sparkstreamer.backends.minimax_h3.weights import load_initial_weights

    lora = _LoRA()
    before = {key: value.detach().clone() for key, value in lora.parameter_by_key.items()}
    stage1_cfg = config("causal-multi-dense-fm.yaml")
    stage1_cfg["train"]["stage1_attention"] = "mask"
    stage1_cfg["train"]["audio_layout"] = "prefix"
    source_contract = _checkpoint_contract(
        config=stage1_cfg,
        encoder_profile={"pixel_frames": 158, "height": 768, "width": 1344},
        silence_profile={}, base_model={},
    )
    identities = []
    for index in (1, 2):
        root = tmp_path / f"teacher-{index}"
        values = {key: torch.full_like(value, index) for key, value in before.items() if key not in lora.rola_keys}
        with CheckpointTransaction(root) as transaction:
            torch.save({"schema": "sparkstreamer.minimax-h3-ema.v1", "shadow": values}, transaction.path / "ema.pt")
            transaction.commit(step=7000, contract=source_contract, required_components=("ema.pt",), metadata={})
        spec = {"path": str(root), "stage": "stage1", "weight_source": "ema"}
        teacher = cd_module.SparkARSharedBasePCMTeacher(lora, spec)
        separate = _LoRA()
        assert load_initial_weights(spec, separate) == teacher.identity
        assert int(teacher.identity.rsplit("step=", 1)[1]) == 7000
        identities.append(teacher.identity)
        with torch.no_grad(), teacher.active():
            for key in values:
                assert torch.equal(lora.parameter_by_key[key], values[key])
        for key, value in before.items():
            assert torch.equal(lora.parameter_by_key[key], value)
    assert identities[0] != identities[1]


def test_pcm_teacher_scope_wraps_only_the_teacher_forward(monkeypatch):
    entered = []

    def forward(model, inputs, sample, timestep, *, clean=None, return_velocity=False, use_rola=True, **_):
        entered.append((model, use_rola, bool(scope_state)))
        return torch.zeros_like(sample)

    scope_state = []

    class Scope:
        def __enter__(self):
            scope_state.append(1)

        def __exit__(self, *exc):
            scope_state.pop()

    monkeypatch.setattr(cd_module, "h3_student_forward", forward)
    h3_pcm_loss(
        student="student", teacher="student", inputs=None, rollout=_Rollout(torch.randn(1, 2, 50, 2, 2)),
        config=SparkARCrossDistillConfig(), teacher_scope=Scope, teacher_use_rola=False,
    )
    assert entered == [("student", False, True), ("student", True, False), ("student", True, False)]

    entered.clear()

    def abort_guard(*values, label):
        assert not scope_state
        check_finite(*values, label=label)
        raise RuntimeError("peer non-finite")

    with pytest.raises(RuntimeError, match="peer non-finite"):
        h3_pcm_loss(
            student="student", teacher="student", inputs=None, rollout=_Rollout(torch.randn(1, 2, 50, 2, 2)),
            config=SparkARCrossDistillConfig(), teacher_scope=Scope, teacher_use_rola=False, finite_guard=abort_guard,
        )
    assert entered == [("student", False, True)] and not scope_state


@pytest.mark.parametrize("name", STAGE2_CONFIGS)
def test_stage2_may_accumulate_gradients(name):
    c = config(name)
    accumulation = c["train"]["gradient_accumulation_steps"]
    world, sp = c["distributed"]["world_size"], c["distributed"]["sequence_parallel_size"]
    assert c["train"]["global_batch_size"] == world // sp * accumulation
    bad = copy.deepcopy(c)
    bad["train"]["global_batch_size"] += 1
    with pytest.raises(ConfigurationError):
        validate_h3_config(bad)


@pytest.mark.parametrize(
    ("infer_name", "train_name"),
    [
        ("infer-causal-few-rola-d2-dmd-cd-158f-sp4.yaml", "causal-few-rola-d2-dmd-cd.yaml"),
        (
            "infer-causal-few-rola-d2-dmd-cd-sgfplus-158f-sp4.yaml",
            "causal-few-rola-d2-dmd-cd-sgfplus.yaml",
        ),
    ],
)
def test_inference_examples_sample_like_their_training_configs(infer_name, train_name):
    infer = config(infer_name)
    train = config(train_name)
    assert validate_h3_config(infer).stage == "stage2"
    assert infer["model"]["rola"] == train["model"]["rola"]
    assert infer["train"].get("crossdistill") == train["train"].get("crossdistill")
