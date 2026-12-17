# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from sparkstreamer.backends.minimax_h3.audio_dmd import (
    H3_SCORE_AUDIO_LATENTS,
    SparkARAudioDMDConfig,
    checkpoint_hears_audio,
    pack_score_audio,
)
from sparkstreamer.backends.minimax_h3.config import validate_h3_config
from sparkstreamer.backends.minimax_h3.runtime import _checkpoint_contract
from sparkstreamer.backends.minimax_h3.stage2_av import SparkARSGFAVCore
from sparkstreamer.backends.minimax_h3.stage2_runtime import SparkARSGFTrainingRuntime
from sparkstreamer.backends.minimax_h3.torch_flow import predict_clean_sample, scale_noise
from sparkstreamer.config import load_config
from sparkstreamer.errors import ConfigurationError

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "sparkstreamer" / "configs"
DMD = "causal-few-rola-d2-dmd-cd.yaml"


@pytest.fixture(autouse=True)
def _run_roots(tmp_path, monkeypatch):
    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", str(tmp_path / "run"))
    monkeypatch.setenv("SPARKSTREAMER_VALIDATION_ROOT", str(tmp_path / "validation"))


def example(name):
    return load_config(EXAMPLES / name).mutable_copy()


def contract(c):
    return _checkpoint_contract(config=c, encoder_profile={}, silence_profile={}, base_model={})


@pytest.mark.parametrize(
    "values",
    [
        {},
        {"weight": -0.1},
        {"weight": float("nan")},
        {"weight": True},
        {"weight": 0.1, "critic_weight": -1.0},
        {"weight": 0.1, "independent_score_fraction": 1.5},
        {"weight": 0.1, "require_audio_teacher": "yes"},
        {"weight": 0.1, "cfg": 5.0},
    ],
)
def test_invalid_settings_are_rejected(values):
    with pytest.raises(ValueError):
        SparkARAudioDMDConfig.from_mapping(values)


def test_dmd_config_sets_audio_dmd_and_stage0p5_scorers():
    dmd = example(DMD)
    assert validate_h3_config(dmd).stage == "stage2"
    assert dmd["train"]["audio_dmd"] == {"weight": 0.2, "critic_weight": 1.0, "independent_score_fraction": 0.0}
    assert dmd["train"]["audio_condition_policy"] == "student_audio_per_rollout"
    roles = dmd["checkpoint"]["initialization"]
    assert set(roles) == {"student", "teacher", "critic"}
    assert roles["teacher"] == roles["critic"]
    assert roles["teacher"]["path"].endswith("stage0p5-av/checkpoint_model_<STAGE1_HANDOFF_STEP>")


def test_dmd_contract_is_native_sgf_and_records_the_audio_objective():
    extras = contract(example(DMD)).extras
    assert "stage2_sampler" not in extras and "crossdistill" not in extras
    assert extras["training_profile"]["audio_dmd"]["weight"] == 0.2


def test_inference_example_matches_the_training_objective():
    infer, train = example("infer-causal-few-rola-d2-dmd-cd-158f-sp4.yaml"), example(DMD)
    assert validate_h3_config(infer).stage == "stage2"
    for key in ("audio_dmd", "audio_condition_policy", "audio_layout", "audio_lag_latents", "audio_window_rule"):
        assert infer["train"][key] == train["train"][key]
    assert "crossdistill" not in infer["train"]


@pytest.mark.parametrize(
    "edit,match",
    [
        (lambda c: c["train"].update(audio_condition_policy="fixed_noised_silence_per_rollout"), "audio_condition_policy"),
        (lambda c: c["train"].pop("audio_dmd"), "audio_condition_policy"),
        (lambda c: c["train"]["audio_dmd"].update(weight=-1.0), "weight"),
        (lambda c: c["train"]["audio_dmd"].pop("weight"), "weight"),
    ],
)
def test_policy_and_block_go_together(edit, match):
    c = example(DMD)
    edit(c)
    with pytest.raises(ConfigurationError, match=match):
        validate_h3_config(c)


def test_audio_dmd_needs_stage2_with_chunk_causal_audio():
    stage1 = example("causal-multi-rola-d2-fm.yaml")
    stage1["train"]["audio_dmd"] = {"weight": 0.1}
    with pytest.raises(ConfigurationError, match="Stage2-only"):
        validate_h3_config(stage1)
    released = example(DMD)
    released["train"]["audio_layout"] = "prefix"
    for key in ("audio_lag_latents", "audio_tail", "audio_window_rule", "qat"):
        released["train"].pop(key, None)
    released["validation"]["generate_audio"] = False
    released["train"]["audio_dmd"] = {"weight": 0.1}
    released["train"]["audio_condition_policy"] = "student_audio_per_rollout"
    with pytest.raises(ConfigurationError, match="chunk_causal"):
        validate_h3_config(released)


def test_released_and_crossdistill_configs_keep_silence_scoring():
    video_only = example(DMD)
    video_only["train"]["audio_layout"] = "prefix"
    for key in ("audio_lag_latents", "audio_tail", "audio_window_rule", "audio_dmd", "qat"):
        video_only["train"].pop(key, None)
    video_only["train"]["audio_condition_policy"] = "fixed_noised_silence_per_rollout"
    video_only["data"]["preencode_version"] = "h3.158f.v1"
    video_only["data"]["silent_v1_rows"] = False
    video_only["validation"]["generate_audio"] = False

    crossdistill = example(DMD)
    crossdistill["train"].pop("audio_dmd", None)
    crossdistill["train"].pop("qat", None)
    crossdistill["train"]["audio_condition_policy"] = "fixed_noised_silence_per_rollout"
    crossdistill["train"]["crossdistill"] = {}
    crossdistill["train"]["audio_pcm_weight"] = 1.0
    crossdistill["checkpoint"]["initialization"]["pcm_teacher"] = copy.deepcopy(
        crossdistill["checkpoint"]["initialization"]["student"]
    )

    for c in (crossdistill, video_only):
        validate_h3_config(c)
        assert c["train"]["audio_condition_policy"] == "fixed_noised_silence_per_rollout"
        assert "audio_dmd" not in contract(c).extras["training_profile"]


def test_scored_audio_rows_are_packed_like_silence_and_stage0p5_training():
    audio = torch.randn(1, 2, 32, 271)
    rows = pack_score_audio(audio)
    assert rows.shape == (1, 2 * H3_SCORE_AUDIO_LATENTS, 32)
    clip = audio[0, ..., :H3_SCORE_AUDIO_LATENTS]
    core = SparkARSGFAVCore(None, clip, torch.device("cpu"), lag_latents=12, audio_window_rule="time_trim")
    assert torch.equal(rows, core.audio_rows())
    assert torch.equal(rows, clip.permute(0, 2, 1).reshape(1, -1, 32))
    with pytest.raises(ValueError):
        pack_score_audio(audio[..., :200])


def _manifest(tmp_path, profile):
    root = tmp_path / "ckpt"
    root.mkdir()
    extras = {} if profile is None else {"audio_profile": profile}
    (root / "checkpoint-manifest.json").write_text(json.dumps({"contract": {"extras": extras}}))
    return str(root)


@pytest.mark.parametrize(
    "profile,hears",
    [
        ({"audio_loss_weight": 1.0, "audio_condition": "data"}, True),
        ({"audio_loss_weight": 0.0, "audio_condition": "data"}, False),
        ({"audio_loss_weight": 1.0, "audio_condition": "silence"}, False),
        (None, False),
    ],
)
def test_audio_teacher_is_read_from_the_training_contract(tmp_path, profile, hears):
    assert checkpoint_hears_audio(_manifest(tmp_path, profile)) is hears


def test_released_peft_sidecar_does_not_hear_audio(tmp_path):
    (tmp_path / "model.pt").write_bytes(b"")
    assert not checkpoint_hears_audio(str(tmp_path))


def _core():
    silence = torch.randn(2, 32, H3_SCORE_AUDIO_LATENTS)
    return SparkARSGFAVCore(None, silence, torch.device("cpu"), lag_latents=12, audio_window_rule="time_trim")


def test_student_audio_scoring_keeps_the_released_draws():
    core = _core()
    clean, audio = torch.randn(1, 24, 47, 2, 2), torch.randn(1, 2, 32, 271)
    torch.manual_seed(7)
    noisy, noise, vt, silence_noised, at = core.score_inputs(clean)
    torch.manual_seed(7)
    score = core.score_inputs_av(clean, audio)
    assert torch.equal(score.noisy, noisy) and torch.equal(score.noise, noise)
    assert torch.equal(score.video_time, vt) and torch.equal(score.audio_time, at)
    assert torch.allclose(scale_noise(core.audio_rows(), score.audio_noise, at), silence_noised)
    assert torch.equal(score.audio_clean, pack_score_audio(audio))
    assert torch.equal(score.audio, scale_noise(score.audio_clean, score.audio_noise, at))


def test_independent_fraction_gives_audio_its_own_level():
    core = _core()
    clean, audio = torch.randn(1, 24, 47, 2, 2), torch.randn(1, 2, 32, 271)
    from sparkstreamer.backends.minimax_h3.torch_flow import shift_sigma

    torch.manual_seed(3)
    raw = torch.randint(0, 1000, ()).float() / 1000.0
    torch.manual_seed(3)
    paired = core.score_inputs_av(clean, audio, independent_fraction=0.0)
    torch.manual_seed(3)
    own = core.score_inputs_av(clean, audio, independent_fraction=1.0)
    assert torch.equal(own.video_time, paired.video_time)
    assert torch.allclose(1.0 - paired.video_time, shift_sigma(raw, 12.0).clamp(0.02, 0.98))
    assert torch.allclose(1.0 - paired.audio_time, shift_sigma(raw, 3.0).clamp(0.02, 0.98))
    torch.manual_seed(3)
    torch.randint(0, 1000, ())
    torch.rand(())
    raw_audio = torch.randint(0, 1000, ()).float() / 1000.0
    assert torch.allclose(1.0 - own.audio_time, shift_sigma(raw_audio, 3.0).clamp(0.02, 0.98))


class _Scorer:

    def __init__(self, offset):
        self.offset = torch.nn.Parameter(torch.tensor(float(offset)))


def _runtime(*, critic_offset, weight=0.5, critic_weight=2.0):
    core = _core()
    student = torch.nn.Parameter(torch.ones(()))

    def score_forward(model, inputs, noisy, vt, audio, at, *, return_audio=False):
        video = 0.3 * noisy + model.offset
        audio_v = -0.2 * audio + 2 * model.offset
        return (video, audio_v) if return_audio else video

    def replay_av(model, inputs, rollout):
        return student * rollout["video"], student * rollout["audio"]

    core.score_forward = score_forward
    core.replay_av = replay_av
    core.prepare_inputs = lambda batch: SimpleNamespace()
    rt = SparkARSGFTrainingRuntime.__new__(SparkARSGFTrainingRuntime)
    rt.torch, rt.core, rt.crossdistill = torch, core, None
    rt.length_extrap = None
    rt._extrap_draws = {}
    rt.audio_dmd = SparkARAudioDMDConfig(weight=weight, critic_weight=critic_weight)
    rt.teacher = _Scorer(0.0)
    rt.extra_roles = {"critic": {"model": _Scorer(critic_offset)}}
    rt.model = None
    rt.train_cfg = {}
    rt._next_batch_collective = lambda: None
    rt._rollout = lambda inputs: {"video": torch.randn(1, 24, 50, 2, 2), "audio": torch.randn(1, 2, 32, 271)}
    rt._phase = lambda name: None
    rt._check_finite = lambda *values, label: None
    return rt, student


def test_identical_teacher_and_critic_give_zero_joint_gradients():
    rt, student = _runtime(critic_offset=0.0)
    torch.manual_seed(0)
    result = rt._student_microbatch(1, "")
    assert result["loss_student"] == 0.0
    assert result["loss_student_video"] == 0.0 and result["loss_student_audio"] == 0.0
    assert result["dmd_video_gap"] == 0.0 and result["dmd_audio_gap"] == 0.0
    assert student.grad is None or float(student.grad) == 0.0


def test_student_loss_is_video_plus_weighted_audio_with_per_modality_normalizers():
    rt, student = _runtime(critic_offset=0.1, weight=0.5)
    torch.manual_seed(0)
    result = rt._student_microbatch(1, "")
    assert result["loss_student"] == pytest.approx(
        result["loss_student_video"] + 0.5 * result["loss_student_audio"], rel=1e-6
    )
    for name in ("video", "audio"):
        ratio = result[f"dmd_{name}_gap"] / result[f"dmd_{name}_normalizer"]
        assert result[f"loss_student_{name}"] == pytest.approx(0.5 * ratio**2, rel=1e-4)
    assert student.grad is not None and float(student.grad) != 0.0


def test_audio_weight_zero_leaves_only_the_video_term():
    rt, student = _runtime(critic_offset=0.1, weight=0.0)
    torch.manual_seed(0)
    result = rt._student_microbatch(1, "")
    assert result["loss_student"] == pytest.approx(result["loss_student_video"])
    assert result["loss_student_audio"] > 0


def test_critic_fits_video_and_weighted_audio():
    rt, _ = _runtime(critic_offset=0.1, critic_weight=2.0)
    critic = rt.extra_roles["critic"]["model"]
    torch.manual_seed(0)
    result = rt._critic_microbatch(1, "")
    assert result["loss_critic"] == pytest.approx(
        result["loss_critic_video"] + 2.0 * result["loss_critic_audio"], rel=1e-6
    )
    assert result["loss_critic_audio"] > 0 and critic.offset.grad is not None
    assert rt.teacher.offset.grad is None


def test_audio_teacher_check_refuses_silence_trained_scorers(tmp_path):
    from sparkstreamer.backends.minimax_h3.audio_dmd import audio_dmd_config

    silent = _manifest(tmp_path, {"audio_loss_weight": 0.0, "audio_condition": "data"})
    cfg = audio_dmd_config({"audio_dmd": {"weight": 0.1}})
    assert cfg.require_audio_teacher and not checkpoint_hears_audio(silent)
    smoke = audio_dmd_config({"audio_dmd": {"weight": 0.1, "require_audio_teacher": False}})
    assert not smoke.require_audio_teacher


def test_scored_x0_uses_the_audio_time():
    noisy = torch.randn(1, 526, 32)
    velocity = torch.randn(1, 526, 32)
    t = torch.tensor(0.4)
    assert torch.allclose(predict_clean_sample(noisy, velocity, t), noisy + 0.6 * velocity)


def test_gradient_probe_reports_both_terms_and_leaves_the_update_unchanged(monkeypatch):
    rt, student = _runtime(critic_offset=0.1, weight=0.5)
    rt.lora = SimpleNamespace(parameters=(student,))
    torch.manual_seed(0)
    plain = rt._student_microbatch(1, "")
    update = student.grad.clone()
    student.grad = None
    monkeypatch.setenv("SPARKSTREAMER_H3_AUDIO_DMD_PROBE", "1")
    torch.manual_seed(0)
    probed = rt._student_microbatch(1, "")
    assert torch.equal(student.grad, update)
    assert probed["loss_student"] == plain["loss_student"]
    video, audio, cosine = probed["probe_grad_norm_video"], probed["probe_grad_norm_audio"], probed["probe_grad_cosine"]
    assert abs(cosine) == pytest.approx(1.0)
    assert probed["probe_grad_ratio_audio_video"] == pytest.approx(audio / video)
    assert abs(float(update)) == pytest.approx(abs(video + cosine * 0.5 * audio), rel=1e-5)


def test_length_extrapolation_student_step_reaches_both_modalities(monkeypatch):
    from sparkstreamer.backends.minimax_h3 import length_extrapolation as le

    rt, _ = _runtime(critic_offset=0.1)
    video_scale, audio_scale = torch.nn.Parameter(torch.ones(())), torch.nn.Parameter(torch.ones(()))
    rt.length_extrap = le.LengthExtrapolation.from_mapping({"lengths": [55], "probs": [1]})
    rt._global_step = 5
    seen = {}
    monkeypatch.setattr(le, "prepare_long_inputs", lambda core, inputs, n: SimpleNamespace(num_chunks=n // 5))
    monkeypatch.setattr(
        le,
        "long_rollout_av",
        lambda core, inputs, n, **kwargs: {"video": torch.randn(1, 24, n, 2, 2), "audio": torch.randn(1, 2, 32, 300)},
    )
    monkeypatch.setattr(
        le, "long_replay_av", lambda model, inputs, rollout: (video_scale * rollout["video"], audio_scale * rollout["audio"])
    )

    def windowed(*, output, audio, **kwargs):
        seen["latents"] = output.shape[2]
        covered = 280
        return torch.full_like(output[:, :, :-3], 0.5), torch.full((1, 2 * covered, 32), 0.5), covered, {}

    monkeypatch.setattr(le, "windowed_dmd_gradients", windowed)
    result = rt._student_microbatch(1, "")
    assert seen["latents"] == 55
    assert result["loss_student_video"] > 0 and result["loss_student_audio"] > 0
    assert video_scale.grad is not None and float(video_scale.grad) != 0.0
    assert audio_scale.grad is not None and float(audio_scale.grad) != 0.0
