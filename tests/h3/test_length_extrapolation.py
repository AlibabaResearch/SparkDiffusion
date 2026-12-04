# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from types import SimpleNamespace

import pytest
import torch

from sparkstreamer.backends.minimax_h3 import length_extrapolation as le
from sparkstreamer.backends.minimax_h3.audio_dmd import pack_score_audio
from sparkstreamer.backends.minimax_h3.av_layout import audio_latents_for_chunks, audio_window_start
from sparkstreamer.backends.minimax_h3.geometry import temporal_position_grid
from sparkstreamer.backends.minimax_h3.layout import build_stage0p5_layout, patchify_video
from sparkstreamer.backends.minimax_h3.sgf_rollout_av import SparkARSGFInputsAV, SparkARSGFRolloutAV, av_plan


def _config(**overrides):
    raw = {"lengths": [50, 75, 145], "probs": [1, 2, 1], "seed": 7}
    raw.update(overrides)
    return le.LengthExtrapolation.from_mapping(raw)


def test_absent_or_disabled_block_is_the_released_recipe():
    assert le.length_extrapolation_config({}) is None
    assert le.length_extrapolation_config({"qat": {}}) is None
    assert le.length_extrapolation_config({"length_extrapolation": {"enabled": False}}) is None
    assert le.length_extrapolation_config({"length_extrapolation": {}}) is not None


def test_config_validates_and_normalizes():
    cfg = _config()
    assert cfg.lengths == (50, 75, 145)
    assert cfg.probs == (0.25, 0.5, 0.25)
    assert cfg.score_stride == 45
    assert le.LengthExtrapolation.from_mapping(cfg.as_dict()) == cfg
    for bad in (
        {"lengths": [45]},
        {"lengths": [55]},
        {"lengths": [205]},
        {"lengths": [50], "probs": [1, 2]},
        {"lengths": [50], "probs": [0]},
        {"score_stride": 4},
        {"score_stride": 0},
        {"unknown_key": 1},
    ):
        with pytest.raises(ValueError):
            le.LengthExtrapolation.from_mapping(bad)


def test_draw_is_deterministic_and_rank_independent():
    cfg = _config()
    draws = [cfg.draw(role="student", step=201, ordinal=i) for i in range(64)]
    assert draws == [cfg.draw(role="student", step=201, ordinal=i) for i in range(64)]
    assert set(draws) <= {50, 75, 145}
    assert len(set(draws)) > 1
    counts = {length: draws.count(length) for length in cfg.lengths}
    assert counts[75] > counts[50]


@pytest.mark.parametrize(
    "num_latents,expected",
    [(50, (0,)), (75, (0, 25)), (100, (0, 45, 50)), (145, (0, 45, 90, 95))],
)
def test_score_windows_cover_the_supervised_horizon(num_latents, expected):
    windows = le.score_windows(num_latents)
    assert windows == expected
    supervised = num_latents - 3
    covered = torch.zeros(supervised, dtype=torch.bool)
    for start in windows:
        assert start % 5 == 0
        covered[start : start + 47] = True
    assert bool(covered.all())
    assert windows[-1] + 47 == supervised


def test_score_windows_reject_short_horizons():
    with pytest.raises(ValueError):
        le.score_windows(45)


def _camera_track(count):
    theta = 0.02
    rows = []
    for index in range(count):
        angle = theta * index
        pose = torch.eye(4, dtype=torch.float64)
        pose[0, 0] = torch.cos(torch.tensor(angle))
        pose[0, 1] = -torch.sin(torch.tensor(angle))
        pose[1, 0] = torch.sin(torch.tensor(angle))
        pose[1, 1] = torch.cos(torch.tensor(angle))
        pose[0, 3] = 0.5 * index
        rows.append(pose)
    return torch.stack(rows).unsqueeze(0).float()


def test_extend_cameras_continues_constant_velocity():
    real = _camera_track(47)
    views = torch.cat((real[:, :1], real, real[:, -1:].expand(-1, 3, -1, -1)), 1)
    intrinsics = torch.eye(3).unsqueeze(0).unsqueeze(0).expand(1, 51, 3, 3).contiguous()
    out_views, out_K = le.extend_cameras(views, intrinsics, 75)
    assert out_views.shape == (1, 76, 4, 4)
    assert out_K.shape == (1, 76, 3, 3)
    assert torch.equal(out_views[:, :48], views[:, :48])
    expected = _camera_track(75)[:, 47:].to(out_views.dtype)
    assert torch.allclose(out_views[:, 48:], expected, atol=2e-5)
    assert torch.equal(out_K[:, 48:], intrinsics[:, 47:48].expand(-1, 28, -1, -1))
    short_views, _ = le.extend_cameras(views, intrinsics, 50)
    assert short_views.shape == (1, 51, 4, 4)
    assert torch.allclose(short_views[:, 48:], _camera_track(50)[:, 47:].to(short_views.dtype), atol=2e-5)


def test_extend_cameras_rejects_foreign_documents():
    with pytest.raises(ValueError):
        le.extend_cameras(torch.zeros(1, 48, 4, 4), torch.zeros(1, 48, 3, 3), 75)


def _small_inputs(num_latents=50):
    tags = torch.tensor([11, 12, 13], dtype=torch.long)
    anchor = torch.randn(1, 24, 1, 4, 6)
    views = torch.cat(
        (_camera_track(47)[:, :1], _camera_track(47), _camera_track(47)[:, -1:].expand(-1, 3, -1, -1)), 1
    )
    intrinsics = torch.eye(3).unsqueeze(0).unsqueeze(0).expand(1, 51, 3, 3).contiguous()
    return SparkARSGFInputsAV(
        prompt=torch.randn(1, 3, 8, dtype=torch.bfloat16),
        text_tags=tags,
        anchor_rows=patchify_video(anchor),
        camera_viewmats=views,
        camera_K=intrinsics,
        latent_height=4,
        latent_width=6,
        plan=av_plan(tags, 4, 6, lag_latents=12, device="cpu"),
    )


def test_prepare_long_inputs_builds_the_long_replay_document():
    inputs = _small_inputs()
    core = SimpleNamespace(lag_latents=12)
    long_inputs = le.prepare_long_inputs(core, inputs, 75)
    assert long_inputs.num_chunks == 15
    assert long_inputs.camera_viewmats.shape[1] == 76
    assert long_inputs.plan.num_audio_latents == audio_latents_for_chunks(15, lag_latents=12)
    assert long_inputs.prompt is inputs.prompt
    assert long_inputs.anchor_rows is inputs.anchor_rows
    again = le.prepare_long_inputs(core, inputs, 75)
    assert again.plan is long_inputs.plan
    with pytest.raises(ValueError):
        le.prepare_long_inputs(core, inputs, 47)


def test_window_layout_carries_absolute_positions():
    tags = torch.tensor([11, 12, 13], dtype=torch.long)
    num_text = 3
    base = build_stage0p5_layout(tags, 47, 4, 6, 263)
    shifted = le.window_score_layout(tags, 4, 6, first_chunk=0)
    assert torch.equal(torch.from_numpy(shifted.position_ids), torch.from_numpy(base.position_ids))
    for first_chunk in (5, 19):
        layout = le.window_score_layout(tags, 4, 6, first_chunk=first_chunk)
        start = 5 * first_chunk
        grid = temporal_position_grid(start + 47, float(num_text))[start:]
        rows_per_frame = layout.num_noisy_video_rows // 47
        expected_video = torch.from_numpy(grid).repeat_interleave(rows_per_frame)
        got_video = torch.from_numpy(layout.position_ids[layout.noisy_video_indices, 0])
        assert torch.allclose(got_video, expected_video)
        audio_start = audio_window_start(first_chunk)
        expected_audio = float(num_text + audio_start) + torch.arange(263).repeat(2).float()
        got_audio = torch.from_numpy(layout.position_ids[layout.audio_indices, 0])
        assert torch.allclose(got_audio, expected_audio.double())
        condition = layout.condition_indices
        assert torch.equal(
            torch.from_numpy(layout.position_ids[condition]), torch.from_numpy(base.position_ids[condition])
        )


def test_audio_row_packing_roundtrip_matches_score_packing():
    audio = torch.randn(1, 2, 32, 300)
    rows = le.pack_audio_rows(audio, 263)
    assert torch.equal(rows, pack_score_audio(audio))
    assert torch.equal(le.unpack_audio_rows(rows, 263), audio[..., :263])
    with pytest.raises(ValueError):
        le.pack_audio_rows(audio[..., :100], 263)


def _rollout(num_latents=75):
    audio_count = audio_latents_for_chunks(num_latents // 5, lag_latents=12)
    return SparkARSGFRolloutAV(
        cache_target=torch.randn(1, 24, num_latents, 4, 6),
        noisy_at_exit=torch.randn(1, 24, num_latents, 4, 6),
        exit_index=2,
        native_exit_timestep=torch.tensor(0.5),
        audio_target=torch.randn(1, 2, 32, audio_count),
        audio_noisy_at_exit=torch.randn(1, 2, 32, audio_count),
        audio_exit_timestep=torch.tensor(0.5),
        initial_noise=torch.randn(1, 24, num_latents, 4, 6),
        audio_initial_noise=torch.randn(1, 2, 32, audio_count),
    )


def test_pcm_rollout_slice_is_the_released_horizon():
    rollout = _rollout(75)
    sliced = le.pcm_rollout_slice(rollout, lag_latents=12)
    assert sliced.cache_target.shape[2] == 50
    assert sliced.noisy_at_exit.shape[2] == 50
    assert sliced.audio_target.shape[-1] == 271
    assert sliced.audio_noisy_at_exit.shape[-1] == 271
    assert sliced.initial_noise.shape[2] == 50
    assert sliced.audio_initial_noise.shape[-1] == 271
    assert torch.equal(sliced.cache_target, rollout.cache_target[:, :, :50])
    assert sliced.exit_index == rollout.exit_index
    bare = le.pcm_rollout_slice(
        SparkARSGFRolloutAV(
            cache_target=rollout.cache_target,
            noisy_at_exit=rollout.noisy_at_exit,
            exit_index=2,
            native_exit_timestep=rollout.native_exit_timestep,
            audio_target=rollout.audio_target,
            audio_noisy_at_exit=rollout.audio_noisy_at_exit,
            audio_exit_timestep=rollout.audio_exit_timestep,
        ),
        lag_latents=12,
    )
    assert bare.initial_noise is None and bare.audio_initial_noise is None


def test_long_rollout_gates_reject_mismatched_documents():
    core = SimpleNamespace(lag_latents=12, device="cpu", relay_steps=0, min_exit_index=0)
    inputs = _small_inputs()
    with pytest.raises(ValueError):
        le.long_rollout_av(core, inputs, 47)
    with pytest.raises(ValueError):
        le.long_rollout_av(core, inputs, 75)


def test_windowed_dmd_averages_overlaps_uniformly(monkeypatch):
    inputs = le.prepare_long_inputs(SimpleNamespace(lag_latents=12), _small_inputs(), 75)
    output = torch.zeros(1, 24, 75, 4, 6)
    audio = torch.zeros(1, 2, 32, inputs.plan.num_audio_latents)

    def score_inputs_av(clean, audio_window, *, independent_fraction=0.0):
        audio_rows = pack_score_audio(audio_window)
        return SimpleNamespace(
            noisy=clean + 0.1,
            noise=torch.full_like(clean, 0.1),
            video_time=torch.tensor(0.5),
            audio=audio_rows + 0.1,
            audio_noise=torch.full_like(audio_rows, 0.1),
            audio_time=torch.tensor(0.5),
            audio_clean=audio_rows,
        )

    core = SimpleNamespace(score_inputs_av=score_inputs_av, device="cpu")

    def fake_forward(core_, model, inputs_, noisy, vt, audio_rows, at, *, first_chunk, return_audio=False):
        offset = 1.0 if model == "fake" else 0.0
        return noisy + offset, audio_rows + offset

    monkeypatch.setattr(le, "window_score_forward", fake_forward)
    gradient, audio_gradient, covered, scores = le.windowed_dmd_gradients(
        core=core,
        teacher="real",
        critic_model="fake",
        inputs=inputs,
        output=output,
        audio=audio,
        independent_fraction=0.0,
        stride=45,
        check_finite_fn=lambda *t, label=None: None,
    )
    assert gradient.shape == (1, 24, 72, 4, 6)
    assert covered == audio_window_start(5) + 263
    assert audio_gradient.shape == (1, 2 * covered, 32)
    assert float(gradient.std()) < 1e-6
    assert float(audio_gradient.std()) < 1e-6
    assert scores["extrap_rollout_latents"] == 75.0
    assert scores["extrap_score_windows"] == 2.0
    with pytest.raises(ValueError, match="whole 75-latent replay"):
        le.windowed_dmd_gradients(
            core=core, teacher="real", critic_model="fake", inputs=inputs, output=output[:, :, :72], audio=audio,
            independent_fraction=0.0, stride=45, check_finite_fn=lambda *t, label=None: None,
        )

def test_config_validation_knows_the_block(monkeypatch):
    pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")
    from sparkstreamer.backends.minimax_h3.config import validate_h3_config
    from sparkstreamer.errors import ConfigurationError

    from .test_stage1_av import _example

    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", "/shared/run")
    monkeypatch.setenv("SPARKSTREAMER_VALIDATION_ROOT", "/local/validation")
    name = "causal-few-rola-d2-dmd-cd-sgfplus.yaml"
    config = _example(name)
    config["train"]["length_extrapolation"] = {"lengths": [50, 75], "probs": [1, 1]}
    validate_h3_config(config)
    config["train"]["length_extrapolation"] = {"enabled": False}
    validate_h3_config(config)
    config["train"]["length_extrapolation"] = {"lengths": [52], "probs": [1]}
    with pytest.raises(ConfigurationError, match="whole chunks"):
        validate_h3_config(config)
    config = _example(name)
    config["train"]["length_extrapolation"] = {}
    del config["train"]["audio_dmd"]
    config["train"]["audio_condition_policy"] = "fixed_noised_silence_per_rollout"
    with pytest.raises(ConfigurationError, match="audio_dmd"):
        validate_h3_config(config)
    config = _example("causal-few-rola-d2-cd.yaml")
    config["train"]["length_extrapolation"] = {}
    with pytest.raises(ConfigurationError, match="self_gradient_forcing"):
        validate_h3_config(config)


def test_draw_ordinals_restart_every_outer_step(monkeypatch):
    from sparkstreamer.backends.minimax_h3.stage2_runtime import SparkARSGFTrainingRuntime

    monkeypatch.setattr(le, "prepare_long_inputs", lambda core, inputs, n: n)

    def run(start, stop):
        rt = SparkARSGFTrainingRuntime.__new__(SparkARSGFTrainingRuntime)
        rt.length_extrap, rt.core, rt._extrap_draws = _config(), None, {}
        drawn = []
        for step in range(start, stop):
            rt._global_step = step
            for role, count in (("critic", 2), ("student", 2 if step % 5 == 0 else 0)):
                drawn += [(step, role, rt._extrap_long_inputs(None, role=role)) for _ in range(count)]
        return drawn

    whole = run(0, 12)
    assert run(0, 7) + run(7, 12) == whole
    assert len({n for *_, n in whole}) > 1
    assert le.H3_LENGTH_EXTRAPOLATION_VERSION == "h3.length_extrapolation.v2"
