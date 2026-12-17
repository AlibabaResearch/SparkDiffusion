# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")

from sparkstreamer.backends.minimax_h3 import runtime as runtime_module
from sparkstreamer.backends.minimax_h3.config import validate_h3_config
from sparkstreamer.backends.minimax_h3.eval_sampler import SparkARGenerationSettings
from sparkstreamer.backends.minimax_h3.runtime import SparkARTrainingRuntime
from sparkstreamer.backends.minimax_h3.sgf_rollout_av import h3_sgf_rollout_av
from sparkstreamer.backends.minimax_h3.stage0p5_validation import camera_variant
from sparkstreamer.backends.minimax_h3.stage1_camera_validation import (
    camera_delta_report,
    camera_stop_variant,
    parse_loss_camera,
)
from sparkstreamer.errors import BackendContractError, ConfigurationError

from .test_dense_fm_stage2 import CONFIGS, _dense, _paired_core
from .test_stage1_av import (
    LAG,
    _batch,
    _euler_inputs,
    _example,
    _flash_stub,
    _tiny_model,
    _TinyAVSampleCore,
)
from .test_stage1_av import _stage2_av_core


def _sgf_run():
    model = _tiny_model().double().eval()
    cfg = {"objective": "flow_matching", "flow_matching": {"time_sampling": "uniform"}, "audio_lag_latents": LAG}
    core = _TinyAVSampleCore(model, torch.zeros(2, 32, 263), torch.device("cpu"), cfg)
    inputs, video_noise, audio_noise, _ = _euler_inputs(core, torch.float64)

    def run(**history):
        return h3_sgf_rollout_av(
            student=model,
            inputs=inputs,
            video_noise=video_noise,
            audio_noise=audio_noise,
            exit_index=3,
            generator=torch.Generator().manual_seed(5),
            **history,
        )

    return run, inputs


def test_sgf_rollout_with_its_own_output_as_history_is_bitwise_self(monkeypatch) -> None:
    _flash_stub(monkeypatch)
    run, inputs = _sgf_run()
    base = run()
    again = run(history_video=base.cache_target.clone(), history_audio=base.audio_target.clone())
    assert torch.equal(again.cache_target, base.cache_target) and torch.equal(again.audio_target, base.audio_target)
    assert torch.equal(run().cache_target, base.cache_target)


def test_sgf_rollout_with_other_history_keeps_chunk_zero_and_moves_the_rest(monkeypatch) -> None:
    _flash_stub(monkeypatch)
    run, inputs = _sgf_run()
    base = run()
    generator = torch.Generator().manual_seed(3)
    other_v = torch.randn(1, 24, 50, 8, 8, generator=generator, dtype=torch.float64)
    other_a = torch.randn(1, 2, 32, base.audio_target.shape[-1], generator=generator, dtype=torch.float64)
    first = inputs.chunk_latents(0).numel()
    both = run(history_video=other_v, history_audio=other_a)
    assert torch.equal(both.cache_target[:, :, :5], base.cache_target[:, :, :5])
    assert torch.equal(both.audio_target[..., :first], base.audio_target[..., :first])
    assert not torch.allclose(both.cache_target[:, :, 5:], base.cache_target[:, :, 5:])
    assert not torch.allclose(both.audio_target[..., first:], base.audio_target[..., first:])
    only_video = run(history_video=other_v)
    assert not torch.allclose(only_video.cache_target[:, :, 5:], base.cache_target[:, :, 5:])
    only_audio = run(history_audio=other_a)
    assert not torch.allclose(only_audio.audio_target[..., first:], base.audio_target[..., first:])
    assert not torch.equal(both.cache_target, other_v)


def _stage1_sgf_core():
    cfg = {"objective": "flow_matching", "flow_matching": {"time_sampling": "uniform"}, "audio_lag_latents": LAG}
    return _TinyAVSampleCore(_tiny_model().eval(), torch.zeros(2, 32, 263), torch.device("cpu"), cfg)


def test_stage1_av_sgf_generate_takes_history(monkeypatch) -> None:
    _flash_stub(monkeypatch)
    core = _stage1_sgf_core()
    batch = _batch()
    base_v, base_a = core.generate(batch, noise_seed=11, num_inference_steps=4)
    same_v, same_a = core.generate(batch, noise_seed=11, num_inference_steps=4, history="self")
    assert torch.equal(base_v, same_v) and torch.equal(base_a, same_a)
    gt_v, gt_a = core.generate(batch, noise_seed=11, num_inference_steps=4, history="gt")
    assert torch.equal(gt_v[:, :, :5], base_v[:, :, :5])
    assert not torch.allclose(gt_v[:, :, 5:], base_v[:, :, 5:]) and not torch.allclose(gt_a[..., 40:], base_a[..., 40:])
    silent = _batch(present=False)
    own_v, own_a = core.generate(silent, noise_seed=11, num_inference_steps=4)
    audio_v, audio_a = core.generate(silent, noise_seed=11, num_inference_steps=4, history="gt_audio")
    assert torch.equal(audio_v, own_v) and torch.equal(audio_a, own_a)
    both_v, both_a = core.generate(silent, noise_seed=11, num_inference_steps=4, history="gt")
    video_v, video_a = core.generate(silent, noise_seed=11, num_inference_steps=4, history="gt_video")
    assert torch.equal(both_v, video_v) and torch.equal(both_a, video_a)


def test_stage2_av_generate_takes_history(monkeypatch) -> None:
    _flash_stub(monkeypatch)
    core = _stage2_av_core(_tiny_model(rola=True).eval(), relay_steps=1, min_exit_index=1)
    batch = _batch()
    base_v, base_a = core.generate(batch, noise_seed=5, num_inference_steps=4)
    same_v, same_a = core.generate(batch, noise_seed=5, num_inference_steps=4, history="self")
    assert torch.equal(base_v, same_v) and torch.equal(base_a, same_a)
    gt_v, gt_a = core.generate(batch, noise_seed=5, num_inference_steps=4, history="gt")
    assert torch.equal(gt_v[:, :, :5], base_v[:, :, :5]) and not torch.allclose(gt_v[:, :, 5:], base_v[:, :, 5:])
    core.generate(_batch(present=False), noise_seed=5, num_inference_steps=4, history="gt")
    assert core.generate_joint(batch, noise_seed=5, num_inference_steps=4, history="gt_video")[0].shape[2] == 47


def test_bind_passes_history_only_to_cores_that_take_it() -> None:
    def generate(batch, **kwargs):
        return kwargs

    plain = SparkARGenerationSettings(4)
    assert plain.bind(object(), generate) is generate
    settings = SparkARGenerationSettings(4, {"diag_history": "gt"}, None, "gt")
    with pytest.raises(BackendContractError, match="validation.history"):
        settings.bind(object(), generate)
    core = SimpleNamespace(supports_real_history=True)
    assert settings.bind(core, generate)(None) == {"history": "gt"}


def _history_config(name=CONFIGS[0], monkeypatch=None, **validation):
    config = _dense(name, monkeypatch)
    config["validation"].update(validation)
    return config


@pytest.mark.parametrize("name", CONFIGS)
def test_dense_examples_ask_for_real_history_and_camera_counterfactuals(name, monkeypatch) -> None:
    config = _history_config(name, monkeypatch)
    validation = config["validation"]
    assert validation["history"] == "gt"
    assert validation["loss_camera_conditions"] == ["own", "static", "reversed", "stop"]
    assert validation["loss_camera_chunks"] == [2, 6]
    assert validate_h3_config(config).stage == "stage1"
    for key in ("history", "loss_camera_conditions", "loss_camera_chunks"):
        validation.pop(key)
    assert validate_h3_config(config).stage == "stage1"


@pytest.mark.parametrize(
    ("update", "match"),
    [
        ({"history": "teacher"}, "validation.history must be one of"),
        ({"history": 1}, "validation.history must be one of"),
        ({"history": "gt", "generate_audio": False, "eval_sampler": None, "num_inference_steps": 4}, "applies only"),
        ({"loss_camera_conditions": ["static"]}, "must include own"),
        ({"loss_camera_conditions": ["own", "spin"]}, "distinct values"),
        ({"loss_camera_conditions": ["own", "own"]}, "distinct values"),
        ({"loss_camera_conditions": ["own", "stop"], "loss_camera_chunks": None}, "needs validation.loss_camera_chunks"),
        ({"loss_camera_chunks": [0, 6]}, "integers in"),
        ({"loss_camera_chunks": [2, 9]}, "integers in"),
        ({"loss_camera_chunks": [2, 2]}, "integers in"),
        ({"loss_camera_conditions": ["own", "static"]}, "only used with"),
    ],
)
def test_history_and_camera_config_rejects(update, match, monkeypatch) -> None:
    config = _history_config(monkeypatch=monkeypatch)
    for key, value in update.items():
        if value is None:
            config["validation"].pop(key)
        else:
            config["validation"][key] = value
    with pytest.raises(ConfigurationError, match=match):
        validate_h3_config(config)


def test_camera_counterfactuals_are_rejected_outside_chunk_causal_stage1_training(monkeypatch) -> None:
    config = _history_config(monkeypatch=monkeypatch)
    config["train"]["audio_layout"] = "prefix"
    for key in ("audio_lag_latents", "audio_tail", "audio_window_rule", "audio_condition"):
        config["train"].pop(key, None)
    config["train"]["audio_loss_weight"] = 0.0
    config["data"]["preencode_version"] = "h3.158f.v1"
    config["data"]["silent_v1_rows"] = False
    config["validation"]["generate_audio"] = False
    config["validation"]["passes"] = ["live", "ema"]
    config["validation"]["num_inference_steps"] = 4
    for key in ("eval_sampler", "history", "loss_camera_chunks"):
        config["validation"].pop(key, None)
    config["checkpoint"]["initialization"]["student"]["stage"] = "stage1"
    config["validation"]["loss_camera_conditions"] = ["own", "static"]
    with pytest.raises(ConfigurationError, match="apply only to training validation"):
        validate_h3_config(config)


def test_stop_variant_freezes_from_the_chunk_on_and_keeps_the_rest() -> None:
    batch = _batch()
    for k in (2, 6):
        moved = camera_stop_variant(batch, k)
        first = 5 * k
        assert torch.equal(moved.camera_viewmats[:first], batch.camera_viewmats[:first])
        assert torch.equal(moved.camera_K[:first], batch.camera_K[:first])
        for index in range(first, 47):
            assert torch.equal(moved.camera_viewmats[index], batch.camera_viewmats[first - 1])
        assert moved.target_latents is batch.target_latents and batch.camera_viewmats is not moved.camera_viewmats
    tokens = SimpleNamespace(camera_viewmats=torch.randn(47 * 6, 4, 4), camera_K=torch.randn(47 * 6, 3, 3))
    moved = camera_stop_variant(tokens, 3)
    grouped, original = moved.camera_viewmats.reshape(47, 6, 4, 4), tokens.camera_viewmats.reshape(47, 6, 4, 4)
    assert torch.equal(grouped[:15], original[:15])
    assert torch.equal(grouped[15:], original[14:15].expand(32, 6, 4, 4))
    for bad in (0, 9):
        with pytest.raises(ValueError, match="stop chunk"):
            camera_stop_variant(batch, bad)


def test_parse_loss_camera_defaults_to_own_only() -> None:
    assert parse_loss_camera({}) == (("own",), ())
    assert parse_loss_camera({"loss_camera_conditions": ["own", "stop"], "loss_camera_chunks": [2, 6]}) == (
        ("own", "stop"),
        (2, 6),
    )


def _video_blocks(core, batch, level=0.9):
    return core.forward_losses(batch, noise_seed=7, noise_level=level, audio_loss_weight=1.0).raw_mse


def test_stop_does_not_change_the_loss_of_earlier_blocks(monkeypatch) -> None:
    _flash_stub(monkeypatch)
    core = _paired_core(_tiny_model(), "paired")
    batch = _batch()
    own = _video_blocks(core, batch)
    for k in (2, 6):
        moved = _video_blocks(core, camera_stop_variant(batch, k))
        torch.testing.assert_close(moved["video_blocks"][:k], own["video_blocks"][:k], rtol=1e-6, atol=1e-9)
        assert not torch.allclose(moved["video_blocks"][k], own["video_blocks"][k], rtol=1e-6, atol=0)
        assert float(moved["audio_sigma"]) == float(own["audio_sigma"])


def test_static_cameras_attend_exactly_like_no_camera_attention() -> None:
    from sparkstreamer.backends.minimax_h3.torch_prope import prope_qkv_separate

    generator = torch.Generator().manual_seed(0)
    batch, heads, seq = 1, 2, 12
    q, k, v = (torch.randn(batch, heads, seq, 128, generator=generator, dtype=torch.float64) for _ in range(3))
    pose = torch.eye(4, dtype=torch.float64)
    pose[:3, :3], _ = torch.linalg.qr(torch.randn(3, 3, generator=generator, dtype=torch.float64))
    pose[:3, 3] = torch.randn(3, generator=generator, dtype=torch.float64)
    views = pose.expand(batch, seq, 4, 4).clone()
    K = torch.eye(3, dtype=torch.float64).expand(batch, seq, 3, 3).clone()
    q2, k2, v2, basis = prope_qkv_separate(q, k, v, query_viewmats=views, query_K=K, key_viewmats=views, key_K=K)
    attend = torch.nn.functional.scaled_dot_product_attention
    torch.testing.assert_close(basis(attend(q2, k2, v2)), attend(q, k, v), rtol=1e-9, atol=1e-9)
    moving = views.clone()
    moving[:, :, :3, 3] = torch.randn(batch, seq, 3, generator=generator, dtype=torch.float64)
    q3, k3, v3, basis = prope_qkv_separate(q, k, v, query_viewmats=moving, query_K=K, key_viewmats=moving, key_K=K)
    assert not torch.allclose(basis(attend(q3, k3, v3)), attend(q, k, v), atol=1e-3)


def test_static_loss_does_not_depend_on_which_pose_is_held(monkeypatch) -> None:
    _flash_stub(monkeypatch)
    core = _paired_core(_tiny_model(), "paired")
    batch = _batch()
    static = camera_variant(batch, "static")
    other = _batch(seed=3)
    held = camera_variant(other, "static").camera_viewmats
    relocated = SimpleNamespace(**{**vars(batch), "camera_viewmats": held})
    a, b = _video_blocks(core, static), _video_blocks(core, relocated)
    torch.testing.assert_close(a["video_blocks"], b["video_blocks"], rtol=2e-3, atol=1e-6)


def test_camera_delta_report_arithmetic() -> None:
    levels = [0.5, 0.9]
    blocks = 9

    def case(scale, positive=True, audio=True):
        own = [[1.0 + b for b in range(blocks)] for _ in levels]
        return {
            "sample_id": "x",
            "audio_present": audio,
            "video_block_raw_mse": own,
            "audio_raw_mse": [2.0, 4.0],
            "camera": {
                "static": {
                    "video_block_raw_mse": [[v * scale for v in row] for row in own],
                    "audio_raw_mse": [3.0, 6.0],
                },
                "stop": {
                    "2": {"video_block_raw_mse": [3.0 * (1.5 if positive else 0.5)] * 2, "audio_raw_mse": [2.0, 4.0]},
                },
            },
        }

    report = camera_delta_report([case(1.2), case(1.2, positive=False, audio=False)], levels, ["own", "static", "stop"], [2])
    assert report["static"]["by_block"] == pytest.approx([0.2] * blocks)
    assert report["static"]["video_total"] == pytest.approx(0.2)
    assert report["static"]["cases_positive_by_block"] == [2] * blocks
    assert report["static"]["audio_delta"] == pytest.approx(0.5)
    stop = report["stop"]["by_chunk"]["2"]
    assert stop["delta"] == pytest.approx(0.0) and stop["cases_positive"] == 1 and stop["cases"] == 2
    assert stop["by_noise_level"] == {"0.5": pytest.approx(0.0), "0.9": pytest.approx(0.0)}
    assert stop["audio_delta"] == pytest.approx(0.0)
    assert "own" not in report and report["conditions"] == ["own", "static", "stop"]


def _validation_report(monkeypatch, **validation):
    _flash_stub(monkeypatch)
    levels = [0.5, 0.92]
    core = _paired_core(_tiny_model(), "paired")
    batches = []
    for index, sample_id in enumerate(("ds/b", "ds/a")):
        batch = _batch(seed=index)
        batch.sample_id, batch.start_frame, batch.validation_noise_seed = sample_id, 0, 100 + index
        batch.plan_fingerprint = "plan"
        batches.append(batch)
    queue = iter(batches)

    class Stream:
        def prepare(self, dist):
            pass

        def close(self):
            pass

    class Model:
        training = True

        def eval(self):
            self.training = False

        def train(self, mode):
            self.training = mode

    runtime = object.__new__(SparkARTrainingRuntime)
    runtime.torch, runtime.core, runtime.model, runtime.ema = torch, core, Model(), None
    runtime.device, runtime.audio_visual, runtime.audio_condition = torch.device("cpu"), False, "data"
    runtime.dist = SimpleNamespace(is_initialized=lambda: False)
    runtime.topology = SimpleNamespace(raw_world_size=1)
    runtime.train_cfg = {"audio_layout": "chunk_causal"}
    runtime._weights_id = "w"
    runtime.config = {"validation": {"loss_noise_levels": levels, "passes": ["live"], **validation}}
    runtime._next_batch_collective = lambda stream: next(queue)
    runtime.assert_sp_peer_identity = lambda identity: None
    monkeypatch.setattr(runtime_module, "_validation_schedule", lambda validation, topology: (2, 2))
    monkeypatch.setattr(runtime_module, "_reader", lambda *args, **kwargs: Stream())
    monkeypatch.setattr(runtime_module, "_collective_call", lambda call, **kwargs: call())
    monkeypatch.setattr(runtime_module, "get_sp_rank", lambda: 0)
    return runtime._validation_loss(), core, batches, levels


def test_validation_loss_default_has_no_camera_work(monkeypatch) -> None:
    base, *_ = _validation_report(monkeypatch)
    explicit, *_ = _validation_report(monkeypatch, loss_camera_conditions=["own"])
    assert base == explicit
    assert "camera" not in base["live"] and all("camera" not in c for c in base["live"]["per_case"])


def test_validation_loss_reports_camera_deltas_per_block(monkeypatch) -> None:
    conditions = ["own", "static", "reversed", "stop"]
    report, core, batches, levels = _validation_report(
        monkeypatch, loss_camera_conditions=conditions, loss_camera_chunks=[2, 6]
    )
    plain, *_ = _validation_report(monkeypatch)
    live = report["live"]
    assert {k: v for k, v in live.items() if k not in ("camera",)} .keys() == plain["live"].keys()
    assert live["mean"] == plain["live"]["mean"] and live["raw_mse_by_noise_level"] == plain["live"]["raw_mse_by_noise_level"]
    cases = live["per_case"]
    assert all(set(c["camera"]) == {"static", "reversed", "stop"} for c in cases)
    by_id = {str(b.sample_id): b for b in batches}
    for case in cases:
        batch = by_id[case["sample_id"]]
        for index, level in enumerate(levels):
            expected = core.forward_losses(
                camera_variant(batch, "static"), noise_seed=case["seed"], noise_level=level, audio_loss_weight=1.0
            ).raw_mse
            blocks = case["camera"]["static"]["video_block_raw_mse"][index]
            assert len(blocks) == 9
            assert sum(blocks) / 9 == pytest.approx(float(expected["video"]), rel=1e-5)
            assert case["camera"]["static"]["audio_raw_mse"][index] == pytest.approx(float(expected["audio"]), rel=1e-5)
            stop = case["camera"]["stop"]["2"]["video_block_raw_mse"][index]
            assert stop == pytest.approx(
                float(
                    core.forward_losses(
                        camera_stop_variant(batch, 2), noise_seed=case["seed"], noise_level=level, audio_loss_weight=1.0
                    ).raw_mse["video_blocks"][2]
                ),
                rel=1e-5,
            )
    camera = live["camera"]
    assert camera["conditions"] == conditions and camera["cases"] == 2
    for name in ("static", "reversed"):
        assert len(camera[name]["by_block"]) == 9 and set(camera[name]["by_noise_level"]) == {"0.5", "0.92"}
    assert set(camera["stop"]["by_chunk"]) == {"2", "6"}
    own = {c["sample_id"]: c["video_block_raw_mse"] for c in cases}
    manual = sum(
        c["camera"]["static"]["video_block_raw_mse"][1][3] for c in cases
    ) / sum(own[c["sample_id"]][1][3] for c in cases) - 1.0
    assert camera["static"]["by_noise_level"]["0.92"][3] == pytest.approx(manual, rel=1e-6)
