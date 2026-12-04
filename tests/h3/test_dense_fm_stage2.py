# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")

from sparkstreamer.backends.minimax_h3 import runtime as runtime_module
from sparkstreamer.backends.minimax_h3.anyflow_av_config import paired_audio_sigma
from sparkstreamer.backends.minimax_h3.config import validate_h3_config
from sparkstreamer.backends.minimax_h3.eval_sampler import SparkARChunkEuler, validation_generation_settings
from sparkstreamer.backends.minimax_h3.flow_matching_loss import (
    SparkARFlowMatchingConfig,
    h3_flow_matching_weight,
)
from sparkstreamer.backends.minimax_h3.runtime import SparkARTrainingRuntime
from sparkstreamer.errors import ConfigurationError

from .test_stage1_av import (
    LAG,
    _batch,
    _core,
    _euler_inputs,
    _example,
    _flash_stub,
    _tiny_model,
    _TinyAVSampleCore,
)

CONFIGS = ("causal-multi-dense-fm.yaml",)


def _capture(core, monkeypatch):
    calls = []
    original = core.replay_forward

    def spy(layout, anchor_rows, clean_rows, noisy_rows, audio_clean, audio_noisy, video_t, audio_t, *rest, **kw):
        calls.append(
            {"noisy": noisy_rows.clone(), "video_t": video_t.clone(), "audio_t": audio_t.clone(),
             "audio_noisy": audio_noisy.clone(), "audio_clean": audio_clean.clone()}
        )
        return original(layout, anchor_rows, clean_rows, noisy_rows, audio_clean, audio_noisy, video_t, audio_t, *rest, **kw)

    monkeypatch.setattr(core, "replay_forward", spy)
    return calls


def _paired_core(model, coupling):
    flow = {"time_sampling": "uniform"}
    if coupling is not None:
        flow["audio_coupling"] = coupling
    return _core(model, flow_matching=flow)


def test_audio_coupling_config_is_validated() -> None:
    assert SparkARFlowMatchingConfig().audio_coupling == "independent"
    assert SparkARFlowMatchingConfig.from_mapping({"audio_coupling": "paired"}).audio_coupling == "paired"
    with pytest.raises(ValueError, match="audio_coupling must be one of"):
        SparkARFlowMatchingConfig(audio_coupling="joint")


@pytest.mark.parametrize("fixed", [None, 0.8])
def test_paired_keeps_the_video_draws_and_puts_audio_on_the_curve(monkeypatch, fixed) -> None:
    _flash_stub(monkeypatch)
    model = _tiny_model()
    runs = {}
    for coupling in (None, "independent", "paired"):
        core = _paired_core(model, coupling)
        calls = _capture(core, monkeypatch)
        parts = core.forward_losses(_batch(), noise_seed=7, noise_level=fixed)
        runs[coupling] = (calls[0], parts)
    default, independent, paired = runs[None], runs["independent"], runs["paired"]
    for key in default[0]:
        assert torch.equal(default[0][key], independent[0][key]), key
    assert torch.equal(default[1].total, independent[1].total)
    assert torch.equal(paired[0]["noisy"], independent[0]["noisy"])
    assert torch.equal(paired[0]["video_t"], independent[0]["video_t"])
    assert torch.equal(paired[0]["audio_clean"], independent[0]["audio_clean"])
    sigma_v = float((1.0 - paired[0]["video_t"]).reshape(-1)[0])
    sigma_a = float((1.0 - paired[0]["audio_t"]).reshape(-1)[0])
    assert sigma_a == pytest.approx(paired_audio_sigma(sigma_v), abs=1e-6)
    if fixed is not None:
        assert sigma_v == pytest.approx(fixed)
    assert not torch.equal(paired[0]["audio_t"], independent[0]["audio_t"])
    t_new, t_old = paired[0]["audio_t"], independent[0]["audio_t"]
    clean = paired[0]["audio_clean"]
    noise = (independent[0]["audio_noisy"] - t_old * clean) / (1.0 - t_old)
    torch.testing.assert_close(paired[0]["audio_noisy"], t_new * clean + (1.0 - t_new) * noise, rtol=1e-4, atol=1e-5)


def test_independent_audio_level_is_the_pre_change_draw(monkeypatch) -> None:
    _flash_stub(monkeypatch)
    core = _paired_core(_tiny_model(), None)
    calls = _capture(core, monkeypatch)
    core.forward_losses(_batch(), noise_seed=7)
    generator = torch.Generator().manual_seed(7)
    torch.randn((1, 24, 1, 8, 8), generator=generator)
    torch.randn(calls[0]["audio_clean"].shape, generator=generator)
    expected = core.shifted_timestep(generator, shift=3.0, device=torch.device("cpu"))
    assert torch.equal(calls[0]["audio_t"].reshape(-1), expected.reshape(-1))


def _validation_config(**validation):
    return {"validation": {"num_inference_steps": 4, **validation}}


def test_validation_sampler_settings() -> None:
    plain = validation_generation_settings(_validation_config())
    assert plain.sampler is None and plain.num_inference_steps == 4 and plain.case_metadata == {}
    settings = validation_generation_settings(
        _validation_config(num_inference_steps=29, eval_sampler={"name": "chunk_euler", "num_steps": 29})
    )
    assert settings.sampler == SparkARChunkEuler(29) and settings.num_inference_steps == 29
    assert settings.case_metadata["sample_solver"] == "chunk_euler"
    assert settings.case_metadata["eval_sampler"]["num_steps"] == 29
    with pytest.raises(ValueError, match="validation.eval_sampler has unknown keys"):
        validation_generation_settings(_validation_config(eval_sampler={"name": "chunk_euler", "steps": 3}))


def test_validation_with_chunk_euler_equals_the_direct_rollout(monkeypatch) -> None:
    from sparkstreamer.backends.minimax_h3 import eval_sampler

    _flash_stub(monkeypatch)
    core = _TinyAVSampleCore(_tiny_model().eval(), torch.zeros(2, 32, 263), torch.device("cpu"), {
        "objective": "flow_matching", "flow_matching": {"time_sampling": "uniform"}, "audio_lag_latents": LAG,
    })
    runtime = object.__new__(SparkARTrainingRuntime)
    runtime.core, runtime.audio_visual, runtime.audio_condition = core, True, "data"
    captured = {}
    original = eval_sampler.h3_chunk_euler_rollout_av

    def spy(**kwargs):
        captured.update(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(eval_sampler, "h3_chunk_euler_rollout_av", spy)
    settings = validation_generation_settings(
        _validation_config(num_inference_steps=5, eval_sampler={"name": "chunk_euler", "num_steps": 5})
    )
    generate, condition = runtime._validation_generator(True, settings)
    assert condition == "generated"
    video, audio = generate(_batch(), noise_seed=11, num_inference_steps=settings.num_inference_steps)
    direct_video, direct_audio = original(**captured)
    assert torch.equal(video, direct_video[:, :, :47]) and torch.equal(audio, direct_audio[0, ..., :263])
    plain, _ = runtime._validation_generator(True, validation_generation_settings(_validation_config()))
    sgf_video, _ = plain(_batch(), noise_seed=11, num_inference_steps=4)
    assert not torch.equal(sgf_video, video)
    legacy, _ = runtime._validation_generator(True)
    again, _ = legacy(_batch(), noise_seed=11, num_inference_steps=4)
    assert torch.equal(again, sgf_video)


def test_generate_every_validations_counts_by_interval() -> None:
    def runtime(max_steps=618, **validation):
        fake = object.__new__(SparkARTrainingRuntime)
        fake.config = {"validation": validation}
        fake.train_cfg = {"max_steps": max_steps}
        return fake

    default = runtime(validate_every_steps=103)
    assert all(default._generates_at(step) for step in (1, 103, 206))
    every3 = runtime(validate_every_steps=103, generate_every_validations=3)
    assert [step for step in (1, 103, 206, 309, 412, 515, 618) if every3._generates_at(step)] == [1, 309, 618]
    assert runtime(generate_every_validations=3)._generates_at(50)
    handover = runtime(max_steps=412, validate_every_steps=103, generate_every_validations=3)
    assert [step for step in (20, 103, 206, 309, 412) if handover._generates_at(step)] == [20, 309, 412]


def _dense(name=CONFIGS[0], monkeypatch=None):
    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", "/shared/run")
    monkeypatch.setenv("SPARKSTREAMER_VALIDATION_ROOT", "/local/validation")
    return _example(name)


@pytest.mark.parametrize("name", CONFIGS)
def test_dense_fm_examples_validate(name, monkeypatch) -> None:
    config = _dense(name, monkeypatch)
    assert validate_h3_config(config).stage == "stage1"
    train, validation = config["train"], config["validation"]
    assert "rola" not in config["model"] and "rola_chunk_checkpoint" not in train
    assert train["flow_matching"] == {
        "time_sampling": "uniform", "shift": 12.0, "weighting": "trigflow", "audio_coupling": "paired"
    }
    assert validation["eval_sampler"] == {"name": "chunk_euler", "num_steps": 29}
    assert validation["num_inference_steps"] == 29 and validation["passes"] == ["live"]
    assert config["checkpoint"]["ema"]["decay"] == 0.999
    dp = config["distributed"]["world_size"] // config["distributed"]["sequence_parallel_size"]
    assert dp * train["gradient_accumulation_steps"] == train["global_batch_size"] * (1 if name == CONFIGS[0] else 1)
    assert config["runtime"]["output_dir"].endswith("/causal-multi-dense-fm")


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda c: c["validation"].update(num_inference_steps=4), "must equal validation.eval_sampler.num_steps"),
        (lambda c: c["validation"]["eval_sampler"].update(num_steps=1), "num_steps must be an integer"),
        (lambda c: c["validation"]["eval_sampler"].update(name="chunk_flowmap"), "supports chunk_euler only"),
        (lambda c: c["validation"]["eval_sampler"].update(extra=1), "unknown keys"),
        (lambda c: c["validation"].update(generate_audio=False), "applies only to chunk-causal"),
        (lambda c: c["validation"].update(generate_every_validations=0), "positive integer"),
        (lambda c: c["validation"].update(passes=["ema"]), "validation.passes"),
        (lambda c: c["train"]["flow_matching"].update(audio_coupling="joint"), "audio_coupling must be one of"),
    ],
)
def test_dense_fm_config_rejects(mutate, match, monkeypatch) -> None:
    config = _dense(monkeypatch=monkeypatch)
    mutate(config)
    with pytest.raises(ConfigurationError, match=match):
        validate_h3_config(config)


def test_validation_sampler_is_rejected_outside_chunk_causal_stage1(monkeypatch) -> None:
    config = _dense(monkeypatch=monkeypatch)
    config["train"]["audio_layout"] = "prefix"
    for key in ("audio_lag_latents", "audio_tail", "audio_window_rule", "audio_condition"):
        config["train"].pop(key, None)
    config["train"]["audio_loss_weight"] = 0.0
    config["data"]["preencode_version"] = "h3.158f.v1"
    config["data"]["silent_v1_rows"] = False
    config["validation"]["generate_audio"] = False
    config["validation"]["passes"] = ["live", "ema"]
    config["validation"].pop("history", None)
    config["validation"].pop("loss_camera_conditions", None)
    config["validation"].pop("loss_camera_chunks", None)
    config["validation"]["num_inference_steps"] = 4
    config["checkpoint"]["initialization"]["student"]["stage"] = "stage1"
    config["validation"]["eval_sampler"] = {"name": "chunk_euler", "num_steps": 4}
    with pytest.raises(ConfigurationError, match="validation.eval_sampler applies only"):
        validate_h3_config(config)
    plain = _dense(monkeypatch=monkeypatch)
    for key in ("eval_sampler", "generate_every_validations"):
        plain["validation"].pop(key)
    plain["validation"]["num_inference_steps"] = 4
    plain["validation"]["passes"] = ["live", "ema"]
    assert validate_h3_config(plain).stage == "stage1"
    plain["validation"]["num_inference_steps"] = 29
    with pytest.raises(ConfigurationError, match="num_inference_steps"):
        validate_h3_config(plain)


def test_forward_losses_report_raw_mse_only_at_a_fixed_level(monkeypatch) -> None:
    _flash_stub(monkeypatch)
    core = _paired_core(_tiny_model(), "paired")
    assert core.forward_losses(_batch(), noise_seed=7).raw_mse is None
    parts = core.forward_losses(_batch(), noise_seed=7, noise_level=0.9)
    raw = parts.raw_mse
    weight = float(h3_flow_matching_weight(torch.tensor([0.9]), "trigflow"))
    assert float(raw["video"]) == pytest.approx(float(parts.video) / weight, rel=1e-5)
    assert raw["video_blocks"].shape == (9,)
    assert float(raw["video_blocks"].mean()) == pytest.approx(float(raw["video"]), rel=1e-5)
    sigma_a = paired_audio_sigma(0.9)
    assert float(raw["audio_sigma"]) == pytest.approx(sigma_a, abs=1e-6)
    audio_weight = float(h3_flow_matching_weight(torch.tensor([sigma_a]), "trigflow"))
    assert float(raw["audio"]) * audio_weight == pytest.approx(float(parts.audio), rel=1e-4)
    assert raw["audio_present"] is True


def test_validation_loss_records_every_case_and_matches_the_report(monkeypatch) -> None:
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
    runtime.config = {"validation": {"loss_noise_levels": levels, "passes": ["live"]}}
    runtime._next_batch_collective = lambda stream: next(queue)
    runtime.assert_sp_peer_identity = lambda identity: None
    monkeypatch.setattr(runtime_module, "_validation_schedule", lambda validation, topology: (2, 2))
    monkeypatch.setattr(runtime_module, "_reader", lambda *args, **kwargs: Stream())
    monkeypatch.setattr(runtime_module, "_collective_call", lambda call, **kwargs: call())
    monkeypatch.setattr(runtime_module, "get_sp_rank", lambda: 0)
    report = runtime._validation_loss()
    live = report["live"]
    cases = live["per_case"]
    assert report["case_ids"] == ["ds/a", "ds/b"] and [c["sample_id"] for c in cases] == report["case_ids"]
    assert [c["seed"] for c in cases] == [101, 100]
    for index, level in enumerate(levels):
        mean_raw = sum(c["video_raw_mse"][index] for c in cases) / len(cases)
        assert mean_raw == pytest.approx(live["raw_mse_by_noise_level"][str(level)], rel=1e-6)
        assert all(len(c["video_block_raw_mse"][index]) == 9 for c in cases)
        for case in cases:
            assert sum(case["video_block_raw_mse"][index]) / 9 == pytest.approx(case["video_raw_mse"][index], rel=1e-5)
        sigma_a = paired_audio_sigma(level)
        assert [c["audio_sigma"][index] for c in cases] == pytest.approx([sigma_a, sigma_a], abs=1e-6)
        weight = float(h3_flow_matching_weight(torch.tensor([sigma_a], dtype=torch.float64), "trigflow"))
        audio_mean = sum(c["audio_raw_mse"][index] for c in cases) / len(cases) * weight
        assert audio_mean == pytest.approx(live["audio"]["by_video_noise_level"][str(level)], rel=1e-4)
    assert set(live) >= {"mean", "by_noise_level", "audio", "raw_mse_by_noise_level"}
