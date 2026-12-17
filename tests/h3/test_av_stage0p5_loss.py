# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from sparkstreamer.backends.minimax_h3.artifacts import SparkARArtifactBatch
from sparkstreamer.backends.minimax_h3.codec import H3_AV_PREENCODE_VERSION
from sparkstreamer.backends.minimax_h3.config import validate_h3_config
from sparkstreamer.backends.minimax_h3.layout import patchify_video
from sparkstreamer.backends.minimax_h3.runtime import SparkARTrainingRuntime
from sparkstreamer.backends.minimax_h3.stage0p5 import SparkARStage0p5Core
from sparkstreamer.config import load_config
from sparkstreamer.errors import ConfigurationError

torch = pytest.importorskip("torch")
F = torch.nn.functional
ROOT = Path(__file__).resolve().parents[2]


class _CoupledH3(torch.nn.Module):

    def __init__(self) -> None:
        super().__init__()
        self.video_scale = torch.nn.Parameter(torch.tensor(0.75))
        self.audio_scale = torch.nn.Parameter(torch.tensor(-0.5))

    def forward(
        self,
        *,
        hidden_states: Any,
        audio_hidden_states: Any,
        encoder_hidden_states: Any,
        timestep: Any,
        cam_viewmats: Any,
        return_dict: bool,
        **_layout: Any,
    ) -> tuple[Any, Any]:
        assert return_dict is False
        condition = (
            audio_hidden_states.float().mean()
            + encoder_hidden_states.float().mean()
            + timestep.float().mean()
            + cam_viewmats.float().mean()
        )
        video = hidden_states * self.video_scale + condition
        audio = audio_hidden_states * self.audio_scale + hidden_states.float().mean()
        return video, audio


def _silence() -> Any:
    generator = torch.Generator().manual_seed(11)
    return torch.randn((2, 32, 263), generator=generator).to(torch.bfloat16)


def _batch(*, audio: Any = None, present: bool | None = None) -> SparkARArtifactBatch:
    generator = torch.Generator().manual_seed(5)
    views = torch.eye(4).repeat(47, 1, 1)
    views[:, 0, 3] = torch.linspace(0.0, 2.0, 47)
    K = torch.eye(3).repeat(47, 1, 1)
    K[:, :2, 2] = 0.5
    return SparkARArtifactBatch(
        sample_id="unit/sample",
        start_frame=0,
        plan_fingerprint="plan",
        target_latents=torch.randn((24, 47, 48, 84), generator=generator).to(torch.bfloat16),
        anchor_latents=torch.randn((24, 1, 48, 84), generator=generator).to(torch.bfloat16),
        prompt_embeds=torch.randn((6, 5120), generator=generator).to(torch.bfloat16),
        text_token_tags=torch.tensor([1, 1, 0, 0, 1, 1], dtype=torch.int64),
        source_frame_indices=torch.arange(158, dtype=torch.int64),
        camera_viewmats=views,
        camera_K=K,
        source_fps=24.0,
        audio_latents=audio,
        audio_present=present,
    )


def _core() -> SparkARStage0p5Core:
    return SparkARStage0p5Core(_CoupledH3(), _silence(), torch.device("cpu"))


def _released_forward_loss(core: SparkARStage0p5Core, batch: Any, *, noise_seed: int | None) -> Any:

    generator = (
        None
        if noise_seed is None
        else torch.Generator(device=core.device).manual_seed(int(noise_seed))
    )
    clean = batch.target_latents.to(core.device, dtype=torch.float32, non_blocking=True).unsqueeze(
        0
    )
    anchor = batch.anchor_latents.to(core.device, dtype=torch.float32, non_blocking=True).unsqueeze(
        0
    )
    prompt = batch.prompt_embeds.to(core.device, dtype=torch.bfloat16, non_blocking=True).unsqueeze(
        0
    )
    tags = batch.text_token_tags.to(core.device, dtype=torch.long)
    layout = core.layout(tags)
    viewmats, K, frame_ids = core._camera(batch, layout)
    anchor_noise = torch.randn(
        anchor.shape, generator=generator, device=core.device, dtype=torch.float32
    )
    audio_clean = core.audio_rows()
    audio_noise = torch.randn(
        audio_clean.shape, generator=generator, device=core.device, dtype=torch.float32
    )
    audio_t = core.shifted_timestep(generator, shift=3.0, device=core.device)
    video_noise = torch.randn(
        clean.shape, generator=generator, device=core.device, dtype=torch.float32
    )
    video_t = core.shifted_timestep(generator, shift=12.0, device=core.device)
    anchor_t = torch.tensor(0.999, device=core.device, dtype=anchor.dtype)
    anchor_noisy = anchor_t * anchor + (1.0 - anchor_t) * anchor_noise
    audio_noisy = audio_t * audio_clean + (1.0 - audio_t) * audio_noise
    video_noisy = video_t * clean + (1.0 - video_t) * video_noise
    video_rows = torch.cat((patchify_video(anchor_noisy), patchify_video(video_noisy)), dim=1)
    target_rows = patchify_video(clean - video_noise)
    times, inverse = core._row_times(layout, video_t, audio_t, core.device)
    video, _audio = core.model(
        hidden_states=video_rows,
        audio_hidden_states=audio_noisy,
        encoder_hidden_states=prompt,
        timestep=times,
        timestep_indices=inverse,
        token_tags=layout.token_tags,
        position_ids=layout.position_ids,
        video_indices=layout.video_indices,
        audio_indices=layout.audio_indices,
        text_indices=layout.text_indices,
        attention_mask=None,
        fused_prope=True,
        prope_token_indices=layout.camera_video_indices,
        prope_frame_ids=frame_ids,
        cam_viewmats=viewmats,
        cam_K=K,
        stage0p5_sequence_parallel=False,
        return_dict=False,
    )
    prediction = video[:, layout.target_video_output_slice]
    return F.mse_loss(prediction.float(), target_rows.float())


def _loss_and_grads(core: SparkARStage0p5Core, call: Any) -> tuple[Any, list[Any]]:
    core.model.zero_grad(set_to_none=True)
    loss = call()
    loss.backward()
    grads = [
        torch.zeros(()) if parameter.grad is None else parameter.grad.clone()
        for parameter in core.model.parameters()
    ]
    return loss.detach(), grads


@pytest.mark.parametrize("noise_seed", (0, 1, 1234))
def test_v1_loss_is_bitwise_identical_to_the_released_objective(noise_seed: int) -> None:
    core = _core()
    batch = _batch()
    assert batch.audio_latents is None and batch.audio_present is None

    reference, reference_grads = _loss_and_grads(
        core, lambda: _released_forward_loss(core, batch, noise_seed=noise_seed)
    )
    loss, grads = _loss_and_grads(core, lambda: core.forward_loss(batch, noise_seed=noise_seed))
    total, total_grads = _loss_and_grads(
        core,
        lambda: core.forward_losses(batch, noise_seed=noise_seed, audio_loss_weight=0.0).total,
    )
    assert torch.equal(loss, reference)
    assert torch.equal(total, reference)
    for left, middle, right in zip(reference_grads, grads, total_grads, strict=True):
        assert torch.equal(left, middle)
        assert torch.equal(left, right)


def test_v1_training_rng_stream_matches_the_released_objective() -> None:
    core = _core()
    batch = _batch()
    torch.manual_seed(77)
    reference = _released_forward_loss(core, batch, noise_seed=None).detach()
    after_reference = torch.get_rng_state()
    torch.manual_seed(77)
    loss = core.forward_loss(batch, noise_seed=None).detach()
    assert torch.equal(loss, reference)
    assert torch.equal(torch.get_rng_state(), after_reference)


@pytest.mark.parametrize("weight", (0.0, 0.5))
def test_av1_silence_rows_reproduce_the_v1_video_loss(weight: float) -> None:
    core = _core()
    reference = _released_forward_loss(core, _batch(), noise_seed=3).detach()
    silent = _batch(audio=_silence(), present=False)
    losses = core.forward_losses(silent, noise_seed=3, audio_loss_weight=weight)
    assert torch.equal(losses.video.detach(), reference)
    assert torch.equal(losses.total.detach(), reference)
    if weight == 0.0:
        assert losses.audio is None
    else:
        assert losses.audio_present is False
        assert float(losses.audio.detach()) == 0.0


def test_absent_audio_masks_the_loss_but_keeps_the_audio_head_in_the_graph() -> None:
    core = _core()
    silent = _batch(audio=_silence(), present=False)
    _loss, grads = _loss_and_grads(
        core, lambda: core.forward_losses(silent, noise_seed=4, audio_loss_weight=1.0).total
    )
    audio_scale = core.model.audio_scale
    assert audio_scale.grad is not None
    assert float(audio_scale.grad) == 0.0
    assert float(grads[0]) != 0.0


def test_present_audio_adds_the_weighted_flow_loss() -> None:
    core = _core()
    generator = torch.Generator().manual_seed(9)
    audio = torch.randn((2, 32, 263), generator=generator).to(torch.bfloat16)
    present = _batch(audio=audio, present=True)
    one = core.forward_losses(present, noise_seed=6, audio_loss_weight=1.0)
    two = core.forward_losses(present, noise_seed=6, audio_loss_weight=2.0)
    assert one.audio_present is True
    assert float(one.audio.detach()) > 0.0
    assert torch.equal(one.audio, two.audio)
    assert torch.equal(one.video, two.video)
    assert torch.equal(two.total, one.video + 2.0 * one.audio)
    silent = core.forward_losses(
        _batch(audio=_silence(), present=False), noise_seed=6, audio_loss_weight=1.0
    )
    assert not torch.equal(one.video, silent.video)

    _loss, _grads = _loss_and_grads(
        core, lambda: core.forward_losses(present, noise_seed=6, audio_loss_weight=1.0).total
    )
    assert float(core.model.audio_scale.grad) != 0.0


def test_forward_never_raises_on_data_content() -> None:
    core = _core()
    wrong = _silence().clone()
    wrong[0, 0, 0] += 1
    losses = core.forward_losses(
        _batch(audio=wrong, present=False), noise_seed=0, audio_loss_weight=1.0
    )
    assert float(losses.audio.detach()) == 0.0
    with pytest.raises(RuntimeError, match="require audio_present"):
        core.forward_losses(_batch(audio=_silence()), noise_seed=0, audio_loss_weight=0.0)


def test_positive_weight_requires_per_sample_audio() -> None:
    core = _core()
    with pytest.raises(RuntimeError, match="per-sample AudioVAE target latents"):
        core.forward_losses(_batch(), noise_seed=0, audio_loss_weight=0.5)
    with pytest.raises(ValueError, match="non-negative"):
        core.forward_losses(_batch(), noise_seed=0, audio_loss_weight=-1.0)


class _RecordingCore:
    def __init__(self) -> None:
        self.calls: list[tuple[str, float | None]] = []

    def forward_loss(self, batch: Any, *, noise_seed: int | None) -> Any:
        del batch, noise_seed
        self.calls.append(("forward_loss", None))
        return torch.tensor(2.0, requires_grad=True)

    def forward_losses(
        self,
        batch: Any,
        *,
        noise_seed: int | None,
        audio_loss_weight: float,
        audio_condition: str,
    ) -> Any:
        del batch, noise_seed
        self.calls.append(("forward_losses", audio_loss_weight, audio_condition))
        video = torch.tensor(2.0, requires_grad=True)
        present = getattr(self, "present", True)
        audio = (
            torch.tensor(0.25 if present else 0.0, requires_grad=True)
            if audio_loss_weight > 0
            else None
        )
        return SimpleNamespace(
            total=video + audio_loss_weight * audio if audio is not None else video,
            video=video,
            audio=audio,
            audio_present=present,
        )


def _runtime(weight: float, *, audio_visual: bool | None = None, condition: str = "data") -> Any:
    runtime = object.__new__(SparkARTrainingRuntime)
    runtime.audio_visual = weight > 0 if audio_visual is None else audio_visual
    runtime.audio_condition = condition if runtime.audio_visual else "silence"
    runtime.reads = []
    runtime.torch = SimpleNamespace(
        isfinite=torch.isfinite,
        tensor=torch.tensor,
        float64=torch.float64,
        cuda=SimpleNamespace(reset_peak_memory_stats=lambda device: None),
    )
    runtime.dist = SimpleNamespace(is_initialized=lambda: False)
    runtime.topology = SimpleNamespace(raw_world_size=4, raw_rank=0)
    runtime.device = torch.device("cpu")
    runtime.stage = "stage0p5"
    runtime.train_cfg = {"objective": "flow_matching"}
    runtime.audio_loss_weight = weight
    runtime.model = object()
    runtime.core = _RecordingCore()
    runtime._weights_id = "weights"
    runtime._next_batch = lambda: runtime.reads.append("local") or _batch()
    runtime._next_batch_collective = lambda: runtime.reads.append("collective") or _batch()
    runtime._noise_identity = lambda: (123, "digest")
    return runtime


def test_training_microbatch_keeps_the_released_call_when_audio_is_off() -> None:
    runtime = _runtime(0.0)
    result = runtime.train_microbatch(0, 1)
    assert runtime.core.calls == [("forward_loss", None)]
    assert runtime.reads == ["collective"]
    assert dict(result.losses) == {"flow_matching": 2.0}


def test_av1_training_reads_through_the_collective_preflight() -> None:
    runtime = _runtime(0.0, audio_visual=True)
    result = runtime.train_microbatch(0, 1)
    assert runtime.reads == ["collective"]
    assert runtime.core.calls == [("forward_losses", 0.0, "data")]
    assert dict(result.losses) == {"flow_matching": 2.0}


def test_av1_training_passes_the_configured_audio_condition() -> None:
    runtime = _runtime(0.0, audio_visual=True, condition="silence")
    runtime.train_microbatch(0, 1)
    assert runtime.core.calls == [("forward_losses", 0.0, "silence")]


def test_training_microbatch_reports_masked_audio_terms() -> None:
    runtime = _runtime(0.5)
    result = runtime.train_microbatch(0, 1)
    assert runtime.core.calls == [("forward_losses", 0.5, "data")]
    assert dict(result.losses) == {
        "flow_matching": 2.125,
        "video_flow_matching": 2.0,
        "audio_flow_matching": 0.25,
        "audio_present_fraction": 1.0,
    }


def test_logged_audio_loss_is_the_mean_over_samples_with_audio() -> None:
    runtime = _runtime(0.5)

    class FourRanks:

        @staticmethod
        def is_initialized() -> bool:
            return True

        @staticmethod
        def all_gather_object(values: Any, value: Any) -> None:
            values[:] = [value] * 4

        @staticmethod
        def all_reduce(values: Any) -> None:
            values += torch.tensor([0.75 + 0.0 + 0.0, 1.0, 3.0], dtype=torch.float64)

    runtime.dist = FourRanks()
    losses = dict(runtime.train_microbatch(0, 1).losses)
    assert losses["audio_flow_matching"] == pytest.approx((0.25 + 0.75) / 2)
    assert losses["audio_present_fraction"] == pytest.approx(2 / 4)


def test_logged_audio_loss_is_zero_when_no_sample_has_audio() -> None:
    runtime = _runtime(0.5)
    runtime.core.present = False
    losses = dict(runtime.train_microbatch(0, 1).losses)
    assert losses["audio_flow_matching"] == 0.0
    assert losses["audio_present_fraction"] == 0.0


@pytest.fixture(autouse=True)
def _run_roots(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", "/shared/run")
    monkeypatch.setenv("SPARKSTREAMER_VALIDATION_ROOT", "/local/validation")


def _stage0p5_config(version: str, weight: object, condition: object = None) -> dict[str, Any]:
    config = load_config(ROOT / "sparkstreamer/configs/stage0p5-av.yaml")
    values = config.mutable_copy()
    values["data"]["preencode_version"] = version
    values["data"]["silent_v1_rows"] = False
    values["train"].pop("audio_condition", None)
    values["train"].pop("stage0p5_av_scratch", None)
    values["train"]["gradient_accumulation_steps"] = 1
    values["train"]["global_batch_size"] = (
        values["distributed"]["world_size"] // values["distributed"]["sequence_parallel_size"]
    )
    values["train"]["optimizer"]["warmup_steps"] = 500
    values["checkpoint"]["ema"]["decay"] = 0.9999
    values["validation"].pop("stage0p5_loss", None)
    values["train"]["audio_loss_weight"] = weight
    if condition is not None:
        values["train"]["audio_condition"] = condition
    return values


def test_audio_condition_defaults_and_limits() -> None:
    from sparkstreamer.backends.minimax_h3.config import h3_audio_condition

    v1 = _stage0p5_config("h3.158f.v1", 0.0)
    av1 = _stage0p5_config(H3_AV_PREENCODE_VERSION, 0.0)
    assert "audio_condition" not in v1["train"]
    assert h3_audio_condition(v1["train"], preencode_version="h3.158f.v1") == "silence"
    assert h3_audio_condition(av1["train"], preencode_version=H3_AV_PREENCODE_VERSION) == "data"
    validate_h3_config(_stage0p5_config("h3.158f.v1", 0.0, "silence"))
    validate_h3_config(_stage0p5_config(H3_AV_PREENCODE_VERSION, 0.0, "silence"))
    validate_h3_config(_stage0p5_config(H3_AV_PREENCODE_VERSION, 0.5, "data"))
    with pytest.raises(ConfigurationError, match="audio_condition=data requires"):
        validate_h3_config(_stage0p5_config("h3.158f.v1", 0.0, "data"))
    with pytest.raises(ConfigurationError, match=r"requires train\.audio_condition=data"):
        validate_h3_config(_stage0p5_config(H3_AV_PREENCODE_VERSION, 0.5, "silence"))
    with pytest.raises(ConfigurationError, match=r"train\.audio_condition must be one of"):
        validate_h3_config(_stage0p5_config(H3_AV_PREENCODE_VERSION, 0.0, "noise"))


def test_silence_condition_on_av1_audio_is_the_released_objective() -> None:
    core = _core()
    reference = _released_forward_loss(core, _batch(), noise_seed=13).detach()
    audio = torch.randn((2, 32, 263), generator=torch.Generator().manual_seed(4))
    with_audio = _batch(audio=audio.to(torch.bfloat16), present=True)
    silence = core.forward_losses(
        with_audio, noise_seed=13, audio_loss_weight=0.0, audio_condition="silence"
    )
    data = core.forward_losses(
        with_audio, noise_seed=13, audio_loss_weight=0.0, audio_condition="data"
    )
    assert torch.equal(silence.total.detach(), reference)
    assert not torch.equal(data.total.detach(), reference)
    with pytest.raises(ValueError, match="requires audio_condition='data'"):
        core.forward_losses(
            with_audio, noise_seed=13, audio_loss_weight=0.5, audio_condition="silence"
        )


def test_audio_loss_weight_is_locked_to_zero_for_v1_data() -> None:
    validate_h3_config(_stage0p5_config("h3.158f.v1", 0.0))
    with pytest.raises(ConfigurationError, match=r"requires Stage0\.5 with"):
        validate_h3_config(_stage0p5_config("h3.158f.v1", 0.5))


def test_audio_loss_weight_is_free_for_av1_stage0p5() -> None:
    validate_h3_config(_stage0p5_config(H3_AV_PREENCODE_VERSION, 0.0))
    validate_h3_config(_stage0p5_config(H3_AV_PREENCODE_VERSION, 0.5))
    validate_h3_config(_stage0p5_config(H3_AV_PREENCODE_VERSION, 1))
    for bad in (-0.1, float("nan"), float("inf"), True, "0.5"):
        with pytest.raises(ConfigurationError, match="audio_loss_weight"):
            validate_h3_config(_stage0p5_config(H3_AV_PREENCODE_VERSION, bad))


def test_batch_replace_keeps_audio_fields() -> None:
    batch = _batch(audio=_silence(), present=False)
    moved = replace(batch, validation_slot=3)
    assert moved.audio_present is False and torch.equal(moved.audio_latents, batch.audio_latents)


def test_generation_conditions_on_silence_unless_asked_for_data() -> None:
    core = _core()
    v1 = _batch()
    audio = torch.randn((2, 32, 263), generator=torch.Generator().manual_seed(21))
    av1 = _batch(audio=audio.to(torch.bfloat16), present=True)
    released = core.generate(v1, noise_seed=5, num_inference_steps=4)
    assert torch.equal(
        core.generate(v1, noise_seed=5, num_inference_steps=4, audio_condition="silence"), released
    )
    assert torch.equal(core.generate(av1, noise_seed=5, num_inference_steps=4), released)
    conditioned = core.generate(av1, noise_seed=5, num_inference_steps=4, audio_condition="data")
    assert not torch.equal(conditioned, released)
    assert torch.equal(
        core.generate(v1, noise_seed=5, num_inference_steps=4, audio_condition="data"), released
    )
    with pytest.raises(ValueError, match="audio_condition"):
        core.generate(av1, noise_seed=5, num_inference_steps=4, audio_condition="noise")


class _GeneratingCore:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def generate(self, batch: Any, **kwargs: Any) -> str:
        self.calls.append(kwargs)
        return "video"

    def generate_joint(self, batch: Any, **kwargs: Any) -> tuple[str, str]:
        return "video", "audio"


@pytest.mark.parametrize(
    ("audio_visual", "condition", "joint", "expected"),
    (
        (False, "silence", False, None),
        (False, "silence", True, None),
        (True, "data", False, "data"),
        (True, "silence", False, "silence"),
        (True, "data", True, "generated"),
    ),
)
def test_validation_uses_and_records_the_training_audio_condition(
    audio_visual: bool, condition: str, joint: bool, expected: str | None
) -> None:
    runtime = object.__new__(SparkARTrainingRuntime)
    runtime.audio_visual = audio_visual
    runtime.audio_condition = condition
    runtime.core = _GeneratingCore()
    generate, recorded = runtime._validation_generator(joint)
    assert recorded == expected
    generate("batch", noise_seed=1, num_inference_steps=30)
    if joint:
        assert runtime.core.calls == []
    elif audio_visual:
        assert runtime.core.calls == [
            {"noise_seed": 1, "num_inference_steps": 30, "audio_condition": condition}
        ]
    else:
        assert runtime.core.calls == [{"noise_seed": 1, "num_inference_steps": 30}]


def _record_sp_broadcasts(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, ...]]:
    import sparkstreamer.backends.minimax_h3.stage0p5 as stage0p5

    shapes: list[tuple[int, ...]] = []
    monkeypatch.setattr(stage0p5, "is_sequence_parallel_enabled", lambda: True)
    monkeypatch.setattr(
        stage0p5, "broadcast_sp_tensor", lambda value: shapes.append(tuple(value.shape))
    )
    return shapes


def test_sp_rank_zero_broadcasts_audio_present_with_the_audio_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shapes = _record_sp_broadcasts(monkeypatch)
    core = _core()
    core.forward_losses(_batch(), noise_seed=0, audio_loss_weight=0.0)
    v1 = list(shapes)
    assert v1[6] == (1, 526, 32)
    shapes.clear()
    losses = core.forward_losses(
        _batch(audio=_silence(), present=False), noise_seed=0, audio_loss_weight=1.0
    )
    assert shapes[:7] == v1[:7]
    assert shapes[7] == ()
    assert shapes[8:] == v1[7:]
    assert losses.audio_present is False
