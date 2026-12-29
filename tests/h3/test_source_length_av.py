# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import io
import json
import sys
import time
import types
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")

from sparkstreamer.backends.minimax_h3 import av_layout
from sparkstreamer.backends.minimax_h3.av_layout import (
    audio_chunk_ids,
    audio_latents_for_chunks,
    audio_window_start,
    build_av_rollout_plan,
    build_stage1_av_layout,
)
from sparkstreamer.backends.minimax_h3.config import validate_h3_config
from sparkstreamer.backends.minimax_h3.full_inference import (
    audio_decode_latents,
    av_source_rollout,
    chunk_causal_audio,
)
from sparkstreamer.backends.minimax_h3.full_length import full_length_geometry
from sparkstreamer.backends.minimax_h3.lora import H3_LORA_SUFFIXES, SparkARLoRARuntime
from sparkstreamer.backends.minimax_h3.sgf_plus import SparkARSGFPlusConfig, attach_context_rola, enable_h3_sgf_plus
from sparkstreamer.backends.minimax_h3.sgf_rollout_av import av_rollout_plan, h3_sgf_rollout_av
from sparkstreamer.errors import ConfigurationError

from . import test_stage1_av
from .test_stage1_av import LAG, _batch, _example, _stage2_av_core

TARGET_BLOCKS = ("transformer_blocks.0", "transformer_blocks.1", "token_refiner.refiner_blocks.0")
CONFIG = {
    "train": {"audio_lag_latents": LAG, "audio_window_rule": "time_trim", "audio_layout": "chunk_causal"},
    "inference": {},
    "model": {"latent_height": 8, "latent_width": 8},
}


def _old_audio_rows(num_chunks: int, lag: int):
    latents = audio_latents_for_chunks(num_chunks, lag_latents=lag)
    chunk_of = audio_chunk_ids(latents, lag_latents=lag)
    order, row_latent, bounds = [], [], [0]
    for chunk in range(num_chunks):
        js = np.flatnonzero(chunk_of == chunk)
        for channel in range(2):
            order.append(channel * latents + js)
            row_latent.append(js)
        bounds.append(bounds[-1] + 2 * js.size)
    order, row_latent = np.concatenate(order), np.concatenate(row_latent)
    trimmed, trim_bounds = [], [0]
    region = np.arange(order.size)
    for chunk in range(num_chunks):
        rows = region[bounds[chunk] : bounds[chunk + 1]]
        kept = rows[row_latent[rows] >= audio_window_start(chunk)]
        trimmed.append(kept)
        trim_bounds.append(trim_bounds[-1] + kept.size)
    return order, row_latent, tuple(bounds), np.concatenate(trimmed), tuple(trim_bounds), latents


@pytest.mark.parametrize("num_chunks", [1, 6, 10, 58, 200])
def test_shared_audio_rows_equal_the_previous_per_chunk_loop(num_chunks) -> None:
    rows = av_layout._audio_region(num_chunks, lag_latents=LAG)
    order, row_latent, bounds, trim, trim_bounds, latents = _old_audio_rows(num_chunks, LAG)
    assert np.array_equal(rows.order, order) and np.array_equal(rows.row_latent, row_latent)
    assert rows.bounds == bounds and rows.trim_bounds == trim_bounds and rows.latents == latents
    assert np.array_equal(rows.trim_indices, trim)


@pytest.mark.parametrize("num_latents", [5, 30, 50, 75])
def test_rollout_plan_holds_the_replay_layouts_audio_fields(num_latents) -> None:
    tags = [1, 1, 1, 0, 0, 1]
    layout = build_stage1_av_layout(tags, num_latents, 8, 8, audio_lag_latents=LAG)
    plan = build_av_rollout_plan(tags, num_latents, 8, 8, audio_lag_latents=LAG)
    assert np.array_equal(plan.position_ids[plan.clean_audio_indices], layout.position_ids[layout.clean_audio_indices])
    for name in (
        "audio_row_chunk",
        "audio_row_latent",
        "audio_row_order",
        "audio_region_indices",
        "audio_trim_indices",
    ):
        assert np.array_equal(getattr(plan, name), getattr(layout, name)), name
    for name in ("audio_chunk_bounds", "audio_trim_chunk_bounds", "num_audio_latents", "num_audio_region_rows"):
        assert getattr(plan, name) == getattr(layout, name), name
    moved = plan.to("cpu")
    assert isinstance(moved.audio_region_indices, torch.Tensor) and moved.audio_chunk_bounds == plan.audio_chunk_bounds


def test_rollout_plan_scales_to_long_videos() -> None:
    plan = build_av_rollout_plan([1] * 20, 5 * 720, 48, 84, audio_lag_latents=LAG)
    assert len(plan.audio_chunk_bounds) == 721
    assert plan.num_audio_latents == audio_latents_for_chunks(720, lag_latents=LAG)
    with pytest.raises(ValueError, match="whole video chunks"):
        build_av_rollout_plan([1], 52, 48, 84, audio_lag_latents=LAG)


def test_decoded_audio_covers_the_decoded_frames() -> None:
    assert audio_decode_latents(full_length_geometry(158)) == 263
    for frames in (81, 158, 209, 960, 1441):
        geometry = full_length_geometry(frames)
        count = audio_decode_latents(geometry)
        available = audio_latents_for_chunks(geometry.rollout_latents // 5, lag_latents=LAG)
        assert count <= available and count * 3 >= 5 * geometry.source_frames - 3


def _student(*, plus: bool, heads: int | None = None, dense_chunks: int = 2):
    if heads is not None:
        test_stage1_av.HEADS = heads
    model = test_stage1_av._tiny_model(rola=True, dense_chunks=dense_chunks)
    model.requires_grad_(False)
    if plus:
        attach_context_rola(model)
    targets = tuple(sorted(f"{block}.{suffix}" for block in TARGET_BLOCKS for suffix in H3_LORA_SUFFIXES))
    wrapped = peft.get_peft_model(
        model,
        peft.LoraConfig(r=8, lora_alpha=8, lora_dropout=0.0, target_modules=list(targets), bias="none"),
        adapter_name="default",
        autocast_adapter_dtype=False,
    )
    torch.manual_seed(3)
    with torch.no_grad():
        for name, parameter in wrapped.named_parameters():
            if "lora_" in name:
                parameter.normal_(0.0, 0.05)
    wrapped.double()
    standard = peft.get_peft_model_state_dict(
        wrapped, state_dict=wrapped.state_dict(keep_vars=True), adapter_name="default"
    )
    lora = SparkARLoRARuntime(
        model=wrapped,
        targets=targets,
        parameter_by_key=OrderedDict((key, standard[key]) for key in sorted(standard)),
        peft_config=wrapped.peft_config["default"],
        peft_module=peft,
        base_identity={"tiny": True},
        rank=8,
        alpha=8,
    )
    names = sorted(name for name, _ in wrapped.named_parameters() if ".attn.rola." in name)
    for name in names:
        lora.parameter_by_key[name] = wrapped.get_parameter(name)
    lora.rola_keys, lora.rola = tuple(names), {"schema": "tiny"}
    if plus:
        enable_h3_sgf_plus(lora, model, SparkARSGFPlusConfig(enabled=True))
        with torch.no_grad():
            for key in lora.parameter_by_key:
                if ".context." in key or ".rola_context." in key:
                    lora.parameter_by_key[key].add_(0.03 * torch.randn_like(lora.parameter_by_key[key]))
    return model.eval(), lora


def _values(frames: int, seed: int = 4):
    geometry = full_length_geometry(frames)
    generator = torch.Generator().manual_seed(seed)
    count = geometry.rollout_latents
    rotation, _ = torch.linalg.qr(torch.randn(count, 3, 3, generator=generator, dtype=torch.float64))
    views = torch.eye(4).repeat(count, 1, 1)
    views[:, :3, :3] = rotation.float()
    views[:, :3, 3] = 0.3 * torch.randn(count, 3, generator=generator)
    views[0] = torch.eye(4)
    values = dict(
        prompt_embeds=torch.randn(6, 64, generator=generator),
        text_token_tags=torch.tensor([1, 1, 1, 0, 0, 1]),
        anchor_latents=torch.randn(24, 1, 8, 8, generator=generator),
        viewmats=views,
        K=torch.eye(3).repeat(count, 1, 1),
    )
    return values, geometry


def _flash(monkeypatch=None):
    if monkeypatch is not None:
        test_stage1_av._flash_stub(monkeypatch)
        return

    def flash_attn_func(q, k, v, dropout_p=0.0, causal=False, deterministic=False):
        return test_stage1_av._sdpa(q, k, v)

    sys.modules["flash_attn"] = types.SimpleNamespace(flash_attn_func=flash_attn_func)


@pytest.mark.parametrize("plus", [False, True])
def test_158_frames_reproduce_the_stage2_av_sampler(monkeypatch, plus) -> None:
    _flash(monkeypatch)
    model, _ = _student(plus=plus)
    batch = _batch()
    video, audio = _stage2_av_core(model).generate(batch, noise_seed=21, num_inference_steps=4)
    views = torch.cat((batch.camera_viewmats, batch.camera_viewmats[-1:].expand(3, -1, -1)))
    values = dict(
        prompt_embeds=batch.prompt_embeds,
        text_token_tags=batch.text_token_tags,
        anchor_latents=batch.anchor_latents,
        viewmats=views,
        K=torch.eye(3).repeat(50, 1, 1),
    )
    geometry = full_length_geometry(158)
    rollout = av_source_rollout(
        model,
        values,
        geometry,
        config=CONFIG,
        device=torch.device("cpu"),
        generator=torch.Generator().manual_seed(21),
        sp_enabled=False,
    )
    assert torch.equal(rollout.cache_target[:, :, : geometry.decode_latents], video)
    assert torch.equal(rollout.audio_target[0, ..., : audio_decode_latents(geometry)], audio)


def test_inference_use_rola_reaches_denoise_and_commit(monkeypatch) -> None:
    from sparkstreamer.backends.minimax_h3 import sgf_rollout_av as rollout_module

    _flash(monkeypatch)
    model, _ = _student(plus=True)
    batch = _batch()
    views = torch.cat((batch.camera_viewmats, batch.camera_viewmats[-1:].expand(3, -1, -1)))
    values = dict(
        prompt_embeds=batch.prompt_embeds,
        text_token_tags=batch.text_token_tags,
        anchor_latents=batch.anchor_latents,
        viewmats=views,
        K=torch.eye(3).repeat(50, 1, 1),
    )
    original, seen = rollout_module.av_rollout_forward, []

    def recording(*args, commit=False, use_rola=True, **kwargs):
        seen.append((commit, use_rola))
        return original(*args, commit=commit, use_rola=use_rola, **kwargs)

    monkeypatch.setattr(rollout_module, "av_rollout_forward", recording)
    for flag in (False, True):
        seen.clear()
        av_source_rollout(
            model,
            values,
            full_length_geometry(158),
            config={**CONFIG, "inference": {"use_rola": flag}},
            device=torch.device("cpu"),
            generator=torch.Generator().manual_seed(21),
            sp_enabled=False,
        )
        assert {commit for commit, _ in seen} == {False, True}
        assert {use_rola for _, use_rola in seen} == {flag}


def test_a_long_rollout_starts_exactly_like_the_50_latent_rollout(monkeypatch) -> None:
    _flash(monkeypatch)
    model, _ = _student(plus=True)
    core = _stage2_av_core(model)
    generator = torch.Generator().manual_seed(9)
    with torch.no_grad():
        short_inputs = core.prepare_inputs(_batch(), generator=generator)
    plan = av_rollout_plan(short_inputs.text_tags, 8, 8, lag_latents=LAG, num_latents=70, device="cpu")
    draws = torch.Generator().manual_seed(5)
    audio = torch.randn(1, 2, 32, plan.num_audio_latents, generator=draws)
    video = torch.randn(1, 24, 70, 8, 8, generator=draws)
    extra = torch.linalg.qr(torch.randn(20, 3, 3, generator=draws, dtype=torch.float64))[0].float()
    views = torch.eye(4).repeat(1, 20, 1, 1)
    views[0, :, :3, :3] = extra
    long_inputs = replace(
        short_inputs,
        plan=plan,
        camera_viewmats=torch.cat((short_inputs.camera_viewmats, views), 1),
        camera_K=torch.cat((short_inputs.camera_K, short_inputs.camera_K[:, -1:].expand(-1, 20, -1, -1)), 1),
        layouts={},
    )
    short_audio = short_inputs.plan.num_audio_latents
    short = h3_sgf_rollout_av(
        student=model,
        inputs=short_inputs,
        video_noise=video[:, :, :50],
        audio_noise=audio[..., :short_audio],
        exit_index=3,
        generator=torch.Generator().manual_seed(6),
    )
    long = h3_sgf_rollout_av(
        student=model,
        inputs=long_inputs,
        video_noise=video,
        audio_noise=audio,
        exit_index=3,
        generator=torch.Generator().manual_seed(6),
        inference_full_length=True,
    )
    assert long.cache_target.shape[2] == 70 and long.audio_target.shape[-1] == plan.num_audio_latents
    assert torch.equal(long.cache_target[:, :, :50], short.cache_target)
    assert torch.equal(long.audio_target[..., :short_audio], short.audio_target)
    assert torch.isfinite(long.cache_target).all() and torch.isfinite(long.audio_target).all()
    assert long.cache_target[:, :, 50:].abs().mean() > 0.1


def test_full_length_av_rollout_rejects_what_it_cannot_sample(monkeypatch) -> None:
    _flash(monkeypatch)
    model, _ = _student(plus=False)
    values, geometry = _values(209)
    kwargs = dict(config=CONFIG, device=torch.device("cpu"), sp_enabled=False)
    bad = dict(values, viewmats=values["viewmats"][:-1])
    with pytest.raises(ValueError, match="one camera per rollout latent"):
        av_source_rollout(model, bad, geometry, generator=torch.Generator().manual_seed(1), **kwargs)
    core = _stage2_av_core(model)
    with torch.no_grad():
        inputs = core.prepare_inputs(_batch(), generator=torch.Generator().manual_seed(1))
    noise = dict(video_noise=torch.zeros(1, 24, 50, 8, 8), audio_noise=torch.zeros(1, 2, 32, inputs.plan.num_audio_latents))
    with pytest.raises(ValueError, match="exit_index=3"):
        h3_sgf_rollout_av(student=model, inputs=inputs, exit_index=2, inference_full_length=True, **noise)
    with pytest.raises(ValueError, match="own history"):
        h3_sgf_rollout_av(student=model, inputs=inputs, exit_index=3, relay_steps=1, inference_full_length=True, **noise)
    with pytest.raises(ValueError, match="inference-only"):
        h3_sgf_rollout_av(student=model, inputs=inputs, exit_index=3, output_device="cpu", **noise)


def _steprelay_worker(rank, store):
    from datetime import timedelta

    import torch.distributed as dist

    from sparkstreamer.backends.minimax_h3.distributed import init_sequence_parallel

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        init_sequence_parallel(1)
        _flash()
        # This model promotes FP32 noise to FP64 at the first denoising step.
        # Inter-stage receives must use the prediction dtype.
        model, _ = _student(plus=True, heads=2)
        values, geometry = _values(107)

        def sample(stages):
            return av_source_rollout(
                model, values, geometry, config={**CONFIG, "inference": {"steprelay_stages": stages}},
                device="cpu", generator=torch.Generator().manual_seed(22), sp_enabled=False,
            )

        native, result = sample(1), sample(2)
        assert torch.equal(native.cache_target[:, :, :5], result.cache_target[:, :, :5])
        assert torch.equal(native.audio_target[..., :16], result.audio_target[..., :16])
        for tensor in (result.cache_target, result.audio_target):
            assert tensor.dtype == torch.float64 and torch.isfinite(tensor).all()
            other = tensor.clone()
            dist.broadcast(other, src=1)
            assert torch.equal(tensor, other)
    finally:
        dist.destroy_process_group()


def test_steprelay_sgf_plus_with_native_writer(tmp_path, monkeypatch):
    pytest.importorskip("steprelay")
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo unavailable")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    torch.multiprocessing.spawn(_steprelay_worker, args=((tmp_path / "store").as_uri(),), nprocs=2)


SP_FRAMES = 209


def _long_rollout(*, plus: bool, sp: bool):
    model, _ = _student(plus=plus, heads=8)
    values, geometry = _values(SP_FRAMES)
    rollout = av_source_rollout(
        model,
        values,
        geometry,
        config=CONFIG,
        device=torch.device("cpu"),
        generator=torch.Generator().manual_seed(7),
        sp_enabled=sp,
        output_device="cpu",
    )
    return rollout.cache_target, rollout.audio_target


def _sp8_worker(rank: int, store: str, queue, plus: bool) -> None:
    import torch.distributed as dist

    dist.init_process_group("gloo", store=dist.FileStore(store, 8), rank=rank, world_size=8)
    import sparkstreamer.backends.minimax_h3.distributed as distributed

    def register_sequence_length(local_length: int):
        current = distributed.state()
        value = torch.tensor([int(local_length)], dtype=torch.int64)
        values = [torch.empty_like(value) for _ in range(current.sp_size)]
        dist.all_gather(values, value, group=current.sp_group)
        current.sequence_lengths = tuple(int(item.item()) for item in values)
        return current.sequence_lengths

    distributed.register_sequence_length = register_sequence_length
    distributed.init_sequence_parallel(8)
    _flash()
    torch.set_num_threads(1)
    video, audio = _long_rollout(plus=plus, sp=True)
    lengths = distributed.state().sequence_lengths
    assert len(lengths) == 8 and 0 < max(lengths) < sum(lengths), lengths
    if rank == 0:
        buffer = io.BytesIO()
        torch.save([video.clone(), audio.clone()], buffer)
        queue.put(buffer.getvalue())
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.parametrize("plus", [False, True])
def test_sp8_long_av_rollout_equals_one_process(tmp_path, monkeypatch, plus) -> None:
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo unavailable")
    import sparkstreamer.backends.minimax_h3.distributed as distributed

    monkeypatch.setattr(distributed, "_STATE", distributed.SparkARDistributedState())
    monkeypatch.setattr(test_stage1_av, "HEADS", test_stage1_av.HEADS)
    _flash(monkeypatch)
    reference = _long_rollout(plus=plus, sp=False)
    queue = torch.multiprocessing.get_context("spawn").Queue()
    workers = torch.multiprocessing.start_processes(
        _sp8_worker,
        args=(str(tmp_path / "gloo-store"), queue, plus),
        nprocs=8,
        join=False,
        start_method="spawn",
    )
    deadline = time.monotonic() + 900
    payload = None
    while not workers.join(timeout=1):
        if payload is None and not queue.empty():
            payload = queue.get()
        if time.monotonic() > deadline:
            for process in workers.processes:
                process.kill()
            pytest.fail("SP8 workers timed out")
    if payload is None:
        payload = queue.get(timeout=30)
    video, audio = torch.load(io.BytesIO(payload))
    assert video.shape == reference[0].shape == (1, 24, 65, 8, 8)
    torch.testing.assert_close(video, reference[0], rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(audio, reference[1], rtol=1e-9, atol=1e-9)


EXAMPLES = ("infer-causal-few-rola-d2-dmd-cd-source-length-sp8.yaml", "infer-causal-few-rola-d2-dmd-cd-sgfplus-source-length-sp8.yaml")


@pytest.mark.parametrize("name", EXAMPLES)
def test_stage5_source_length_examples_validate(name) -> None:
    config = _example(name)
    assert validate_h3_config(config).sequence_parallel_size == 8
    assert chunk_causal_audio(config) and config["inference"]["length_policy"] == "source"
    four = _example(name)
    four["distributed"]["world_size"] = four["distributed"]["sequence_parallel_size"] = 4
    assert validate_h3_config(four).sequence_parallel_size == 4
    one = _example(name)
    one["distributed"]["world_size"] = one["distributed"]["sequence_parallel_size"] = 1
    assert validate_h3_config(one).sequence_parallel_size == 1
    two = _example(name)
    two["distributed"]["world_size"] = 8
    two["distributed"]["sequence_parallel_size"] = 4
    with pytest.raises(ConfigurationError, match="SP1/SP4/SP8"):
        validate_h3_config(two)


def test_stage5_source_length_arms_differ_only_by_the_switch() -> None:
    plain, plus = (_example(name) for name in EXAMPLES)
    assert plus["model"].pop("sgf_plus") == {"enabled": True, "split_rola": True, "condition_role": "per_role"}
    for config in (plain, plus):
        config.pop("name")
        config["checkpoint"].pop("resume_from")
        config["runtime"].pop("output_dir")
    assert plain == plus
    fixed = _example("infer-causal-few-rola-d2-dmd-cd-158f-sp4.yaml")
    assert {key: value for key, value in fixed["train"].items()} == plain["train"]
    assert fixed["model"] == plain["model"]


def test_source_length_audio_needs_the_chunk_causal_student() -> None:
    config = load_video_only_source_length()
    config["validation"]["generate_audio"] = True
    with pytest.raises(ConfigurationError, match="chunk_causal"):
        validate_h3_config(config)


def load_video_only_source_length():
    config = _example("infer-causal-few-rola-d2-dmd-cd-source-length-sp8.yaml")
    config["train"]["audio_layout"] = "prefix"
    for key in ("audio_lag_latents", "audio_tail", "audio_window_rule", "audio_dmd"):
        config["train"].pop(key, None)
    config["train"]["audio_condition_policy"] = "silence_per_step"
    config["validation"]["generate_audio"] = False
    return config


def test_both_arms_share_the_condition_cache_and_not_the_results() -> None:
    from sparkstreamer.backends.minimax_h3.source_length_cache import preparation_identity, result_identity

    plain, plus = (_example(name) for name in EXAMPLES)
    row = {"key": "case", "dataset": "set", "num_frames": 300, "fps": 24.0, "height": 768, "width": 1344}

    def args(config):
        return SimpleNamespace(
            config=config, dataset_root="/data", work_dir="/work", weight_source="ema", fps_policy="source"
        )

    assert preparation_identity(row, args(plain)) == preparation_identity(row, args(plus))
    video_only = load_video_only_source_length()
    assert preparation_identity(row, args(video_only)) == preparation_identity(row, args(plain))
    other = _example(EXAMPLES[0])
    other["model"]["checkpoint_path"] = "/other/base"
    assert preparation_identity(row, args(other)) != preparation_identity(row, args(plain))
    condition = {"preparation_identity": "p", "condition_sha256": "c"}
    common = dict(checkpoint_sha256="k", silence_sha256="s", seed=1)
    base = result_identity(args(plain), condition, **common)
    assert result_identity(args(plain), condition, generation=None, **common) == base
    assert result_identity(args(plain), condition, generation={"sgf_plus": None}, **common) != base
    assert result_identity(args(plain), condition, generation={"sgf_plus": {"v": 1}}, **common) != result_identity(
        args(plain), condition, generation={"sgf_plus": None}, **common
    )


def test_resuming_an_av_result_checks_its_audio_files(tmp_path) -> None:
    from sparkstreamer.backends.minimax_h3.source_length_cache import file_sha256, verify_completed_result

    for suffix in (".mp4", ".compare.mp4", ".storyboard.jpg", ".wav", ".av.mp4"):
        (tmp_path / ("case" + suffix)).write_bytes(suffix.encode())
    receipt = dict(
        result_identity="id",
        source_row={},
        output_sha256=file_sha256(tmp_path / "case.mp4"),
        compare_sha256=file_sha256(tmp_path / "case.compare.mp4"),
        storyboard_sha256=file_sha256(tmp_path / "case.storyboard.jpg"),
        audio_generated=True,
        audio_sha256=file_sha256(tmp_path / "case.wav"),
        av_sha256=file_sha256(tmp_path / "case.av.mp4"),
    )
    manifest = tmp_path / "case.json"
    manifest.write_text(json.dumps(receipt))
    verify_completed_result(manifest, expected_identity="id", save_latents=False)
    (tmp_path / "case.av.mp4").write_bytes(b"changed")
    with pytest.raises(ValueError, match="case.av.mp4"):
        verify_completed_result(manifest, expected_identity="id", save_latents=False)
    Path(tmp_path / "case.av.mp4").unlink()
    with pytest.raises(ValueError, match="case.av.mp4"):
        verify_completed_result(manifest, expected_identity="id", save_latents=False)


class _FakeAudioVAE:

    hop_length = 800
    config = SimpleNamespace(sampling_rate=32000, latents_mean=[0.0] * 32, latents_std=[1.0] * 32)

    def decode(self, latents, return_dict=False):
        channels, _, count = latents.shape
        t = torch.arange(count * self.hop_length, dtype=torch.float32) / 32000
        level = latents[:, 0].repeat_interleave(self.hop_length, dim=-1).clamp(-1, 1) * 0.1
        return (level.unsqueeze(1) + 0.2 * torch.sin(2 * torch.pi * 440 * t),)


def test_write_av_muxes_the_generated_audio_at_24_fps(tmp_path) -> None:
    pytest.importorskip("decord")
    imageio = pytest.importorskip("imageio.v2")
    from sparkstreamer.backends.minimax_h3.full_inference import write_av

    geometry = full_length_geometry(81)
    video = tmp_path / "case.mp4"
    frames = [np.full((64, 96, 3), 8 * (i % 30), dtype=np.uint8) for i in range(geometry.source_frames)]
    imageio.mimwrite(str(video), frames, fps=16, quality=8, macro_block_size=1)
    count = audio_decode_latents(geometry)
    plan = build_av_rollout_plan([1], geometry.rollout_latents, 8, 8, audio_lag_latents=LAG)
    latents = torch.randn(1, 2, 32, plan.num_audio_latents)
    info = write_av(_FakeAudioVAE(), latents, geometry, video, tmp_path, "case", "cpu")
    assert info["audio_decode_latents"] == count == 150
    assert info["audio_seconds"] == pytest.approx(count * 0.025)
    assert info["av_seconds"] == pytest.approx(81 / 24)
    import wave

    with wave.open(str(tmp_path / "case.wav")) as audio:
        assert (audio.getnchannels(), audio.getframerate(), audio.getnframes()) == (2, 32000, count * 800)
    with pytest.raises(ValueError, match="does not cover"):
        write_av(_FakeAudioVAE(), latents[0], geometry, video, tmp_path, "case", "cpu")
