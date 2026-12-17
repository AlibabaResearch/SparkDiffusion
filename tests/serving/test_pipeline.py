# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import os
from dataclasses import replace

import pytest
import torch
from PIL import Image
from torch import nn

from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTArchConfig
from sparkstreamer.serving.cache import SparkARServingKVCache
from sparkstreamer.serving.vae import SparkARDecodeState
from sparkstreamer.serving.transformer import build_layout, patchify_video

os.environ["SPARKSTREAMER_WARMUP"] = "0"
from sparkstreamer.serving.pipeline import SparkARPipeline, _SparkARSession
from sparkstreamer.serving.pipeline import CAMERA_SCHEMA, PreparedHistory, load_history, parse_request
from sparkstreamer.serving.pipeline import stage2_timesteps
from vllm_omni.diffusion.worker.utils import StepRequestState
from vllm_omni.experimental.ar_diffusion.tick_protocol import ARDiffusionControlInput, ARDiffusionTickRequest
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _request():
    prompt = {"prompt": "A room", "multi_modal_data": {"image": Image.new("RGB", (32, 32))}}
    sampling = OmniDiffusionSamplingParams(
        height=32,
        width=32,
        num_frames=22,
        num_inference_steps=4,
        guidance_scale=1,
        seed=12,
        output_type="latent",
        extra_args={
            "camera": {
                "schema": CAMERA_SCHEMA,
                "c2w": torch.eye(4).repeat(22, 1, 1).tolist(),
                "intrinsics": torch.eye(3).tolist(),
            }
        },
    )
    return prompt, sampling


@pytest.mark.parametrize(
    "field,value",
    [
        ("num_outputs_per_prompt", 2),
        ("num_inference_steps", 5),
        ("timesteps", torch.tensor([1.0, 0.5])),
        ("sigmas", [1.0, 0.5]),
        ("timesteps", torch.empty(0)),
        ("sigmas", []),
        ("guidance_scale", 2),
        ("height", 64),
        ("height", 0),
        ("fps", 0),
        ("fps", float("nan")),
        ("output_type", "invalid"),
    ],
)
def test_rejects_unsupported_sampling(field, value):
    prompt, sampling = _request()
    setattr(sampling, field, value)
    with pytest.raises(ValueError, match="SparkStreamer"):
        parse_request(prompt, sampling, height=32, width=32)


def test_request_geometry_and_camera_validation():
    prompt, sampling = _request()
    request = parse_request(prompt, sampling, height=32, width=32)
    assert request.camera.geometry.decode_latents == 7
    assert request.camera.geometry.rollout_latents == 10
    assert request.camera.viewmats.device.type == "cpu"
    sampling.extra_args["camera"]["c2w"][2][0][0] = 2
    with pytest.raises(ValueError, match="rigid transforms"):
        parse_request(prompt, sampling, height=32, width=32)


@pytest.mark.parametrize(
    "schema,data_schema",
    [
        ("sparkstreamer.camera_trajectory.v0", None),
        ("sparkstreamer.camera_trajectory.v0", CAMERA_SCHEMA),
        (CAMERA_SCHEMA, CAMERA_SCHEMA),
    ],
)
def test_tick_camera_schema_cannot_be_overridden(schema, data_schema):
    prompt, sampling = _request()
    camera = dict(sampling.extra_args["camera"])
    del camera["schema"]
    if data_schema is not None:
        camera["schema"] = data_schema
    tick = ARDiffusionTickRequest(
        session_id="s",
        request_id="r",
        chunk_index=0,
        controls=(ARDiffusionControlInput(track="camera", schema=schema, data=camera),),
    )
    sampling.extra_args = tick.to_extra_args()
    with pytest.raises(ValueError, match="deprecated ticks are unsupported"):
        parse_request(prompt, sampling, height=32, width=32)


def test_tick_camera_schema_rejects_deprecated_control():
    prompt, sampling = _request()
    camera = dict(sampling.extra_args["camera"])
    del camera["schema"]
    tick = ARDiffusionTickRequest(
        session_id="s",
        request_id="r",
        chunk_index=0,
        controls=(ARDiffusionControlInput(track="camera", schema=CAMERA_SCHEMA, data=camera),),
    )
    sampling.extra_args = tick.to_extra_args()
    with pytest.raises(ValueError, match="deprecated ticks are unsupported"):
        parse_request(prompt, sampling, height=32, width=32)


def test_rejects_data_parallel_replicas(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "sparkstreamer.serving.pipeline.get_local_device", lambda: torch.device("cpu")
    )
    config = OmniDiffusionConfig(
        model=str(tmp_path),
        num_gpus=2,
        parallel_config=DiffusionParallelConfig(data_parallel_size=2),
    )
    with pytest.raises(ValueError, match="data_parallel_size=1"):
        SparkARPipeline(od_config=config)


class _Student(nn.Module):

    arch = MiniMaxH3DiTArchConfig(num_layers=2)

    def __init__(self):
        super().__init__()
        self.calls = []

    def predict_video(self, prompt, anchor, current, audio, layout, video_t, audio_t, context):
        self.calls.append((context.chunk_index, float(video_t), context.commit_cache))
        assert current.dtype == torch.float32
        for layer in range(2):
            history = context.cache.history(layer, context.chunk_index)
            if context.commit_cache:
                key = torch.nn.functional.pad(patchify_video(current).unsqueeze(2), (0, 32))
                context.cache.stage(layer, context.chunk_index, key, key + layer)
        offset = sum(float(k.mean()) for _, k, _ in history) * 0.001
        return current * 0.1 + video_t + offset


def _pipeline_and_session():
    prompt, sampling = _request()
    inputs = parse_request(prompt, sampling, height=32, width=32)
    pipe = SparkARPipeline.__new__(SparkARPipeline)
    nn.Module.__init__(pipe)
    pipe.height = pipe.width = 32
    pipe.device = torch.device("cpu")
    pipe._rank = 0
    pipe._ar_state = None
    pipe.transformer = _Student()
    generator = torch.Generator().manual_seed(12)
    noise = torch.randn((1, 24, 10, 2, 2), generator=generator)
    session = _SparkARSession(
        inputs=inputs,
        prompt=torch.zeros(2, 5120),
        anchor=torch.zeros(1, 1, 96),
        audio=torch.zeros(1, 526, 32),
        audio_t=torch.tensor(0.2),
        layout=build_layout(torch.tensor([1, 0]), latent_height=2, latent_width=2),
        generator=generator,
        initial_noise=noise,
        decode=SparkARDecodeState("s", max_frames=22),
        cache=SparkARServingKVCache(2),
    )
    pipe._sessions = {"s": session}
    return pipe, session, sampling


@torch.inference_mode()
def test_stepwise_sampler_matches_full_sampler_and_clean_commits():
    reference, rollout, _ = _pipeline_and_session()
    expected = []
    for _ in range(2):
        expected.append(reference._generate(rollout))
        rollout.next_chunk += 1
    pipe, session, sampling = _pipeline_and_session()
    state = StepRequestState("request", sampling)
    state.extra["solar_session_id"] = "s"
    state.total_chunks = 2
    state.chunk_num_steps = 4
    state.timesteps = stage2_timesteps().repeat(2)
    actual = []
    for index in range(2):
        pipe.prepare_next_chunk(state)
        for _ in range(4):
            prediction = pipe.denoise_step(None, states=[state])
            assert session.cache.chunk_index == index
            assert not session.cache.pending
            pipe.step_scheduler(state, prediction)
        assert state.chunk_denoise_completed
        actual.append(state.latents)
        result = pipe.post_decode(state)
        assert result.finished is (index == 1)
        assert result.chunk_index == index
        assert result.output["payload"]["latents"].shape[2] == (5 if index == 0 else 2)
        assert session.cache.chunk_index == index + 1
    for first, second in zip(expected, actual):
        torch.testing.assert_close(first, second, atol=0, rtol=0)
    assert pipe.transformer.calls == reference.transformer.calls
    assert sum(commit for _, _, commit in pipe.transformer.calls) == 2
    assert all(time == 1 for _, time, commit in pipe.transformer.calls if commit)
    pipe.close_ar_diffusion_session("s")
    assert not pipe._sessions and session.decode.closed and not session.cache.layers


def test_history_file_modes_and_silent_fallback(tmp_path):
    from safetensors.torch import save_file

    path = tmp_path / "history.safetensors"
    video = torch.randn(24, 7, 2, 2)
    audio = torch.randn(2, 32, 40)
    save_file({"target_latents": video, "audio_latents": audio, "audio_present": torch.tensor(True)}, str(path))
    history = load_history("gt", path, height=32, width=32)
    assert torch.equal(history.video[0], video) and torch.equal(history.audio[0], audio)
    assert load_history("gt_video", path, height=32, width=32).audio is None
    assert load_history("gt_audio", path, height=32, width=32).video is None
    assert load_history("self", "unused", height=32, width=32) is None
    save_file({"target_latents": video, "audio_latents": audio, "audio_present": torch.tensor(False)}, str(path))
    assert load_history("gt", path, height=32, width=32).audio is None
    save_file({"target_latents": video, "audio_present": torch.tensor(False)}, str(path))
    assert load_history("gt_audio", path, height=32, width=32).audio is None


@pytest.mark.parametrize("bad", ["shape", "nan", "presence", "missing_video"])
def test_history_file_validation(tmp_path, bad):
    from safetensors.torch import save_file

    tensors = {"target_latents": torch.zeros(24, 7, 2, 2), "audio_present": torch.tensor(False)}
    if bad == "shape":
        tensors["target_latents"] = torch.zeros(24, 7, 4, 2)
    elif bad == "nan":
        tensors["target_latents"][0, 0, 0, 0] = float("nan")
    elif bad == "presence":
        tensors["audio_present"] = torch.tensor([True])
    else:
        tensors.pop("target_latents")
    path = tmp_path / "history.safetensors"
    save_file(tensors, str(path))
    with pytest.raises(ValueError, match="SparkStreamer"):
        load_history("gt", path, height=32, width=32)


@torch.inference_mode()
def test_gt_video_commit_keeps_generated_output_and_falls_back_for_partial_tail():
    pipe, session, _ = _pipeline_and_session()
    gt = torch.full((1, 24, 7, 2, 2), 3.0)
    session.inputs = replace(session.inputs, history_mode="gt_video", history=PreparedHistory(video=gt))
    seen = []
    predict = pipe._predict

    def capture(session, latent, time, *, cache, commit=False, **kwargs):
        if commit:
            seen.append(latent)
        return predict(session, latent, time, cache=cache, commit=commit, **kwargs)

    pipe._predict = capture
    first = pipe._generate(session)
    assert torch.equal(seen[0], gt[:, :, :5])
    assert not torch.equal(first, seen[0])
    session.next_chunk = 1
    last = pipe._generate(session)
    assert torch.equal(last, seen[1])


@pytest.mark.parametrize("sampler", ["sgf", "euler"])
@pytest.mark.parametrize("mode", ["gt", "gt_video", "gt_audio"])
@torch.inference_mode()
def test_av_history_changes_only_commit_inputs(monkeypatch, sampler, mode):
    from types import SimpleNamespace

    pipe, session, _ = _pipeline_and_session()
    pipe._stage_spec = replace(pipe._stage_spec, sampler=sampler, steps=4)
    real_video = torch.full((1, 24, 7, 2, 2), 3.0)
    real_audio = torch.full((1, 2, 32, 4), 5.0)
    session.inputs = replace(
        session.inputs, history_mode=mode,
        history=PreparedHistory(
            video=real_video if mode in ("gt", "gt_video") else None,
            audio=real_audio if mode in ("gt", "gt_audio") else None,
        ),
    )
    session.av_plan = SimpleNamespace(latents=lambda chunk: torch.arange(3) + chunk * 3)
    session.audio_noise = torch.randn(1, 2, 32, 6)
    monkeypatch.setattr(session.cache, "commit_chunk", lambda chunk: None)
    commits = []

    def predict(session, video, audio, video_t, audio_t, *, cache, commit=False):
        if commit:
            commits.append((video, audio))
        return torch.zeros_like(video), torch.zeros_like(audio)

    monkeypatch.setattr(pipe, "_predict_av", predict)
    generated = pipe._generate_av(session)
    assert torch.equal(commits[0][0], real_video[:, :, :5] if mode != "gt_audio" else generated)
    assert torch.equal(commits[0][1], real_audio[:, :, :, :3] if mode != "gt_video" else session.audio_out[0])
    assert not torch.equal(generated, real_video[:, :, :5])
    session.next_chunk = 1
    tail = pipe._generate_av(session)
    assert torch.equal(commits[1][0], tail)
    assert torch.equal(commits[1][1], session.audio_out[1])


def test_continuation_preserves_condition_and_committed_camera():
    pipe, session, _ = _pipeline_and_session()
    session.next_chunk = 1
    with pytest.raises(ValueError, match="settings are fixed"):
        pipe._session("s", replace(session.inputs, prompt="Changed"))
    camera = session.inputs.camera
    views = camera.viewmats.clone()
    views[:, 2, 0, 3] = 1
    with pytest.raises(ValueError, match="committed poses"):
        pipe._session("s", replace(session.inputs, camera=replace(camera, viewmats=views)))
    views = camera.viewmats.clone()
    views[:, 7, 0, 3] = 1
    updated = replace(session.inputs, camera=replace(camera, viewmats=views))
    assert pipe._session("s", updated) is session
    assert session.inputs is updated
    pipe.reset_ar_diffusion_session("s")
    assert not pipe._sessions and session.decode.closed


def test_packed_weights_turn_quantization_on_by_themselves(tmp_path):
    import importlib.util
    import json
    from pathlib import Path

    tool_path = Path(__file__).resolve().parents[2] / "scripts/sparkstreamer/vllm_infer.py"
    spec = importlib.util.spec_from_file_location("sparkstreamer_h3_infer_qat_test", tool_path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)

    def bundle(packed: bool, *, merged: bool = False) -> Path:
        root = tmp_path / (("packed" if packed else "dense") + ("-merged" if merged else ""))
        root.mkdir()
        index_dir = root / "transformer" if merged else root
        index_dir.mkdir(parents=True, exist_ok=True)
        suffix = ".weight_codes" if packed else ".weight"
        (index_dir / "diffusion_pytorch_model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {f"blocks.0.attn.to_q{suffix}": "model-00001.safetensors"}})
        )
        return root

    assert tool._packed_quantization(str(bundle(True))) == "qat"
    assert tool._packed_quantization(str(bundle(False))) == ""
    assert tool._packed_quantization(str(tmp_path / "missing")) == ""
    # merged packages keep the index inside the transformer/ subfolder
    assert tool._packed_quantization(str(bundle(True, merged=True))) == "qat"
    assert tool._packed_quantization(str(bundle(False, merged=True))) == ""


def test_removed_ptq_switch_fails_loudly():
    from sparkstreamer.serving.pipeline import reject_removed_switches

    reject_removed_switches({})
    reject_removed_switches({"SPARKSTREAMER_PTQ": "0"})
    for value in ("1", "kernels"):
        with pytest.raises(ValueError, match="SPARKSTREAMER_QAT_PACK=kernels"):
            reject_removed_switches({"SPARKSTREAMER_PTQ": value})
