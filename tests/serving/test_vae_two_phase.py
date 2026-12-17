# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from sparkstreamer.serving.transformer import SparkARAVPlan
from sparkstreamer.serving.cache import SparkARServingKVCache
from sparkstreamer.serving.vae import SparkARDecodeState, SparkARStreamingDecoder
from sparkstreamer.serving.pipeline import (
    SparkARPipeline,
    _SparkARSession,
    resolve_vae_two_phase,
)
from sparkstreamer.serving.pipeline import parse_request
from sparkstreamer.serving.pipeline import STAGES


class _TrackingVAEModel(torch.nn.Module):

    tokens_chunk_size = 5
    token_drop = 3
    token_overlap = 2
    vae_ratio_t = 4
    frame_pre_padding = 3
    frame_overlap = 5
    clip_length = 17

    def __init__(self, *, fail_on_decode: bool = False):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1, dtype=torch.float32))
        self.current_device = "cpu"
        self.device_history: list[str] = ["cpu"]
        self.fail_on_decode = fail_on_decode
        self.decode_calls = 0

    def to(self, *args, **kwargs):
        if args:
            dev = str(torch.device(args[0]))
            self.current_device = dev
            self.device_history.append(dev)
        return super().to(*args, **kwargs)

    def _adaptive_decode(self, latents: torch.Tensor) -> torch.Tensor:
        return self.decode_from_latent(latents)

    def blend(self, a: torch.Tensor, b: torch.Tensor, overlap: int, dim: int = -3) -> torch.Tensor:
        return b

    def decode_from_latent(self, latents: torch.Tensor) -> torch.Tensor:
        self.decode_calls += 1
        if self.fail_on_decode:
            raise RuntimeError("simulated decode failure")
        b, _, t, h, w = latents.shape
        out_t = t * 4
        val = latents[:, :3].mean(dim=1, keepdim=True).expand(b, 3, t, h, w)
        frames = torch.nn.functional.interpolate(
            val.float(), size=(out_t, h, w), mode="trilinear", align_corners=False
        )
        return frames.clamp(0.0, 1.0)


class _TrackingVideoVAE:

    config_dict = {
        "latent_channels": 24,
        "latents_mean": [0.0] * 24,
        "latents_std": [1.0] * 24,
    }

    def __init__(self, model: _TrackingVAEModel, target_device: torch.device):
        self.model = model
        self._device_override = target_device
        self.encode_devices: list[str] = []
        self.decode_devices: list[str] = []

    @property
    def device(self) -> torch.device:
        return self._device_override

    def encode_image(self, image, *, height: int, width: int) -> torch.Tensor:
        self.encode_devices.append(self.model.current_device)
        return torch.zeros((1, (height // 32) * (width // 32), 96), dtype=torch.bfloat16)

    def _decode_tiling_context(self, clip: torch.Tensor):
        return nullcontext()

    def _denormalize_latent(self, latents: torch.Tensor) -> torch.Tensor:
        return latents

    def _normalize_decoded_frames(self, frames: torch.Tensor) -> torch.Tensor:
        return frames

    def decode_video(self, latents: torch.Tensor) -> torch.Tensor:
        self.decode_devices.append(self.model.current_device)
        return self.model.decode_from_latent(latents)


def _make_stub_pipeline(
    *,
    two_phase: bool,
    rank: int = 0,
    tile_parallel: bool = False,
    fail_on_decode: bool = False,
    av: bool = False,
):
    pipe = SparkARPipeline.__new__(SparkARPipeline)
    torch.nn.Module.__init__(pipe)
    pipe._rank = rank
    pipe._ar_state = None
    pipe._sessions = {}
    pipe._av = av
    pipe._av_lag = 1
    pipe._av_window_rule = "sliding"
    pipe._stage_spec = STAGES["5"]
    pipe._sgf_plus = False
    pipe._adapter_has_writer = False
    pipe._vae_two_phase = two_phase
    pipe._vae_tile_parallel = tile_parallel
    pipe._vae_tiles_pipeline = False
    pipe._decode_async = False
    pipe._decode_executor = None
    pipe._decode_pending_limit = 2
    pipe._vae_device = torch.device("cpu")
    pipe.device = torch.device("cpu")
    pipe.height = 64
    pipe.width = 64
    pipe.transformer = SimpleNamespace(blocks=[], arch=SimpleNamespace(num_layers=2))

    vae_model = _TrackingVAEModel(fail_on_decode=fail_on_decode)
    video_vae = _TrackingVideoVAE(vae_model, torch.device("cpu"))
    pipe.video_vae = video_vae
    pipe.decoder = SparkARStreamingDecoder(video_vae, device=torch.device("cpu"))

    def _build_session(session_id: str, inputs):
        cache = SparkARServingKVCache(num_layers=2, offload=False)
        for layer in range(2):
            cache.stage(
                layer,
                0,
                torch.ones(1, 2, 4, 8),
                torch.ones(1, 2, 4, 8),
            )
        cache.commit_chunk(0)
        av_plan = SparkARAVPlan.build(inputs.camera.geometry.rollout_latents // 5, lag_latents=1) if av else None
        sess = _SparkARSession(
            inputs=inputs,
            prompt=torch.zeros(1, 4, 8),
            anchor=torch.zeros(1, 4, 96),
            audio=torch.zeros(1, 0, 32),
            audio_t=torch.zeros(()),
            layout=SimpleNamespace(latent_height=4, latent_width=4),
            generator=torch.Generator().manual_seed(inputs.seed),
            initial_noise=torch.zeros(1, 24, inputs.camera.geometry.rollout_latents, 4, 4),
            decode=SparkARDecodeState(session_id, max_frames=inputs.num_frames),
            cache=cache,
            av_plan=av_plan,
        )
        return sess

    pipe._new_session = _build_session
    return pipe, vae_model, video_vae


def _camera_payload(num_frames: int) -> dict:
    eye4 = torch.eye(4).tolist()
    eye3 = torch.eye(3).tolist()
    return {
        "schema": "sparkstreamer.camera_trajectory.v1",
        "c2w": [eye4] * num_frames,
        "intrinsics": [eye3] * num_frames,
    }


def _make_request(num_frames: int = 38, output_type: str = "np"):
    img = Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8))
    prompt = {"prompt": "test", "multi_modal_data": {"image": img}}
    sampling = SimpleNamespace(
        num_frames=num_frames,
        seed=42,
        output_type=output_type,
        fps=24,
        extra_args={"camera": _camera_payload(num_frames)},
    )
    return SimpleNamespace(
        num_reqs=1,
        request_id="req-two-phase-test",
        prompts=[prompt],
        sampling_params=sampling,
    )


def test_resolve_vae_two_phase_default_off():
    assert resolve_vae_two_phase({}) is False
    assert resolve_vae_two_phase({"SPARKSTREAMER_VAE_TWO_PHASE": "0"}) is False
    assert resolve_vae_two_phase({"SPARKSTREAMER_VAE_TWO_PHASE": "false"}) is False


def test_resolve_vae_two_phase_opt_in_and_conflicts():
    assert resolve_vae_two_phase({"SPARKSTREAMER_VAE_TWO_PHASE": "1"}) is True
    assert resolve_vae_two_phase({"SPARKSTREAMER_VAE_TWO_PHASE": "true"}) is True
    with pytest.raises(ValueError, match="step execution"):
        resolve_vae_two_phase({"SPARKSTREAMER_VAE_TWO_PHASE": "1"}, step_execution=True)
    with pytest.raises(ValueError, match="SPARKSTREAMER_VAE_LAYERWISE"):
        resolve_vae_two_phase(
            {"SPARKSTREAMER_VAE_TWO_PHASE": "1", "SPARKSTREAMER_VAE_LAYERWISE": "1"}
        )


def test_two_phase_lifecycle_kv_cleared_before_decode_and_vae_returned_to_cpu():
    pipe, vae_model, video_vae = _make_stub_pipeline(two_phase=True)
    req = _make_request(num_frames=38, output_type="np")

    events: list[str] = []
    kv_len_at_decode: list[int] = []
    vae_decode_calls_during_dit: list[int] = []
    active_session: list[_SparkARSession] = []

    orig_new = pipe._new_session

    def _capture_session(sid, inputs):
        s = orig_new(sid, inputs)
        active_session.append(s)
        return s

    pipe._new_session = _capture_session

    def _fake_generate(session):
        idx = session.next_chunk
        events.append(f"dit:{idx}")
        vae_decode_calls_during_dit.append(vae_model.decode_calls)
        return torch.full((1, 24, 5, 4, 4), (idx + 1) * 0.1, dtype=torch.float32)

    orig_decode_latent = vae_model.decode_from_latent

    def _spy_decode_latent(latents):
        events.append("vae:decode")
        kv_len_at_decode.append(active_session[0].cache.chunk_index)
        return orig_decode_latent(latents)

    pipe._generate = _fake_generate
    vae_model.decode_from_latent = _spy_decode_latent

    out = pipe.forward(req)
    video = out.output["payload"]["video"][0]

    assert video.shape[0] == 38
    assert video.dtype == np.uint8
    assert all(c == 0 for c in vae_decode_calls_during_dit)
    dit_positions = [i for i, e in enumerate(events) if e.startswith("dit:")]
    vae_positions = [i for i, e in enumerate(events) if e == "vae:decode"]
    assert dit_positions and vae_positions
    assert max(dit_positions) < min(vae_positions)
    assert all(n == 0 for n in kv_len_at_decode)
    assert vae_model.current_device == "cpu"
    assert vae_model.device_history[-1] == "cpu"


def test_two_phase_bit_exact_with_resident_decode():
    req = _make_request(num_frames=54, output_type="np")
    fixed_chunks = [
        torch.linspace(0.05 * (i + 1), 0.1 * (i + 1), 1 * 24 * 5 * 4 * 4).reshape(1, 24, 5, 4, 4)
        for i in range(4)
    ]

    pipe_res, _, _ = _make_stub_pipeline(two_phase=False)
    pipe_res._generate = lambda session: fixed_chunks[session.next_chunk]
    out_res = pipe_res.forward(req).output["payload"]["video"][0]

    pipe_tp, _, _ = _make_stub_pipeline(two_phase=True)
    pipe_tp._generate = lambda session: fixed_chunks[session.next_chunk]
    out_tp = pipe_tp.forward(req).output["payload"]["video"][0]

    assert out_res.shape == out_tp.shape == (54, 4, 4, 3)
    assert np.array_equal(out_res, out_tp)


def test_two_phase_helper_rank_participates_in_tile_parallel_and_returns_vae_to_cpu():
    pipe, vae_model, _ = _make_stub_pipeline(two_phase=True, rank=1, tile_parallel=True)
    req = _make_request(num_frames=38, output_type="np")
    pipe._generate = lambda session: torch.full((1, 24, 5, 4, 4), 0.2, dtype=torch.float32)

    out = pipe.forward(req)
    assert out.output["payload"] == {}
    assert vae_model.decode_calls > 0
    assert vae_model.current_device == "cpu"


def test_two_phase_offloads_vae_to_cpu_even_on_decode_error():
    pipe, vae_model, _ = _make_stub_pipeline(two_phase=True, fail_on_decode=True)
    req = _make_request(num_frames=38, output_type="np")
    pipe._generate = lambda session: torch.full((1, 24, 5, 4, 4), 0.2, dtype=torch.float32)

    with pytest.raises(RuntimeError, match="simulated decode failure"):
        pipe.forward(req)
    assert vae_model.current_device == "cpu"
    assert vae_model.device_history[-1] == "cpu"


def test_two_phase_audio_decode_runs_after_video_vae_offloaded():
    pipe, vae_model, _ = _make_stub_pipeline(two_phase=True, av=True)
    req = _make_request(num_frames=38, output_type="np")

    def _fake_generate_av(session):
        n_audio = int(session.av_plan.latents(session.next_chunk).numel())
        session.audio_out.append(torch.zeros(1, 2, 32, n_audio))
        return torch.full((1, 24, 5, 4, 4), 0.25, dtype=torch.float32)

    vae_device_at_audio: list[str] = []

    def _fake_decode_audio(latents):
        vae_device_at_audio.append(vae_model.current_device)
        return torch.zeros(2, 1600), 32000

    pipe._generate = _fake_generate_av
    pipe._decode_audio = _fake_decode_audio

    out = pipe.forward(req)
    assert "video" in out.output["payload"]
    assert "audio" in out.output["payload"]
    assert vae_device_at_audio == ["cpu"]


def test_two_phase_accepts_481_frames_av_request():
    img = Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8))
    parsed = parse_request(
        {"prompt": "20s video", "multi_modal_data": {"image": img}},
        SimpleNamespace(
            num_frames=481,
            seed=42,
            output_type="np",
            fps=24,
            extra_args={"camera": _camera_payload(481)},
        ),
        height=768,
        width=1344,
        max_frames=None,
        num_steps=4,
    )
    assert parsed.num_frames == 481
    assert parsed.camera.geometry.rollout_latents // 5 == 29
