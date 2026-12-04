# Copyright 2026 SolarWM Contributors.
# Copyright (c) 2026 Alibaba Group Holding Limited. (modifications)
# SPDX-License-Identifier: Apache-2.0
# Modified from SolarWM: https://github.com/Junchao-cs/SolarWM (ce1da4e7705391eda8eeda6016c0fd3f614b975e).

from __future__ import annotations

from types import SimpleNamespace

import torch

from sparkstreamer.backends.minimax_h3.official_codec import SparkARReferenceCodec


class _Posterior:
    def __init__(self, value: torch.Tensor) -> None:
        self.value = value

    def mode(self) -> torch.Tensor:
        return self.value

    def sample(self, *, generator: torch.Generator) -> torch.Tensor:
        del generator
        return self.value


class _VAE(torch.nn.Module):
    def __init__(self, *, channels: int, audio: bool) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros((), dtype=torch.bfloat16))
        self.config = SimpleNamespace(
            latents_mean=[0.0] * channels,
            latents_std=[1.0] * channels,
        )
        self.audio = audio
        self.input_dtype: torch.dtype | None = None
        self.attention_backend: str | None = None
        self.moves: list[str] = []

    def to(self, device):
        self.moves.append(str(device))
        return super().to(device)

    def set_attention_backend(self, name: str) -> None:
        self.attention_backend = name

    def encode(self, value: torch.Tensor, *, return_dict: bool):
        assert return_dict is False
        self.input_dtype = value.dtype
        if self.audio:
            result = torch.zeros((2, 32, 263), dtype=value.dtype, device=value.device)
        else:
            result = torch.zeros((1, 16, 1, 1, 1), dtype=value.dtype, device=value.device)
        return (_Posterior(result),)


def _codec(*, video_vae: _VAE, audio_vae: _VAE) -> SparkARReferenceCodec:
    text_encoder = _VAE(channels=1, audio=False)
    return SparkARReferenceCodec(
        text_encoder=text_encoder,
        tokenizer=object(),
        processor=object(),
        video_vae=video_vae,
        audio_vae=audio_vae,
        device=torch.device("cpu"),
        encoder_identity="test-codec",
    )


def test_official_codec_uses_native_attention_for_fp32_vae_encoders() -> None:
    video_vae = _VAE(channels=16, audio=False)
    audio_vae = _VAE(channels=32, audio=True)
    codec = _codec(video_vae=video_vae, audio_vae=audio_vae)

    codec._video_latents(torch.zeros((1, 3, 1, 1, 1), dtype=torch.uint8), seed=42)
    codec._silence_latents()

    assert video_vae.input_dtype == torch.float32
    assert audio_vae.input_dtype == torch.float32
    assert video_vae.attention_backend == "native"
    assert audio_vae.attention_backend == "native"


def test_online_codec_offloads_conditioners_between_encode_and_training() -> None:
    video_vae = _VAE(channels=16, audio=False)
    audio_vae = _VAE(channels=32, audio=True)
    codec = _codec(video_vae=video_vae, audio_vae=audio_vae)

    codec.offload_encoders()
    codec.activate_encoders()

    assert codec.text_encoder.moves == ["cpu", "cpu"]
    assert video_vae.moves == ["cpu", "cpu"]
    assert audio_vae.moves == ["cpu"]


def test_swap_residency_keeps_one_large_encoder_on_device(monkeypatch) -> None:
    import numpy as np
    import pytest

    from sparkstreamer.backends.minimax_h3 import official_codec
    from sparkstreamer.errors import DataContractError

    with pytest.raises(DataContractError):
        SparkARReferenceCodec(
            text_encoder=_VAE(channels=1, audio=False),
            tokenizer=object(),
            processor=object(),
            video_vae=_VAE(channels=16, audio=False),
            audio_vae=_VAE(channels=32, audio=True),
            device=torch.device("cpu"),
            encoder_identity="test-codec",
            encoder_residency="lazy",
        )

    events: list[str] = []
    resident = _codec(video_vae=_VAE(channels=16, audio=False), audio_vae=_VAE(channels=32, audio=True))
    swap = SparkARReferenceCodec(
        text_encoder=_VAE(channels=1, audio=False),
        tokenizer=object(),
        processor=object(),
        video_vae=_VAE(channels=16, audio=False),
        audio_vae=_VAE(channels=32, audio=True),
        device=torch.device("cpu"),
        encoder_identity="test-codec",
        encoder_residency="swap",
    )
    monkeypatch.setattr(official_codec, "validate_encoded_tensors", lambda *_: None)
    for codec in (resident, swap):
        monkeypatch.setattr(
            codec, "_video_latents", lambda *_a, **_k: events.append("video") or torch.zeros(1)
        )
        monkeypatch.setattr(
            codec, "_joint_prompt", lambda *_a: events.append("text") or (None, None)
        )
        codec.encode(
            sample_id="s",
            pixels=np.zeros((158, 768, 1344, 3), dtype=np.uint8),
            caption="c",
            camera={"camera_c2w": np.eye(4), "camera_K": np.eye(3), "source_frame_indices": [0]},
            seed=0,
        )

    assert resident.encoder_residency == "resident"
    assert resident.text_encoder.moves == [] and resident.video_vae.moves == []
    assert swap.text_encoder.moves == ["cpu", "cpu"]
    assert swap.video_vae.moves == ["cpu", "cpu"]
    assert swap.audio_vae.moves == []
    assert events == ["video", "video", "text", "video", "video", "text"]
