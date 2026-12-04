# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import io
import json
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from sparkstreamer.backends.minimax_h3 import official_codec
from sparkstreamer.backends.minimax_h3.artifacts import SparkARPreencodedStream
from sparkstreamer.backends.minimax_h3.codec import (
    H3_AUDIO_WINDOW_SAMPLES,
    H3_AV_PREENCODE_VERSION,
    H3_PREENCODE_VERSION,
)
from sparkstreamer.backends.minimax_h3.config import validate_h3_config
from sparkstreamer.backends.minimax_h3.official_codec import SparkARReferenceCodec
from sparkstreamer.backends.minimax_h3.preencode_runner import (
    H3_SILENCE_PATH,
    _adopt_published_silence,
    _audio_preflight,
    _payload,
    _published_rows,
    _require_bound_contract,
    _window_audio,
)
from sparkstreamer.backends.minimax_h3.raw_data import (
    decode_audio_window,
    decode_wav_audio,
    parse_wav_header,
    require_audio_source_fps,
)
from sparkstreamer.config import load_config
from sparkstreamer.data import IndexRow
from sparkstreamer.errors import ConfigurationError, DataContractError
from sparkstreamer.preencode import validate_encoded_tensors, write_index, write_shard
from sparkstreamer.runtime import Topology

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

ROOT = Path(__file__).resolve().parents[2]
WINDOW = H3_AUDIO_WINDOW_SAMPLES


def _pcm_wav(samples: np.ndarray, *, rate: int = 32_000, width: int = 2) -> bytes:

    scale = float(2 ** (8 * width - 1))
    ints = np.clip(np.round(samples.T * scale), -scale, scale - 1).astype(np.int64)
    frames = b"".join(
        int(value).to_bytes(width, "little", signed=True) for value in ints.reshape(-1)
    )
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(samples.shape[0])
        handle.setsampwidth(width)
        handle.setframerate(rate)
        handle.writeframes(frames)
    return buffer.getvalue()


def _float_wav(
    samples: np.ndarray,
    *,
    rate: int = 32_000,
    extensible: bool = False,
    extra_chunk: bytes = b"",
) -> bytes:
    channels = samples.shape[0]
    data = np.ascontiguousarray(samples.T, dtype="<f4").tobytes()
    block = channels * 4
    fmt = (
        (0xFFFE if extensible else 3).to_bytes(2, "little")
        + channels.to_bytes(2, "little")
        + rate.to_bytes(4, "little")
        + (rate * block).to_bytes(4, "little")
        + block.to_bytes(2, "little")
        + (32).to_bytes(2, "little")
    )
    if extensible:
        fmt += (
            (22).to_bytes(2, "little")
            + (32).to_bytes(2, "little")
            + (3).to_bytes(4, "little")
            + (3).to_bytes(2, "little")
            + bytes.fromhex("000000001000800000aa00389b71")
        )
    body = b"WAVE" + b"fmt " + len(fmt).to_bytes(4, "little") + fmt + extra_chunk
    body += b"data" + len(data).to_bytes(4, "little") + data
    return b"RIFF" + len(body).to_bytes(4, "little") + body


def _ramp(channels: int, samples: int) -> np.ndarray:
    ramp = np.arange(samples, dtype=np.float32)
    return np.stack([ramp * (1 if channel == 0 else -1) for channel in range(channels)])


def test_wav_decoder_reads_integer_pcm_like_the_standard_library() -> None:
    rng = np.random.default_rng(0)
    samples = rng.uniform(-0.9, 0.9, size=(2, 257)).astype(np.float32)
    for width, encoding in ((2, "pcm_s16le"), (3, "pcm_s24le"), (4, "pcm_s32le")):
        payload = _pcm_wav(samples, width=width)
        decoded, info = decode_wav_audio(payload)
        with wave.open(io.BytesIO(payload), "rb") as handle:
            raw = handle.readframes(handle.getnframes())
        expected = np.asarray(
            [
                int.from_bytes(raw[offset : offset + width], "little", signed=True)
                for offset in range(0, len(raw), width)
            ],
            dtype=np.float64,
        ).reshape(-1, 2).T / float(2 ** (8 * width - 1))
        assert info == {
            "sample_rate": 32_000,
            "channels": 2,
            "encoding": encoding,
            "num_samples": 257,
        }
        assert decoded.dtype == np.float32
        np.testing.assert_array_equal(decoded, expected.astype(np.float32))


def test_wav_decoder_keeps_float_samples_and_skips_padded_chunks() -> None:
    samples = np.asarray([[0.5, -1.25, 3.0], [0.0, 2.0, -0.125]], dtype=np.float32)
    odd_chunk = b"LIST" + (3).to_bytes(4, "little") + b"abc" + b"\x00"
    for payload in (
        _float_wav(samples),
        _float_wav(samples, extensible=True),
        _float_wav(samples, extra_chunk=odd_chunk),
    ):
        decoded, info = decode_wav_audio(payload)
        assert info["encoding"] == "pcm_f32le"
        np.testing.assert_array_equal(decoded, samples)


def test_wav_decoder_rejects_malformed_or_unsupported_members() -> None:
    samples = np.zeros((2, 8), dtype=np.float32)
    good = _float_wav(samples)
    with pytest.raises(DataContractError, match="RIFF/WAVE"):
        decode_wav_audio(b"ID3" + good)
    with pytest.raises(DataContractError, match="truncated"):
        decode_wav_audio(good[:-4])
    with pytest.raises(DataContractError, match="unsupported"):
        decode_wav_audio(_pcm_wav(samples, width=1))
    nonfinite = samples.copy()
    nonfinite[0, 0] = np.nan
    with pytest.raises(DataContractError, match="non-finite"):
        decode_wav_audio(_float_wav(nonfinite))


def test_audio_window_selects_the_exact_aligned_samples() -> None:
    start = 15
    offset = start * 4_000 // 3
    payload = _float_wav(_ramp(2, offset + WINDOW + 100))
    window, record = decode_audio_window(payload, start, sample_offset=start * 32_000 // 24)
    assert window.shape == (2, WINDOW) and window.dtype == np.float32
    assert window[0, 0] == offset and window[0, -1] == offset + WINDOW - 1
    assert window[1, 0] == -offset
    assert record == {
        "sample_rate": 32_000,
        "source_channels": 2,
        "channel_policy": "stereo",
        "source_encoding": "pcm_f32le",
        "source_samples": offset + WINDOW + 100,
        "sample_offset": offset,
        "window_samples": WINDOW,
        "right_pad_samples": 0,
    }


def test_mono_audio_is_duplicated_to_stereo_and_recorded() -> None:
    window, record = decode_audio_window(_float_wav(_ramp(1, WINDOW)), 0, audio_latents=263)
    assert window.shape == (2, WINDOW)
    np.testing.assert_array_equal(window[0], window[1])
    assert record["source_channels"] == 1
    assert record["channel_policy"] == "mono_duplicated_to_stereo"


def test_audio_window_length_is_checked_at_the_boundary() -> None:
    start, offset = 84, 112_000
    exact, record = decode_audio_window(_float_wav(_ramp(2, offset + WINDOW)), start)
    assert record["right_pad_samples"] == 0 and exact[0, -1] == offset + WINDOW - 1
    for short in (1, 799, 800):
        padded, record = decode_audio_window(_float_wav(_ramp(2, offset + WINDOW - short)), start)
        assert record["right_pad_samples"] == short
        np.testing.assert_array_equal(padded[:, WINDOW - short :], 0.0)
        assert padded[0, WINDOW - short - 1] == offset + WINDOW - short - 1
    with pytest.raises(DataContractError, match="short by 801"):
        decode_audio_window(_float_wav(_ramp(2, offset + WINDOW - 801)), start)
    with pytest.raises(DataContractError, match="does not fit"):
        decode_audio_window(_float_wav(_ramp(2, offset)), start)


@pytest.mark.parametrize("start", (1, 16, 85))
def test_audio_window_rejects_starts_off_the_three_frame_grid(start: int) -> None:
    with pytest.raises(DataContractError, match="multiple of 3"):
        decode_audio_window(_float_wav(_ramp(2, 200_000 + WINDOW)), start)


def test_audio_window_rejects_mismatched_index_fields_and_formats() -> None:
    payload = _float_wav(_ramp(2, 20_000 + WINDOW))
    with pytest.raises(DataContractError, match="audio_sample_offset"):
        decode_audio_window(payload, 15, sample_offset=20_001)
    with pytest.raises(DataContractError, match="audio_sample_offset"):
        decode_audio_window(payload, 15, sample_offset=20_000.0)
    with pytest.raises(DataContractError, match="audio_latents"):
        decode_audio_window(payload, 15, audio_latents=264)
    for rate in (16_000, 44_100, 48_000):
        with pytest.raises(DataContractError, match="must be 32000 Hz"):
            decode_audio_window(_float_wav(_ramp(2, WINDOW), rate=rate), 0)
    with pytest.raises(DataContractError, match="mono or stereo"):
        decode_audio_window(_float_wav(_ramp(3, WINDOW)), 0)


class _Posterior:
    def __init__(self, value: Any) -> None:
        self.value = value

    def mode(self) -> Any:
        return self.value


class _StubAudioVAE(torch.nn.Module):

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            latents_mean=torch.linspace(-0.3, 0.4, 32).tolist(),
            latents_std=torch.linspace(0.5, 2.0, 32).tolist(),
        )
        self.weights = torch.linspace(-1.0, 1.0, 32).view(1, 32, 1)
        self.inputs: list[tuple[tuple[int, ...], Any]] = []

    def set_attention_backend(self, name: str) -> None:
        del name

    def encode(self, value: Any, *, return_dict: bool) -> tuple[_Posterior]:
        assert return_dict is False
        self.inputs.append((tuple(value.shape), value.dtype))
        hops = value.reshape(value.shape[0], 263, 800).mean(dim=-1, keepdim=True)
        return (_Posterior(hops.transpose(1, 2) * self.weights + 0.125),)

    def expected(self, waveform: Any) -> Any:
        mode = waveform.reshape(2, 263, 800).mean(dim=-1, keepdim=True).transpose(1, 2)
        mode = mode * self.weights + 0.125
        mean = torch.tensor(self.config.latents_mean).view(1, -1, 1)
        std = torch.tensor(self.config.latents_std).view(1, -1, 1)
        return ((mode - mean) / std).to(torch.bfloat16)


class _StubModule(torch.nn.Module):
    def set_attention_backend(self, name: str) -> None:
        del name


def _codec(version: str, audio_vae: _StubAudioVAE | None = None) -> SparkARReferenceCodec:
    return SparkARReferenceCodec(
        text_encoder=_StubModule(),
        tokenizer=object(),
        processor=object(),
        video_vae=_StubModule(),
        audio_vae=audio_vae or _StubAudioVAE(),
        device=torch.device("cpu"),
        encoder_identity="unit-test-codec",
        format_version=version,
    )


def test_encode_audio_matches_the_silence_math_on_real_waveforms() -> None:
    audio_vae = _StubAudioVAE()
    codec = _codec(H3_AV_PREENCODE_VERSION, audio_vae)
    waveform = torch.randn((2, WINDOW), generator=torch.Generator().manual_seed(3))
    encoded = codec.encode_audio(waveform)
    assert encoded.dtype == torch.bfloat16 and tuple(encoded.shape) == (2, 32, 263)
    assert torch.equal(encoded, audio_vae.expected(waveform))
    assert audio_vae.inputs[-1] == ((2, 1, WINDOW), torch.float32)
    assert torch.equal(
        codec.encode_audio(np.zeros((2, WINDOW), np.float32)), codec._silence_latents()
    )
    assert audio_vae.inputs[-1] == audio_vae.inputs[-2]


def test_encode_audio_rejects_anything_but_one_float32_stereo_window() -> None:
    codec = _codec(H3_AV_PREENCODE_VERSION)
    for waveform in (
        torch.zeros((2, WINDOW - 1)),
        torch.zeros((1, WINDOW)),
        torch.zeros((2, 2 * WINDOW)),
        torch.zeros((2, WINDOW), dtype=torch.float64),
    ):
        with pytest.raises(DataContractError, match="float32"):
            codec.encode_audio(waveform)
    nonfinite = torch.zeros((2, WINDOW))
    nonfinite[1, 7] = float("inf")
    with pytest.raises(DataContractError, match="non-finite"):
        codec.encode_audio(nonfinite)


def _stub_video_and_prompt(codec: SparkARReferenceCodec, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(official_codec, "_pixels", lambda value, *, device: torch.as_tensor(value))

    def video_latents(pixels: Any, *, seed: int) -> Any:
        del seed
        frames = 47 if pixels.shape[2] > 1 else 1
        return torch.zeros((1, 24, frames, 48, 84), dtype=torch.bfloat16)

    codec._video_latents = video_latents
    codec._joint_prompt = lambda keyframe, caption: (
        torch.zeros((3, 5120), dtype=torch.bfloat16),
        torch.tensor([1, 0, 1], dtype=torch.int64),
    )


def _camera(start: int) -> dict[str, Any]:
    return {
        "camera_c2w": np.repeat(np.eye(4, dtype=np.float32)[None], 158, axis=0),
        "camera_K": np.repeat(np.eye(3, dtype=np.float32)[None], 158, axis=0),
        "source_frame_indices": tuple(range(start, start + 158)),
    }


def _encode(codec: SparkARReferenceCodec, *, start: int = 0, audio: Any = None) -> Any:
    return codec.encode(
        sample_id="unit",
        pixels=np.zeros((1, 3, 158, 1, 1), dtype=np.uint8),
        caption="a street with traffic noise",
        camera=_camera(start),
        seed=42,
        audio_waveform=audio,
    )


def test_av1_codec_stores_window_audio_or_shared_silence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    audio_vae = _StubAudioVAE()
    codec = _codec(H3_AV_PREENCODE_VERSION, audio_vae)
    codec.bind_silence_profile()
    assert codec.contract.format_version == H3_AV_PREENCODE_VERSION
    _stub_video_and_prompt(codec, monkeypatch)
    waveform = torch.randn((2, WINDOW), generator=torch.Generator().manual_seed(8)).numpy()

    present = _encode(codec, audio=waveform)
    validate_encoded_tensors(present, codec.contract)
    assert int(present["audio_present"]) == 1
    assert torch.equal(present["audio_latents"], audio_vae.expected(torch.as_tensor(waveform)))

    absent = _encode(codec)
    validate_encoded_tensors(absent, codec.contract)
    assert int(absent["audio_present"]) == 0
    assert torch.equal(absent["audio_latents"], codec._silence_latents())


def test_v1_codec_output_is_unchanged_and_refuses_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    codec = _codec(H3_PREENCODE_VERSION)
    _stub_video_and_prompt(codec, monkeypatch)
    values = _encode(codec)
    assert set(values) == {spec.name for spec in codec.contract.tensors}
    assert "audio_latents" not in values and "audio_present" not in values
    with pytest.raises(DataContractError, match="stores no per-sample audio"):
        _encode(codec, audio=np.zeros((2, WINDOW), np.float32))


def test_window_audio_reads_members_only_for_av1() -> None:
    payload = _float_wav(_ramp(1, 4_000 + WINDOW))
    reads: list[str] = []

    def read(member: str) -> bytes:
        reads.append(member)
        return payload

    row = {"audio_member": "clip.audio.wav", "audio_sample_offset": 4_000, "audio_latents": 263}
    assert _window_audio(
        format_version=H3_PREENCODE_VERSION, index_values=row, start_frame=3, read_member=read
    ) == (None, None)
    assert reads == []

    waveform, record = _window_audio(
        format_version=H3_AV_PREENCODE_VERSION,
        index_values=row,
        start_frame=3,
        read_member=read,
        source_fps=24.0,
    )
    assert reads == ["clip.audio.wav"]
    assert waveform.shape == (2, WINDOW) and waveform[0, 0] == 4_000
    assert record["present"] is True and record["member"] == "clip.audio.wav"
    assert record["channel_policy"] == "mono_duplicated_to_stereo"
    assert record["source_fps"] == 24.0

    assert _window_audio(
        format_version=H3_AV_PREENCODE_VERSION,
        index_values={"start_frame": 4},
        start_frame=4,
        read_member=read,
    ) == (None, {"present": False, "condition": "shared_encoded_silence"})
    with pytest.raises(DataContractError, match="multiple of 3"):
        _window_audio(
            format_version=H3_AV_PREENCODE_VERSION,
            index_values=row,
            start_frame=4,
            read_member=read,
            source_fps=24.0,
        )


def _raw(start: int, *, manifest_audio: bool) -> tuple[Any, Any]:
    plan = SimpleNamespace(
        sample_id=f"clip/s{start:04d}",
        key="clip",
        start_frame=start,
        source_frame_indices=tuple(range(start, start + 158)),
    )
    sample = SimpleNamespace(
        caption="a street with traffic noise",
        manifest={
            "video": {"fps": 24.0, "num_frames": 175},
            **({"audio": {"sample_rate": 32_000}} if manifest_audio else {}),
        },
        index_values={"num_frames": 175, "epoch_repeats": 1},
    )
    return sample, plan


def test_v1_payload_keeps_the_released_manifest_and_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    codec = _codec(H3_PREENCODE_VERSION)
    _stub_video_and_prompt(codec, monkeypatch)
    sample, plan = _raw(0, manifest_audio=True)
    payload = _payload(
        sample=sample, plan=plan, values=_encode(codec), contract_digest=codec.contract.digest
    )
    manifest = json.loads(payload.members["manifest.json"])
    assert "audio" not in manifest
    assert payload.metadata["format_version"] == H3_PREENCODE_VERSION
    assert "audio_present" not in payload.metadata
    header_size = int.from_bytes(payload.members["tensors.safetensors"][:8], "little")
    header = json.loads(payload.members["tensors.safetensors"][8 : 8 + header_size])
    assert header["__metadata__"] == {"format": H3_PREENCODE_VERSION}
    with pytest.raises(DataContractError, match="audio record is inconsistent"):
        _payload(
            sample=sample,
            plan=plan,
            values=_encode(codec),
            contract_digest=codec.contract.digest,
            audio={"present": False},
        )


def test_av1_preencode_payloads_round_trip_through_the_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codec = _codec(H3_AV_PREENCODE_VERSION)
    codec.bind_silence_profile()
    _stub_video_and_prompt(codec, monkeypatch)
    wav = _float_wav(_ramp(2, 20_000 + WINDOW) / 1e6)
    payloads = []
    for start, row in (
        (0, {"audio_member": "clip.audio.wav"}),
        (3, {}),
        (15, {"audio_member": "clip.audio.wav", "audio_sample_offset": 20_000}),
    ):
        waveform, record = _window_audio(
            format_version=H3_AV_PREENCODE_VERSION,
            index_values=row,
            start_frame=start,
            read_member=lambda member: wav,
            source_fps=24.0,
        )
        sample, plan = _raw(start, manifest_audio=False)
        payloads.append(
            _payload(
                sample=sample,
                plan=plan,
                values=_encode(codec, start=start, audio=waveform),
                contract_digest=codec.contract.digest,
                format_version=H3_AV_PREENCODE_VERSION,
                audio=record,
            )
        )
    manifest = json.loads(payloads[2].members["manifest.json"])
    assert manifest["audio"]["present"] is True and manifest["audio"]["sample_offset"] == 20_000
    assert json.loads(payloads[1].members["manifest.json"])["audio"]["present"] is False

    receipt = write_shard(tmp_path, "shards/rank-00000-part-000000.tar", payloads)
    rows = _published_rows([receipt])
    assert [row["metadata"]["audio_present"] for row in rows] == [1, 0, 1]
    write_index(tmp_path / "index.jsonl", rows)
    contract_path = tmp_path / "encoder-contract.json"
    contract_path.write_text(json.dumps(codec.contract.as_dict(), indent=2, sort_keys=True))

    stream = SparkARPreencodedStream(
        root=str(tmp_path),
        index=str(tmp_path / "index.jsonl"),
        topology=Topology(1, 0, 1, 0, sp_size=1),
        seed=42,
        encoder_contract_path=str(contract_path),
        shuffle_buffer=1,
    )
    stream.bind_silence_latents(codec._silence_latents())
    try:
        batches = {batch.sample_id: batch for batch in (stream.next() for _ in range(3))}
    finally:
        stream.close()
    assert batches["clip/s0003"].audio_present is False
    assert torch.equal(batches["clip/s0003"].audio_latents, codec._silence_latents())
    assert batches["clip/s0000"].audio_present is True
    assert batches["clip/s0015"].audio_present is True
    assert not torch.equal(batches["clip/s0000"].audio_latents, batches["clip/s0015"].audio_latents)

    tampered = [dict(row, metadata={**row["metadata"], "audio_present": 0}) for row in rows]
    write_index(tmp_path / "tampered.jsonl", tampered)
    stream = SparkARPreencodedStream(
        root=str(tmp_path),
        index=str(tmp_path / "tampered.jsonl"),
        topology=Topology(1, 0, 1, 0, sp_size=1),
        seed=42,
        encoder_contract_path=str(contract_path),
        shuffle_buffer=1,
    )
    stream.bind_silence_latents(codec._silence_latents())
    try:
        with pytest.raises(DataContractError, match="differs from its tensor"):
            for _ in range(3):
                stream.next()
    finally:
        stream.close()


def test_preencode_config_selects_the_output_generation() -> None:
    config = load_config(ROOT / "sparkstreamer/configs/preencode-158f.yaml").mutable_copy()
    assert "format_version" not in config["preencode"]
    validate_h3_config(config)
    config["preencode"]["format_version"] = H3_AV_PREENCODE_VERSION
    validate_h3_config(config)
    config["preencode"]["format_version"] = "h3.158f.v2"
    with pytest.raises(ConfigurationError, match=r"preencode\.format_version"):
        validate_h3_config(config)


class _OffsetAudioVAE(_StubAudioVAE):

    def __init__(self, offset: float) -> None:
        super().__init__()
        self.offset = offset

    def encode(self, value: Any, *, return_dict: bool) -> tuple[_Posterior]:
        (posterior,) = super().encode(value, return_dict=return_dict)
        return (_Posterior(posterior.value + self.offset),)


def test_av1_ranks_store_and_bind_rank_zero_silence(tmp_path: Path) -> None:
    import hashlib

    rank0 = _codec(H3_AV_PREENCODE_VERSION, _OffsetAudioVAE(0.0))
    rank1 = _codec(H3_AV_PREENCODE_VERSION, _OffsetAudioVAE(1e-2))
    rank0.bind_silence_profile()
    rank1.bind_silence_profile()
    assert rank0.contract.digest != rank1.contract.digest
    with pytest.raises(DataContractError, match="bound different encoder contracts"):
        _require_bound_contract(rank1, rank0.contract.digest)

    published = tmp_path / H3_SILENCE_PATH
    published.parent.mkdir(parents=True)
    payload = rank0.silence_artifact_bytes()
    published.write_bytes(payload)
    file_digest = hashlib.blake2s(payload).hexdigest()
    for codec in (rank0, rank1):
        _adopt_published_silence(codec, tmp_path, file_digest)
        codec.bind_silence_profile()
    _require_bound_contract(rank1, rank0.contract.digest)
    assert torch.equal(rank1._silence_latents(), rank0._silence_latents())
    assert (
        rank1.contract.extras["silence_latents_digest"]
        == (rank0.contract.extras["silence_latents_digest"])
    )
    with pytest.raises(DataContractError, match="differs from the one rank zero published"):
        _adopt_published_silence(rank1, tmp_path, "0" * 64)


@pytest.mark.parametrize("fps", (24, 24.0, "24", 24.0005, 23.9995))
def test_audio_rows_accept_24_fps_sources(fps: object) -> None:
    assert require_audio_source_fps(fps, sample_id="s") == pytest.approx(24.0, abs=1e-3)


@pytest.mark.parametrize("fps", (None, 23.976, 25.0, 30.0, float("nan"), "fast"))
def test_audio_rows_reject_unknown_or_other_frame_rates(fps: object) -> None:
    with pytest.raises(DataContractError, match="fps"):
        require_audio_source_fps(fps, sample_id="s")


def _row(ordinal: int, sample_id: str, **values: Any) -> IndexRow:
    return IndexRow.from_mapping(
        ordinal, {"sample_id": sample_id, "key": sample_id, "shard": "s.tar", **values}
    )


def _plan(ordinal: int, sample_id: str) -> Any:
    return SimpleNamespace(row_ordinal=ordinal, sample_id=sample_id, start_frame=0)


class _Members:

    def __init__(self, members: dict[str, bytes]) -> None:
        self.members = members
        self.reads: list[str] = []
        self.prefixes: list[tuple[str, int]] = []

    def read(self, row: IndexRow, member: str) -> bytes:
        self.reads.append(member)
        return self.members[member]

    def read_prefix(self, row: IndexRow, member: str, size: int) -> tuple[bytes, int]:
        self.prefixes.append((member, size))
        if member not in self.members:
            raise DataContractError(f"missing member {member!r} for sample {row.sample_id!r}")
        return self.members[member][:size], len(self.members[member])

    def preflight(
        self, rows: Any, *, version: str = H3_AV_PREENCODE_VERSION, starts: Any = None
    ) -> int:
        plans = [
            SimpleNamespace(
                row_ordinal=index,
                sample_id=row.sample_id,
                start_frame=0 if starts is None else starts[index],
            )
            for index, row in enumerate(rows)
        ]
        return _audio_preflight(
            format_version=version,
            plans=plans,
            rows=rows,
            read_member=self.read,
            read_prefix=self.read_prefix,
        )


def test_audio_preflight_checks_frame_rates_before_encoding() -> None:
    wav = _float_wav(_ramp(2, WINDOW))
    store = _Members(
        {
            "a.wav": wav,
            "b.wav": wav,
            "d.wav": wav,
            "e.wav": wav,
            "b.manifest.json": json.dumps({"video": {"fps": 24.0}}).encode(),
        }
    )
    rows = (
        _row(0, "a", audio_member="a.wav", fps=24.0),
        _row(1, "b", audio_member="b.wav", manifest_member="b.manifest.json"),
        _row(2, "c", fps=30.0),
    )
    assert store.preflight(rows) == 2
    assert store.reads == ["b.manifest.json"]
    assert store.preflight(rows, version=H3_PREENCODE_VERSION) == 0

    bad = (*rows, _row(3, "d", audio_member="d.wav", fps=29.97), _row(4, "e", audio_member="e.wav"))
    with pytest.raises(DataContractError, match="2 H3 audio rows fail preflight") as caught:
        store.preflight(bad)
    assert "d: " in str(caught.value) and "29.97 fps" in str(caught.value)
    assert "e: " in str(caught.value) and "no source fps" in str(caught.value)


def _wav_header_only(declared_samples: int, *, data_size: int | None = None) -> bytes:

    size = declared_samples * 8 if data_size is None else data_size
    fmt = (
        (3).to_bytes(2, "little")
        + (2).to_bytes(2, "little")
        + (32_000).to_bytes(4, "little")
        + (256_000).to_bytes(4, "little")
        + (8).to_bytes(2, "little")
        + (32).to_bytes(2, "little")
    )
    return (
        b"RIFF"
        + min(36 + size, 0xFFFFFFFF).to_bytes(4, "little")
        + b"WAVEfmt "
        + (16).to_bytes(4, "little")
        + fmt
        + b"data"
        + size.to_bytes(4, "little")
    )


def test_audio_preflight_reads_only_headers_and_reports_every_bad_row() -> None:
    long = 20_000 + WINDOW
    members = {
        "ok.wav": _float_wav(_ramp(2, long)),
        "rate.wav": _float_wav(_ramp(2, long), rate=48_000),
        "short.wav": _float_wav(_ramp(2, 20_000 + WINDOW - 801)),
        "padded.wav": _float_wav(_ramp(2, 20_000 + WINDOW - 800)),
        "surround.wav": _float_wav(_ramp(3, long)),
        "streamed.wav": _wav_header_only(0, data_size=0xFFFFFFFF) + bytes(8 * long),
        "unfinalized.wav": _wav_header_only(0, data_size=0) + bytes(8 * long),
        "rf64.wav": b"RF64" + _float_wav(_ramp(2, long))[4:],
        "garbage.wav": b"ID3\x04" + bytes(64),
    }
    store = _Members(members)
    ok = (
        _row(0, "ok", audio_member="ok.wav", fps=24.0, audio_sample_offset=20_000),
        _row(1, "padded", audio_member="padded.wav", fps=24.0),
    )
    assert store.preflight(ok, starts=(15, 15)) == 2
    assert store.reads == []
    assert all(size == 1 << 16 for _, size in store.prefixes)

    bad_names = (
        "rate",
        "short",
        "surround",
        "streamed",
        "unfinalized",
        "rf64",
        "garbage",
        "missing",
    )
    bad = tuple(
        _row(index, name, audio_member=f"{name}.wav", fps=24.0)
        for index, name in enumerate(bad_names)
    )
    offset_rows = (
        _row(len(bad), "grid", audio_member="ok.wav", fps=24.0),
        _row(len(bad) + 1, "offset", audio_member="ok.wav", fps=24.0, audio_sample_offset=19_999),
    )
    rows = (*bad, *offset_rows)
    starts = (15,) * len(bad) + (16, 15)
    with pytest.raises(DataContractError, match="10 H3 audio rows fail preflight") as caught:
        store.preflight(rows, starts=starts)
    message = str(caught.value)
    for name, fragment in (
        ("rate", "must be 32000 Hz"),
        ("short", "short by 801"),
        ("surround", "mono or stereo"),
        ("streamed", "streamed"),
        ("unfinalized", "never finalized"),
        ("rf64", "RF64"),
        ("garbage", "not a RIFF/WAVE"),
        ("missing", "missing member"),
        ("grid", "multiple of 3"),
        ("offset", "audio_sample_offset=19999"),
    ):
        assert f"{name}: " in message and fragment in message, (name, message)
    assert store.reads == []


def test_tar_reader_returns_a_member_prefix_and_its_length(tmp_path: Path) -> None:
    import tarfile

    from sparkstreamer.data import LocalResolver, TarShardReader

    payload = _float_wav(_ramp(2, 4_000))
    shard = tmp_path / "shards" / "a.tar"
    shard.parent.mkdir()
    with tarfile.open(shard, "w") as archive:
        info = tarfile.TarInfo("clip.audio.wav")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    row = _row(0, "clip", shard="shards/a.tar")
    with TarShardReader(LocalResolver(tmp_path)) as shards:
        prefix, size = shards.read_prefix(row, "clip.audio.wav", 64)
        assert prefix == payload[:64] and size == len(payload)
        header = parse_wav_header(prefix, member_size=size)
        assert header.num_samples == 4_000 and header.channels == 2
        with pytest.raises(DataContractError, match="missing member"):
            shards.read_prefix(row, "other.wav", 64)


def test_window_audio_rechecks_the_source_frame_rate() -> None:
    payload = _float_wav(_ramp(2, WINDOW))
    with pytest.raises(DataContractError, match="25 fps"):
        _window_audio(
            format_version=H3_AV_PREENCODE_VERSION,
            index_values={"audio_member": "clip.wav"},
            start_frame=0,
            read_member=lambda member: payload,
            source_fps=25.0,
            sample_id="clip/s0000",
        )


def test_audio_declarations_without_a_member_do_not_become_silence() -> None:
    store = _Members({"a.wav": _float_wav(_ramp(2, WINDOW))})
    rows = (
        _row(0, "a", audio_member="a.wav", fps=24.0),
        _row(1, "b", audio_sample_offset=0, audio_latents=263, fps=24.0),
        _row(2, "c", audio_member="", fps=24.0),
        _row(3, "d", fps=24.0),
    )
    with pytest.raises(DataContractError, match="2 H3 audio rows fail preflight") as caught:
        store.preflight(rows)
    message = str(caught.value)
    assert "b: declares ['audio_latents', 'audio_sample_offset']" in message
    assert "c: declares ['audio_member']" in message
    assert "d: " not in message


def test_an_index_without_any_audio_member_needs_explicit_consent() -> None:
    store = _Members({})
    silent = (_row(0, "a", fps=30.0), _row(1, "b"))
    with pytest.raises(DataContractError, match="found no audio_member"):
        store.preflight(silent)
    plans = [
        SimpleNamespace(row_ordinal=index, sample_id=row.sample_id, start_frame=0)
        for index, row in enumerate(silent)
    ]
    assert (
        _audio_preflight(
            format_version=H3_AV_PREENCODE_VERSION,
            plans=plans,
            rows=silent,
            read_member=store.read,
            read_prefix=store.read_prefix,
            allow_silent_corpus=True,
        )
        == 0
    )
    mixed = (*silent, _row(2, "c", audio_member="c.wav", fps=24.0))
    assert (
        _audio_preflight(
            format_version=H3_AV_PREENCODE_VERSION,
            plans=plans,
            rows=mixed,
            read_member=store.read,
            read_prefix=store.read_prefix,
        )
        == 0
    )


def test_allow_silent_corpus_is_a_boolean_option() -> None:
    config = load_config(ROOT / "sparkstreamer/configs/preencode-158f.yaml").mutable_copy()
    config["preencode"]["format_version"] = H3_AV_PREENCODE_VERSION
    config["preencode"]["allow_silent_corpus"] = True
    validate_h3_config(config)
    config["preencode"]["allow_silent_corpus"] = "yes"
    with pytest.raises(ConfigurationError, match="allow_silent_corpus must be boolean"):
        validate_h3_config(config)


def _pcm_bytes(values: np.ndarray, width: int) -> bytes:
    return b"".join(int(value).to_bytes(width, "little", signed=True) for value in values)


def _wav_from_pcm(pcm: bytes, *, tag: int, bits: int, channels: int = 2) -> bytes:
    block = channels * bits // 8
    fmt = (
        tag.to_bytes(2, "little")
        + channels.to_bytes(2, "little")
        + (32_000).to_bytes(4, "little")
        + (32_000 * block).to_bytes(4, "little")
        + block.to_bytes(2, "little")
        + bits.to_bytes(2, "little")
    )
    body = b"WAVEfmt " + (16).to_bytes(4, "little") + fmt + b"data"
    body += len(pcm).to_bytes(4, "little") + pcm
    return b"RIFF" + len(body).to_bytes(4, "little") + body


def test_float32_decoding_matches_the_float64_reference_bit_for_bit() -> None:
    rng = np.random.default_rng(7)
    for bits in (16, 24, 32):
        limit = 2 ** (bits - 1)
        ints = np.concatenate(
            [rng.integers(-limit, limit, size=4_094), [-limit, limit - 1]]
        ).astype(np.int64)
        decoded, _ = decode_wav_audio(_wav_from_pcm(_pcm_bytes(ints, bits // 8), tag=1, bits=bits))
        reference = (ints.astype(np.float64) / limit).astype(np.float32).reshape(-1, 2).T
        assert decoded.dtype == np.float32
        np.testing.assert_array_equal(decoded, reference)
    doubles = rng.normal(scale=3.0, size=4_096)
    decoded, info = decode_wav_audio(_wav_from_pcm(doubles.astype("<f8").tobytes(), tag=3, bits=64))
    assert info["encoding"] == "pcm_f64le"
    np.testing.assert_array_equal(decoded, doubles.astype(np.float32).reshape(-1, 2).T)


def test_each_wav_source_is_read_and_decoded_once(monkeypatch: pytest.MonkeyPatch) -> None:
    from sparkstreamer.backends.minimax_h3 import preencode_runner

    decodes: list[int] = []
    real = preencode_runner.decode_wav_audio

    def counting(payload: bytes) -> Any:
        decodes.append(len(payload))
        return real(payload)

    monkeypatch.setattr(preencode_runner, "decode_wav_audio", counting)
    payload = _float_wav(_ramp(2, 12_000 + WINDOW))
    reads: list[str] = []

    def read(member: str) -> bytes:
        reads.append(member)
        return payload

    cache = preencode_runner._DecodedAudioCache(max_items=2)
    windows = {}
    for start in (0, 3, 9):
        windows[start], _ = _window_audio(
            format_version=H3_AV_PREENCODE_VERSION,
            index_values={"audio_member": "clip.wav"},
            start_frame=start,
            read_member=read,
            source_fps=24.0,
            cache=cache,
            cache_scope="shards/a.tar",
        )
    assert reads == ["clip.wav"] and len(decodes) == 1
    assert windows[9][0, 0] == 12_000 and windows[3][0, 0] == 4_000
    _window_audio(
        format_version=H3_AV_PREENCODE_VERSION,
        index_values={"audio_member": "clip.wav"},
        start_frame=0,
        read_member=read,
        source_fps=24.0,
        cache=cache,
        cache_scope="shards/b.tar",
    )
    assert len(decodes) == 2
    calls = []
    cache.get("third", lambda: calls.append(1) or ("w", {}))
    cache.get(("shards/a.tar", "clip.wav"), lambda: calls.append(2) or ("w", {}))
    assert calls == [1, 2]


class _FlagRecordingVAE(_StubAudioVAE):

    def __init__(self, *, dtype: Any = None) -> None:
        super().__init__()
        if dtype is not None:
            self.weight = torch.nn.Parameter(torch.zeros(1, dtype=dtype))
        self.flags: list[tuple[bool, bool]] = []

    def encode(self, value: Any, *, return_dict: bool) -> tuple[_Posterior]:
        self.flags.append((torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32))
        return super().encode(value, return_dict=return_dict)


@pytest.fixture
def tf32_on() -> Any:
    saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    yield
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved


def test_av1_audio_and_silence_encode_in_fp32_without_tf32(tf32_on: Any) -> None:
    vae = _FlagRecordingVAE(dtype=torch.float32)
    codec = _codec(H3_AV_PREENCODE_VERSION, vae)
    codec.encode_audio(torch.zeros((2, WINDOW)))
    codec._silence_latents()
    assert vae.flags == [(False, False), (False, False)]
    assert torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32


def test_v1_silence_keeps_the_callers_precision(tf32_on: Any) -> None:
    vae = _FlagRecordingVAE(dtype=torch.bfloat16)
    _codec(H3_PREENCODE_VERSION, vae)._silence_latents()
    assert vae.flags == [(True, True)]


def test_av1_refuses_a_non_fp32_audio_vae(tf32_on: Any) -> None:
    codec = _codec(H3_AV_PREENCODE_VERSION, _FlagRecordingVAE(dtype=torch.bfloat16))
    with pytest.raises(DataContractError, match="FP32 AudioVAE; weight is bfloat16"):
        codec.encode_audio(torch.zeros((2, WINDOW)))
    with pytest.raises(DataContractError, match="FP32 AudioVAE"):
        codec._silence_latents()
    assert torch.backends.cudnn.allow_tf32


def test_av1_preencode_loads_the_audio_vae_in_fp32(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    from sparkstreamer.backends.minimax_h3 import optional

    loads: dict[str, Any] = {}

    class _Component:
        @classmethod
        def from_pretrained(cls, root: str, *, subfolder: str, torch_dtype: Any) -> Any:
            loads[subfolder] = torch_dtype
            return torch.nn.Linear(1, 1)

    fake = types.ModuleType("diffusers")
    fake.AutoencoderKLMiniMaxH3 = _Component
    fake.AutoencoderKLMiniMaxH3Audio = _Component
    fake.MiniMaxH3Scheduler = _Component
    fake_transformers = types.ModuleType("transformers")
    for name in ("Qwen2TokenizerFast", "Qwen3VLForConditionalGeneration", "Qwen3VLProcessor"):
        setattr(fake_transformers, name, _Component)
    monkeypatch.setitem(sys.modules, "diffusers", fake)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr(optional, "require_h3_runtime", lambda: (torch, fake, fake_transformers))
    model = {"checkpoint_path": "/models/h3", "torch_dtype": "bfloat16"}
    common = {"device": torch.device("cpu"), "qwen": False, "video_vae": False}
    optional.load_conditioners(model, schedulers=False, **common)
    assert loads == {"audio_vae": torch.bfloat16}
    optional.load_conditioners(model, schedulers=False, audio_vae_dtype=torch.float32, **common)
    assert loads == {"audio_vae": torch.float32}


def test_profile_records_audio_vae_precision() -> None:
    from sparkstreamer.backends.minimax_h3.artifacts import h3_audio_profile

    assert h3_audio_profile()["precision"] == "fp32"
    assert h3_audio_profile()["tf32"] == "off"


def test_window_rms_is_recorded_in_dbfs_without_normalizing() -> None:
    from sparkstreamer.backends.minimax_h3.raw_data import audio_window_levels

    t = np.arange(WINDOW, dtype=np.float64) / 32_000
    left = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    window = np.stack([left, np.zeros_like(left)])
    levels = audio_window_levels(window)
    sine_dbfs = 20 * np.log10(0.5 / np.sqrt(2))
    assert levels["rms_dbfs_channels"][0] == pytest.approx(sine_dbfs, abs=1e-3)
    assert levels["rms_dbfs_channels"][1] is None
    assert levels["rms_dbfs"] == pytest.approx(sine_dbfs - 10 * np.log10(2), abs=1e-3)
    assert audio_window_levels(np.zeros((2, 8), np.float32))["rms_dbfs"] is None
    assert "lufs" not in levels
    np.testing.assert_array_equal(window[0], left)


def test_lufs_is_added_when_pyloudnorm_is_available(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    from sparkstreamer.backends.minimax_h3.raw_data import audio_window_levels

    fake = types.ModuleType("pyloudnorm")

    class Meter:
        def __init__(self, rate: int) -> None:
            assert rate == 32_000

        def integrated_loudness(self, data: np.ndarray) -> float:
            assert data.shape == (8, 2)
            return -23.0

    fake.Meter = Meter
    monkeypatch.setitem(sys.modules, "pyloudnorm", fake)
    assert audio_window_levels(np.full((2, 8), 0.1, np.float32))["lufs"] == -23.0


def test_window_audio_manifest_carries_the_level() -> None:
    _, record = _window_audio(
        format_version=H3_AV_PREENCODE_VERSION,
        index_values={"audio_member": "clip.wav"},
        start_frame=0,
        read_member=lambda member: _float_wav(np.full((2, WINDOW), 0.25, np.float32)),
        source_fps=24.0,
    )
    assert record["rms_dbfs"] == pytest.approx(20 * np.log10(0.25), abs=1e-4)
    json.dumps(record)


def test_real_audio_latents_compare_by_relative_l2() -> None:
    from sparkstreamer.backends.minimax_h3.codec import h3_audio_latents_close, h3_audio_relative_l2

    base = torch.randn((32, 263), generator=torch.Generator().manual_seed(1))
    drift = base * (1 + 2.7e-4)
    assert not torch.equal(base, drift)
    assert h3_audio_latents_close(base, drift)
    assert h3_audio_latents_close(base.to(torch.bfloat16), drift.to(torch.bfloat16))
    assert not h3_audio_latents_close(base, base * 1.05)
    assert h3_audio_relative_l2(np.zeros(3), np.zeros(3)) == 0.0
    with pytest.raises(ValueError, match="shape"):
        h3_audio_relative_l2(np.zeros(3), np.zeros(4))


def test_mono_windows_are_marked_by_tolerance() -> None:
    from sparkstreamer.backends.minimax_h3.preencode_runner import _mono_record

    rng = np.random.default_rng(3)
    left = rng.normal(size=WINDOW).astype(np.float32)
    latent = torch.randn((32, 263), generator=torch.Generator().manual_seed(2))
    duplicated = _mono_record(np.stack([left, left]), torch.stack([latent, latent + 1e-6]))
    assert duplicated["audio_mono"] and duplicated["waveform_channels_identical"]

    nearly = _mono_record(np.stack([left, left + 1e-7]), torch.stack([latent, latent * (1 + 5e-3)]))
    assert nearly["audio_mono"] and not nearly["waveform_channels_identical"]
    assert nearly["latent_channels_relative_l2"] == pytest.approx(5e-3 / (1 + 5e-3), rel=1e-3)

    wide = _mono_record(np.stack([left, -left]), torch.stack([latent, -latent]))
    assert not wide["audio_mono"]
    json.dumps(wide)


def test_profile_records_the_comparison_tolerances() -> None:
    from sparkstreamer.backends.minimax_h3.artifacts import h3_audio_profile

    profile = h3_audio_profile()
    assert profile["comparison"] == {
        "real_audio_latents": {"metric": "relative_l2", "tolerance": 0.01},
        "silence": "bitwise",
    }
    assert "within_tolerance" in profile["mono_detection"]


VIDEO_SPAN_SAMPLES = round(158 / 24 * 32_000)


def test_the_audio_window_is_exactly_263_hops_not_the_video_span() -> None:
    from sparkstreamer.backends.minimax_h3.raw_data import h3_audio_window_plan

    assert WINDOW == 263 * 800 == 210_400
    assert VIDEO_SPAN_SAMPLES == 210_667
    window, record = decode_audio_window(_float_wav(_ramp(2, VIDEO_SPAN_SAMPLES + 100)), 0)
    assert window.shape == (2, 210_400) and record["window_samples"] == 210_400
    assert window[0, -1] == 210_399
    plan = h3_audio_window_plan(
        sample_rate=32_000, channels=2, num_samples=VIDEO_SPAN_SAMPLES, start_frame=0
    )
    assert plan["window_samples"] == 210_400 and plan["right_pad_samples"] == 0


def test_encode_audio_accepts_only_the_263_hop_window() -> None:
    codec = _codec(H3_AV_PREENCODE_VERSION)
    assert tuple(codec.encode_audio(torch.zeros((2, 210_400))).shape) == (2, 32, 263)
    for samples in (VIDEO_SPAN_SAMPLES, 264 * 800, 210_399):
        with pytest.raises(DataContractError, match=r"\[2,210400\]"):
            codec.encode_audio(torch.zeros((2, samples)))
