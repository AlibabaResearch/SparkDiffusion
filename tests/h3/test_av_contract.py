# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sparkstreamer.backends.minimax_h3.artifacts import (
    h3_audio_profile,
    h3_encoder_contract,
    h3_silence_profile,
    read_encoder_contract,
)
from sparkstreamer.backends.minimax_h3.codec import (
    H3_AUDIO_WINDOW_SAMPLES,
    H3_AV_PREENCODE_VERSION,
    H3_PREENCODE_VERSION,
    h3_audio_sample_offset,
)
from sparkstreamer.errors import DataContractError
from sparkstreamer.preencode import EncoderContract, TensorSpec, validate_encoded_tensors

V1_CONTRACT_DIGEST = "ef04f7e301ec935fe36b693867a4947683d82a43f7b88fce61766321219353ad"
V1_BOUND_CONTRACT_DIGEST = "77159cbc61e44fb6b87b57a2679508ba9fad3bd8781e7fdb859fb57fc36ec02e"


SILENCE_DIGEST = "5" * 64


def _av_contract(**overrides: object) -> EncoderContract:
    values: dict[str, object] = {
        "encoder_identity": "unit-test",
        "silence_artifact_profile": h3_silence_profile(),
        "format_version": H3_AV_PREENCODE_VERSION,
        "silence_latents_digest": SILENCE_DIGEST,
        **overrides,
    }
    return h3_encoder_contract(**values)


def _write(path: Path, payload: dict[str, object]) -> Path:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def test_v1_encoder_contract_digest_is_unchanged() -> None:
    plain = h3_encoder_contract(encoder_identity="official-minimax-h3-codec")
    bound = h3_encoder_contract(
        encoder_identity="official-minimax-h3-codec",
        silence_artifact_profile=h3_silence_profile(),
    )
    assert plain.format_version == H3_PREENCODE_VERSION
    assert plain.digest == V1_CONTRACT_DIGEST
    assert bound.digest == V1_BOUND_CONTRACT_DIGEST
    assert "audio_encoding_profile" not in bound.extras


def test_av1_encoder_contract_round_trips_through_json(tmp_path: Path) -> None:
    contract = _av_contract()
    specs = {spec.name: spec for spec in contract.tensors}
    assert tuple(specs["audio_latents"].shape) == (2, 32, 263)
    assert specs["audio_latents"].dtype == "bfloat16"
    assert tuple(specs["audio_present"].shape) == ()
    assert specs["audio_present"].dtype == "uint8"
    assert contract.extras["audio_encoding_profile"] == h3_audio_profile()
    assert contract.extras["silence_artifact_profile"] == h3_silence_profile()
    assert contract.extras["silence_latents_digest"] == SILENCE_DIGEST

    path = _write(tmp_path / "encoder-contract.json", contract.as_dict())
    loaded, profile = read_encoder_contract(path)
    assert profile == json.loads(json.dumps(contract.as_dict(), sort_keys=True))
    restored = EncoderContract(
        **{
            **{key: value for key, value in loaded.items() if key != "tensors"},
            "tensors": tuple(TensorSpec(**value) for value in loaded["tensors"]),
        }
    )
    assert restored.digest == contract.digest
    assert contract.digest not in {V1_CONTRACT_DIGEST, V1_BOUND_CONTRACT_DIGEST}


def test_audio_profile_records_the_encoding_convention() -> None:
    profile = h3_audio_profile()
    assert profile["posterior"] == "mode"
    assert profile["normalization"] == "audio_vae.config.latents_mean_std"
    assert profile["audio_sampling_rate"] == 32_000
    assert profile["audio_hop_length"] == 800
    assert profile["channel_encoding"] == "left_right_as_batch"
    assert profile["window_encoding"] == "independent_per_training_window"
    assert profile["loudness_normalization"] == "none"
    assert profile["start_frame_multiple"] == 3
    assert profile["audio_rows_source_fps"] == 24.0
    assert profile["audio_rows_source_fps_tolerance"] == 1e-3
    assert profile["short_tail_policy"] == "zero_pad_right"
    assert profile["max_right_pad_samples"] == 800
    assert profile["window_samples"] == H3_AUDIO_WINDOW_SAMPLES == 263 * 800
    assert json.loads(json.dumps(profile)) == profile


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("posterior", "sample"),
        ("loudness_normalization", "ebu_r128"),
        ("window_encoding", "slice_of_full_clip"),
        ("audio_sampling_rate", 48_000),
    ),
)
def test_av1_reader_rejects_a_different_audio_encoding_profile(
    tmp_path: Path, field: str, value: object
) -> None:
    payload = _av_contract().as_dict()
    payload["extras"]["audio_encoding_profile"] = {**h3_audio_profile(), field: value}
    path = _write(tmp_path / "encoder-contract.json", payload)
    with pytest.raises(DataContractError, match="audio encoding profile differs"):
        read_encoder_contract(path)


def test_av1_reader_requires_bound_silence_and_exact_tensors(tmp_path: Path) -> None:
    unbound = h3_encoder_contract(
        encoder_identity="unit-test", format_version=H3_AV_PREENCODE_VERSION
    ).as_dict()
    with pytest.raises(DataContractError, match="must bind its encoded-silence"):
        read_encoder_contract(_write(tmp_path / "unbound.json", unbound))

    as_bool = _av_contract().as_dict()
    for spec in as_bool["tensors"]:
        if spec["name"] == "audio_present":
            spec["dtype"] = "bool"
    with pytest.raises(DataContractError, match="tensor and encoding profile"):
        read_encoder_contract(_write(tmp_path / "bool.json", as_bool))

    without_present = _av_contract().as_dict()
    without_present["tensors"] = [
        spec for spec in without_present["tensors"] if spec["name"] != "audio_present"
    ]
    with pytest.raises(DataContractError, match="tensor and encoding profile"):
        read_encoder_contract(_write(tmp_path / "missing.json", without_present))


def test_v1_reader_rejects_audio_declarations_and_unknown_versions(tmp_path: Path) -> None:
    v1 = h3_encoder_contract(encoder_identity="unit-test").as_dict()
    with_audio = json.loads(json.dumps(v1))
    with_audio["tensors"].append({"name": "audio_latents", "shape": [2, 32, 263], "dtype": "bf16"})
    with pytest.raises(DataContractError, match="must not declare per-sample audio"):
        read_encoder_contract(_write(tmp_path / "v1-audio.json", with_audio))

    with_profile = json.loads(json.dumps(v1))
    with_profile["extras"]["audio_encoding_profile"] = h3_audio_profile()
    with pytest.raises(DataContractError, match="must not declare per-sample audio"):
        read_encoder_contract(_write(tmp_path / "v1-profile.json", with_profile))

    unknown = {**json.loads(json.dumps(v1)), "format_version": "h3.158f.v2"}
    with pytest.raises(DataContractError, match="unsupported H3 preencode format_version"):
        read_encoder_contract(_write(tmp_path / "unknown.json", unknown))
    with pytest.raises(DataContractError, match="unsupported H3 preencode format_version"):
        h3_encoder_contract(format_version="h3.158f.v2")


def test_scalar_tensor_specs_validate_uint8_presence() -> None:
    contract = _av_contract()
    torch = pytest.importorskip("torch")
    values = {
        "target_latents": torch.zeros((24, 47, 48, 84), dtype=torch.bfloat16),
        "anchor_latents": torch.zeros((24, 1, 48, 84), dtype=torch.bfloat16),
        "prompt_embeds": torch.zeros((3, 5120), dtype=torch.bfloat16),
        "text_token_tags": torch.zeros(3, dtype=torch.int64),
        "source_frame_indices": torch.arange(158, dtype=torch.int64),
        "camera_c2w": torch.eye(4).repeat(158, 1, 1),
        "camera_K": torch.eye(3).repeat(158, 1, 1),
        "audio_latents": torch.zeros((2, 32, 263), dtype=torch.bfloat16),
        "audio_present": torch.tensor(1, dtype=torch.uint8),
    }
    validate_encoded_tensors(values, contract)
    with pytest.raises(DataContractError, match=r"audio_present.*shape"):
        validate_encoded_tensors(
            {**values, "audio_present": torch.ones(1, dtype=torch.uint8)}, contract
        )
    with pytest.raises(DataContractError, match=r"audio_present.*dtype"):
        validate_encoded_tensors({**values, "audio_present": torch.tensor(True)}, contract)
    with pytest.raises(DataContractError, match="requires name, shape"):
        TensorSpec("scalar", None, "uint8")
    assert np.asarray(values["audio_present"]).shape == ()


@pytest.mark.parametrize(
    ("start", "offset"), ((0, 0), (3, 4_000), (15, 20_000), (84, 112_000), (999, 1_332_000))
)
def test_audio_offset_is_exact_for_three_frame_aligned_starts(start: int, offset: int) -> None:
    assert h3_audio_sample_offset(start) == offset
    assert offset * 24 == start * 32_000


@pytest.mark.parametrize("start", (1, 2, 4, 85, 157))
def test_audio_offset_rejects_starts_off_the_three_frame_grid(start: int) -> None:
    with pytest.raises(ValueError, match="multiple of 3"):
        h3_audio_sample_offset(start)


def test_audio_offset_rejects_negative_and_non_integer_starts() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        h3_audio_sample_offset(-3)
    with pytest.raises(TypeError, match="integer"):
        h3_audio_sample_offset(True)
    with pytest.raises(TypeError, match="integer"):
        h3_audio_sample_offset(3.0)


def test_av1_contract_binds_the_exact_silence_bits(tmp_path: Path) -> None:
    with pytest.raises(DataContractError, match="64 lowercase hex"):
        _av_contract(silence_latents_digest=None)
    with pytest.raises(DataContractError, match="64 lowercase hex"):
        _av_contract(silence_latents_digest="Z" * 64)
    with pytest.raises(DataContractError, match="records silence bits"):
        h3_encoder_contract(
            encoder_identity="unit-test",
            silence_artifact_profile=h3_silence_profile(),
            silence_latents_digest=SILENCE_DIGEST,
        )
    other = _av_contract(silence_latents_digest="6" * 64)
    assert other.digest != _av_contract().digest

    missing = _av_contract().as_dict()
    del missing["extras"]["silence_latents_digest"]
    with pytest.raises(DataContractError, match="64 lowercase hex"):
        read_encoder_contract(_write(tmp_path / "missing-digest.json", missing))


def test_silence_digest_tracks_dtype_shape_and_bits() -> None:
    torch = pytest.importorskip("torch")
    from sparkstreamer.backends.minimax_h3.artifacts import h3_silence_digest

    base = torch.zeros((2, 32, 263), dtype=torch.bfloat16)
    changed = base.clone()
    changed[1, 31, 262] = 2.0**-10
    assert h3_silence_digest(base) == h3_silence_digest(base.clone())
    assert h3_silence_digest(base) != h3_silence_digest(changed)
    assert h3_silence_digest(base) != h3_silence_digest(base.float())
    assert h3_silence_digest(base) != h3_silence_digest(base.reshape(2, 263, 32))
