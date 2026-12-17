# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import random
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sparkstreamer.backends.minimax_h3.artifacts import (
    H3_READER_SAMPLING_VERSION,
    SparkARCameraFilterError,
    SparkARPreencodedStream,
    h3_encoder_contract,
    h3_silence_digest,
    h3_silence_profile,
    read_audio_tensors,
)
from sparkstreamer.backends.minimax_h3.codec import H3_AV_PREENCODE_VERSION, H3_PREENCODE_VERSION
from sparkstreamer.errors import DataContractError
from sparkstreamer.preencode import EncodedPayload, EncoderContract, write_index, write_shard
from sparkstreamer.runtime import Topology

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")


SILENCE = torch.randn((2, 32, 263), generator=torch.Generator().manual_seed(2)).to(torch.bfloat16)


def _contract(
    version: str, *, identity: str = "unit-test", silence: Any = SILENCE
) -> EncoderContract:
    return h3_encoder_contract(
        encoder_identity=identity,
        silence_artifact_profile=h3_silence_profile(),
        format_version=version,
        silence_latents_digest=(
            h3_silence_digest(silence) if version == H3_AV_PREENCODE_VERSION else None
        ),
    )


def _video_tensors(start: int) -> dict[str, Any]:
    return {
        "target_latents": torch.zeros((24, 47, 48, 84), dtype=torch.bfloat16),
        "anchor_latents": torch.zeros((24, 1, 48, 84), dtype=torch.bfloat16),
        "prompt_embeds": torch.zeros((3, 5120), dtype=torch.bfloat16),
        "text_token_tags": torch.tensor([1, 0, 1], dtype=torch.int64),
        "source_frame_indices": torch.arange(start, start + 158, dtype=torch.int64),
        "camera_c2w": torch.eye(4, dtype=torch.float32).repeat(158, 1, 1),
        "camera_K": torch.eye(3, dtype=torch.float32).repeat(158, 1, 1),
    }


def _audio(seed: int) -> Any:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn((2, 32, 263), generator=generator).to(torch.bfloat16)


def _sample(
    sample_id: str,
    *,
    start: int,
    stored_format: str,
    row_format: str | None,
    contract: EncoderContract,
    audio: Any | None = None,
    present: int | None = None,
    extra: dict[str, Any] | None = None,
) -> EncodedPayload:
    values = _video_tensors(start)
    if audio is not None:
        values["audio_latents"] = audio
    if present is not None:
        values["audio_present"] = torch.tensor(present, dtype=torch.uint8)
    values.update(extra or {})
    metadata: dict[str, Any] = {"source_fps": 24.0}
    if row_format is not None:
        metadata["format_version"] = row_format
    return EncodedPayload(
        sample_id=sample_id,
        key=sample_id,
        source_sample_id=sample_id,
        start_frame=start,
        source_frame_indices=tuple(range(start, start + 158)),
        encoder_contract_digest=contract.digest,
        members={
            "tensors.safetensors": safetensors_torch.save(
                values, metadata={"format": stored_format}
            )
        },
        metadata=metadata,
    )


def _stream(
    tmp_path: Path,
    contract: EncoderContract,
    samples: list[EncodedPayload],
    *,
    bind: Any = SILENCE,
    silent_v1_rows: bool = False,
    num_workers: int = 1,
) -> Any:
    receipt = write_shard(tmp_path, "shards/part-000000.tar", samples)
    write_index(tmp_path / "index.jsonl", receipt.rows)
    contract_path = tmp_path / "encoder-contract.json"
    contract_path.write_text(json.dumps(contract.as_dict(), indent=2) + "\n", encoding="utf-8")
    stream = SparkARPreencodedStream(
        root=str(tmp_path),
        index=str(tmp_path / "index.jsonl"),
        topology=Topology(1, 0, 1, 0, sp_size=1),
        seed=42,
        encoder_contract_path=str(contract_path),
        shuffle_buffer=1,
        num_workers=num_workers,
        **({"silent_v1_rows": True} if silent_v1_rows else {}),
    )
    if bind is not None and contract.format_version == H3_AV_PREENCODE_VERSION:
        stream.bind_silence_latents(bind)
    return stream


def _drain(stream: Any, count: int) -> dict[str, Any]:
    try:
        batches = [stream.next() for _ in range(count)]
    finally:
        stream.close()
    return {batch.sample_id: batch for batch in batches}


def test_v1_reader_keeps_audio_fields_empty(tmp_path: Path) -> None:
    contract = _contract(H3_PREENCODE_VERSION)
    sample = _sample(
        "v1-a",
        start=0,
        stored_format=H3_PREENCODE_VERSION,
        row_format=H3_PREENCODE_VERSION,
        contract=contract,
    )
    batch = _drain(_stream(tmp_path, contract, [sample]), 1)["v1-a"]
    assert batch.audio_latents is None
    assert batch.audio_present is None
    assert tuple(batch.target_latents.shape) == (24, 47, 48, 84)


def test_av1_reader_yields_validated_audio_and_presence(tmp_path: Path) -> None:
    contract = _contract(H3_AV_PREENCODE_VERSION)
    audio = _audio(1)
    silence = SILENCE.clone()
    samples = [
        _sample(
            "av-present",
            start=0,
            stored_format=H3_AV_PREENCODE_VERSION,
            row_format=H3_AV_PREENCODE_VERSION,
            contract=contract,
            audio=audio,
            present=1,
        ),
        _sample(
            "av-absent",
            start=3,
            stored_format=H3_AV_PREENCODE_VERSION,
            row_format=H3_AV_PREENCODE_VERSION,
            contract=contract,
            audio=silence,
            present=0,
        ),
    ]
    batches = _drain(_stream(tmp_path, contract, samples), 2)
    assert batches["av-present"].audio_present is True
    assert batches["av-absent"].audio_present is False
    assert batches["av-present"].audio_latents.dtype == torch.bfloat16
    assert torch.equal(batches["av-present"].audio_latents, audio)
    assert torch.equal(batches["av-absent"].audio_latents, silence)


def _av_tensors(**changes: Any) -> dict[str, Any]:
    values = {
        **_video_tensors(0),
        "audio_latents": _audio(3),
        "audio_present": torch.tensor(1, dtype=torch.uint8),
    }
    for name, value in changes.items():
        if value is None:
            values.pop(name)
        else:
            values[name] = value
    return values


def _read(
    values: dict[str, Any],
    *,
    stored_format: str = H3_AV_PREENCODE_VERSION,
    silence: Any = SILENCE,
) -> Any:
    payload = safetensors_torch.save(values, metadata={"format": stored_format})
    return read_audio_tensors(
        safetensors_torch.load(payload),
        payload=payload,
        encoder_profile=json.loads(json.dumps(_contract(H3_AV_PREENCODE_VERSION).as_dict())),
        sample_id="unit",
        silence_latents=silence,
    )


def test_av1_audio_tensor_validation_is_strict() -> None:
    audio, present = _read(_av_tensors())
    assert present is True and tuple(audio.shape) == (2, 32, 263)
    nonfinite = _audio(4)
    nonfinite[1, 2, 3] = float("nan")
    cases = (
        ({"audio_latents": torch.zeros((2, 32, 262), dtype=torch.bfloat16)}, r"\[2,32,263\]"),
        ({"audio_latents": torch.zeros((2, 32, 263), dtype=torch.float32)}, "BF16"),
        ({"audio_latents": nonfinite}, "non-finite"),
        ({"audio_present": torch.tensor(2, dtype=torch.uint8)}, "0 or 1"),
        ({"audio_present": torch.tensor(True)}, "uint8 scalar"),
        ({"audio_present": torch.ones(1, dtype=torch.uint8)}, "uint8 scalar"),
        ({"audio_present": None}, "tensors differ"),
        ({"camera_token_K": torch.eye(3).repeat(2, 1, 1)}, "tensors differ"),
    )
    for changes, message in cases:
        with pytest.raises(DataContractError, match=message):
            _read(_av_tensors(**changes))
    with pytest.raises(DataContractError, match="tensor format"):
        _read(_av_tensors(), stored_format=H3_PREENCODE_VERSION)


def test_v1_run_rejects_an_av1_row_before_training(tmp_path: Path) -> None:
    v1 = _contract(H3_PREENCODE_VERSION)
    av1 = _contract(H3_AV_PREENCODE_VERSION)
    samples = [
        _sample(
            "v1-a",
            start=0,
            stored_format=H3_PREENCODE_VERSION,
            row_format=H3_PREENCODE_VERSION,
            contract=v1,
        ),
        _sample(
            "av-a",
            start=3,
            stored_format=H3_AV_PREENCODE_VERSION,
            row_format=H3_AV_PREENCODE_VERSION,
            contract=av1,
            audio=_audio(5),
            present=1,
        ),
    ]
    with pytest.raises(DataContractError, match="cannot be mixed"):
        _stream(tmp_path, v1, samples)


def test_v1_run_rejects_unlabelled_audio_tensors_at_read(tmp_path: Path) -> None:
    v1 = _contract(H3_PREENCODE_VERSION)
    sample = _sample(
        "unlabelled",
        start=0,
        stored_format=H3_PREENCODE_VERSION,
        row_format=None,
        contract=v1,
        audio=_audio(6),
        present=1,
    )
    stream = _stream(tmp_path, v1, [sample])
    try:
        with pytest.raises(DataContractError, match="cannot be mixed"):
            stream.next()
    finally:
        stream.close()


@pytest.mark.parametrize("row_format", (H3_PREENCODE_VERSION, None))
def test_av1_run_rejects_v1_or_unlabelled_rows(tmp_path: Path, row_format: str | None) -> None:
    av1 = _contract(H3_AV_PREENCODE_VERSION)
    sample = _sample(
        "v1-a",
        start=0,
        stored_format=H3_PREENCODE_VERSION,
        row_format=row_format,
        contract=av1,
    )
    match = "cannot be mixed" if row_format else r"lacks its h3\.158f\.av1 generation"
    with pytest.raises(DataContractError, match=match):
        _stream(tmp_path, av1, [sample])


def test_av1_run_rejects_rows_from_another_av1_contract(tmp_path: Path) -> None:
    selected = _contract(H3_AV_PREENCODE_VERSION, identity="codec-a")
    other = _contract(H3_AV_PREENCODE_VERSION, identity="codec-b")
    sample = _sample(
        "av-a",
        start=0,
        stored_format=H3_AV_PREENCODE_VERSION,
        row_format=H3_AV_PREENCODE_VERSION,
        contract=other,
        audio=_audio(7),
        present=1,
    )
    with pytest.raises(DataContractError, match=r"different h3\.158f\.av1 contract"):
        _stream(tmp_path, selected, [sample])


def test_av1_run_rejects_a_mislabelled_v1_payload_at_read(tmp_path: Path) -> None:
    av1 = _contract(H3_AV_PREENCODE_VERSION)
    sample = _sample(
        "mislabelled",
        start=0,
        stored_format=H3_PREENCODE_VERSION,
        row_format=H3_AV_PREENCODE_VERSION,
        contract=av1,
    )
    stream = _stream(tmp_path, av1, [sample])
    try:
        with pytest.raises(DataContractError, match="tensor format"):
            stream.next()
    finally:
        stream.close()


def test_av1_absent_rows_must_hold_the_bound_silence() -> None:
    absent = _av_tensors(audio_present=torch.tensor(0, dtype=torch.uint8))
    with pytest.raises(DataContractError, match="does not hold the run's shared encoded silence"):
        _read(absent)
    audio, present = _read(
        _av_tensors(audio_latents=SILENCE.clone(), audio_present=absent["audio_present"])
    )
    assert present is False and torch.equal(audio, SILENCE)
    with pytest.raises(DataContractError, match="requires the run's encoded silence"):
        _read(_av_tensors(), silence=None)


def test_av1_stream_binds_only_the_contract_silence(tmp_path: Path) -> None:
    contract = _contract(H3_AV_PREENCODE_VERSION)
    sample = _sample(
        "av-absent",
        start=0,
        stored_format=H3_AV_PREENCODE_VERSION,
        row_format=H3_AV_PREENCODE_VERSION,
        contract=contract,
        audio=SILENCE.clone(),
        present=0,
    )
    stream = _stream(tmp_path, contract, [sample], bind=None)
    try:
        with pytest.raises(DataContractError, match="encoded with a different silence"):
            stream.bind_silence_latents(_audio(99))
        with pytest.raises(DataContractError, match="requires the run's encoded silence"):
            stream.next()
        stream.bind_silence_latents(SILENCE.clone())
        assert stream.next().audio_present is False
    finally:
        stream.close()


def test_av1_reader_rejects_264_latent_windows() -> None:
    with pytest.raises(DataContractError, match=r"\[2,32,263\]"):
        _read(_av_tensors(audio_latents=torch.zeros((2, 32, 264), dtype=torch.bfloat16)))


def _identity_stream(tmp_path: Path, *, row_changes=None, whitespace=False, **settings):
    tmp_path.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "sample_id": f"sample-{number}",
            "key": f"sample-{number}",
            "shard": "shards/part.tar",
            "num_frames": 158,
            "start_frame": 0,
            "h3_preencoded_member": f"samples/{number}.safetensors",
            "metadata": {"source_fps": 24.0, "audit": {"label": "original"}},
        }
        for number in range(3)
    ]
    rows[0].update(row_changes or {})
    index = tmp_path / ("reformatted.jsonl" if whitespace else "index.jsonl")
    index.write_text(
        "".join(
            json.dumps(
                row, sort_keys=whitespace, separators=(",", ":") if whitespace else None
            ) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )
    contract = tmp_path / ("relocated-contract.json" if whitespace else "encoder-contract.json")
    contract.write_text(
        json.dumps(_contract(H3_PREENCODE_VERSION).as_dict(), indent=2 if whitespace else None),
        encoding="utf-8",
    )
    return SparkARPreencodedStream(
        root=str(tmp_path), index=str(index), encoder_contract_path=str(contract),
        topology=settings.pop("topology", Topology(1, 0, 1, 0)),
        seed=settings.pop("seed", 42), shuffle_buffer=settings.pop("shuffle_buffer", 1),
        num_workers=settings.pop("num_workers", 2), **settings,
    )


def test_production_reader_v4_identity_is_path_and_json_whitespace_independent(tmp_path) -> None:
    first = _identity_stream(tmp_path / "first")
    relocated = _identity_stream(tmp_path / "other", whitespace=True)
    try:
        state = first.state_dict()
        assert state["schema"] == "sparkstreamer.minimax-h3-reader.v4"
        assert state["sampling_version"] == H3_READER_SAMPLING_VERSION
        assert H3_READER_SAMPLING_VERSION == "h3-finite-worker-epochs.v1"
        assert len(state["reader_identity_digest"]) == 64
        relocated.validate_state_dict(state)
        relocated.load_state_dict(state)
        assert first.state_dict() == relocated.state_dict()
    finally:
        first.close()
        relocated.close()


@pytest.mark.parametrize(
    "changes",
    [
        {"h3_preencoded_member": "samples/replaced.safetensors"},
        {"manifest_member": "samples/replaced.manifest.json"},
        {"encoder_contract_digest": "e" * 64},
        {"fps": 24.0},
        {"num_frames": None},
        {"metadata": {"source_fps": 24.0, "audit": {"label": "changed"}}},
        {"previously_unused_metadata": {"nested": [1, 2, 3]}},
    ],
)
def test_reader_full_index_row_drift_fails_nonmutating_preflight(tmp_path, changes) -> None:
    original = _identity_stream(tmp_path / "original")
    changed = _identity_stream(tmp_path / "changed", row_changes=changes)
    try:
        state = original.state_dict()
        before = deepcopy(changed.state_dict())
        assert original.current_plan_fingerprint == changed.current_plan_fingerprint
        python_rng, torch_rng = random.getstate(), torch.random.get_rng_state().clone()
        numpy_rng = np.random.get_state()
        workers = tuple(changed.plan.workers)
        for method in (changed.validate_state_dict, changed.load_state_dict):
            with pytest.raises(DataContractError, match="index/sampling/topology identity changed"):
                method(state)
            assert changed.state_dict() == before
            assert all(a is b for a, b in zip(workers, changed.plan.workers, strict=True))
            assert random.getstate() == python_rng
            assert torch.equal(torch.random.get_rng_state(), torch_rng)
            after_numpy = np.random.get_state()
            assert np.array_equal(after_numpy[1], numpy_rng[1])
            assert after_numpy[0] == numpy_rng[0] and after_numpy[2:] == numpy_rng[2:]
    finally:
        original.close()
        changed.close()


@pytest.mark.parametrize(
    "settings",
    [
        {"seed": 43}, {"shuffle_buffer": 2}, {"num_workers": 4},
        {"topology": Topology(2, 0, 2, 0)}, {"camera_audit_latents": 45},
        {"fixed_validation_noise_seed": 100},
    ],
)
def test_reader_sampling_topology_and_filter_settings_are_resume_identity(
    tmp_path, settings
) -> None:
    original = _identity_stream(tmp_path / "original")
    changed = _identity_stream(tmp_path / "changed", **settings)
    try:
        with pytest.raises(DataContractError, match="identity changed"):
            changed.validate_state_dict(original.state_dict())
    finally:
        original.close()
        changed.close()


def test_reader_identity_remains_equal_for_logical_sp_peers(tmp_path) -> None:
    first = _identity_stream(tmp_path / "first", topology=Topology(2, 0, 2, 0, sp_size=2))
    peer = _identity_stream(tmp_path / "peer", topology=Topology(2, 1, 2, 1, sp_size=2))
    try:
        peer.validate_state_dict(first.state_dict())
        assert peer.state_dict() == first.state_dict()
    finally:
        first.close()
        peer.close()


def test_real_av_reader_rotates_camera_rejections_and_replays_epoch_stats(tmp_path) -> None:
    contract = _contract(H3_AV_PREENCODE_VERSION)
    bad_camera = torch.eye(4, dtype=torch.float32).repeat(158, 1, 1)
    bad_camera[1:, 0, 3] = 30.0
    samples = [
        _sample(
            f"sample-{number}", start=0, stored_format=H3_AV_PREENCODE_VERSION,
            row_format=H3_AV_PREENCODE_VERSION, contract=contract,
            audio=_audio(number + 10), present=1,
            extra={"camera_c2w": bad_camera} if number != 1 else None,
        )
        for number in range(3)
    ]
    original = _stream(tmp_path, contract, samples, num_workers=2)
    resumed = None
    try:
        first = original.next()
        assert first.sample_id == "sample-1"
        state = original.state_dict()
        assert state["epoch_filter_stats"] == {"accepted": 1, "rejected": 1}
        resumed = SparkARPreencodedStream(
            root=str(tmp_path), index=str(tmp_path / "index.jsonl"),
            encoder_contract_path=str(tmp_path / "encoder-contract.json"),
            topology=Topology(1, 0, 1, 0), seed=42, shuffle_buffer=1, num_workers=2,
        )
        resumed.bind_silence_latents(SILENCE)
        resumed.validate_state_dict(state)
        resumed.load_state_dict(state)
        for _ in range(3):
            expected, actual = original.next(), resumed.next()
            assert expected.sample_id == actual.sample_id == "sample-1"
            assert expected.plan_fingerprint == actual.plan_fingerprint
            assert torch.equal(expected.audio_latents, actual.audio_latents)
            assert expected.audio_present is actual.audio_present is True
            assert original.state_dict() == resumed.state_dict()
    finally:
        original.close()
        if resumed is not None:
            resumed.close()


def test_real_reader_all_camera_rejections_fail_within_one_nonempty_epoch(tmp_path) -> None:
    contract = _contract(H3_PREENCODE_VERSION)
    camera = torch.eye(4, dtype=torch.float32).repeat(158, 1, 1)
    camera[1:, 0, 3] = 30.0
    sample = _sample(
        "bad", start=0, stored_format=H3_PREENCODE_VERSION,
        row_format=H3_PREENCODE_VERSION, contract=contract, extra={"camera_c2w": camera},
    )
    stream = _stream(tmp_path, contract, [sample], num_workers=4)
    try:
        with pytest.raises(SparkARCameraFilterError, match="nonempty logical epoch 0.*1 rejected"):
            stream.next()
        state = stream.state_dict()
        assert state["epoch_filter_stats"] == {"accepted": 0, "rejected": 1}
        stream.validate_state_dict(state)
    finally:
        stream.close()


def test_v1_projection_of_an_av1_contract_is_the_v1_contract() -> None:
    from sparkstreamer.backends.minimax_h3.artifacts import _encoder_profile, h3_v1_projection

    av1 = _encoder_profile(_contract(H3_AV_PREENCODE_VERSION).as_dict())
    v1 = _encoder_profile(_contract(H3_PREENCODE_VERSION).as_dict())
    assert h3_v1_projection(av1) == v1


def test_silent_v1_rows_mix_released_rows_into_an_av1_run(tmp_path: Path) -> None:
    av1 = _contract(H3_AV_PREENCODE_VERSION)
    audio = _audio(5)
    samples = [
        _sample("v1-labelled", start=0, stored_format=H3_PREENCODE_VERSION,
                row_format=H3_PREENCODE_VERSION, contract=av1),
        _sample("v1-unlabelled", start=3, stored_format=H3_PREENCODE_VERSION,
                row_format=None, contract=av1),
        _sample("av-present", start=6, stored_format=H3_AV_PREENCODE_VERSION,
                row_format=H3_AV_PREENCODE_VERSION, contract=av1, audio=audio, present=1),
    ]
    batches = _drain(_stream(tmp_path, av1, samples, silent_v1_rows=True), 3)
    for name in ("v1-labelled", "v1-unlabelled"):
        assert batches[name].audio_present is False
        assert torch.equal(batches[name].audio_latents, SILENCE)
    assert batches["av-present"].audio_present is True
    assert torch.equal(batches["av-present"].audio_latents, audio)


def test_silent_v1_rows_still_check_av1_rows_and_v1_payloads(tmp_path: Path) -> None:
    av1 = _contract(H3_AV_PREENCODE_VERSION)
    other = _contract(H3_AV_PREENCODE_VERSION, identity="codec-b")
    foreign = _sample("av-other", start=0, stored_format=H3_AV_PREENCODE_VERSION,
                      row_format=H3_AV_PREENCODE_VERSION, contract=other, audio=_audio(7), present=1)
    with pytest.raises(DataContractError, match=r"different h3\.158f\.av1 contract"):
        _stream(tmp_path / "a", av1, [foreign], silent_v1_rows=True)
    hidden = _sample("v1-with-audio", start=0, stored_format=H3_AV_PREENCODE_VERSION,
                     row_format=None, contract=av1, audio=_audio(8), present=1)
    stream = _stream(tmp_path / "b", av1, [hidden], silent_v1_rows=True)
    try:
        with pytest.raises(DataContractError, match="indexed as h3.158f.v1 but holds"):
            stream.next()
    finally:
        stream.close()
    plain = _sample("v1-a", start=0, stored_format=H3_PREENCODE_VERSION, row_format=None, contract=av1)
    stream = _stream(tmp_path / "c", av1, [plain], bind=None, silent_v1_rows=True)
    try:
        with pytest.raises(DataContractError, match="bind_silence_latents"):
            stream.next()
    finally:
        stream.close()


def test_silent_v1_rows_need_an_av1_contract(tmp_path: Path) -> None:
    v1 = _contract(H3_PREENCODE_VERSION)
    sample = _sample("v1-a", start=0, stored_format=H3_PREENCODE_VERSION,
                     row_format=None, contract=v1)
    with pytest.raises(DataContractError, match="silent v1 rows need"):
        _stream(tmp_path, v1, [sample], silent_v1_rows=True)
