# Copyright 2026 SolarWM Contributors.
# Copyright (c) 2026 Alibaba Group Holding Limited. (modifications)
# SPDX-License-Identifier: Apache-2.0
# Modified from SolarWM: https://github.com/Junchao-cs/SolarWM (ce1da4e7705391eda8eeda6016c0fd3f614b975e).


from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from sparkstreamer.config.loader import canonical_json
from sparkstreamer.data import (
    CanonicalSampler,
    IndexRow,
    ReaderIdentity,
    SamplingConfig,
    TarShardReader,
    build_shard_prefetcher,
    read_index,
    resolver_from_config,
    select_index_rows,
)
from sparkstreamer.data.sampling import SamplePlan, plan_fingerprint
from sparkstreamer.errors import DataContractError
from sparkstreamer.preencode import EncoderContract, TensorSpec
from sparkstreamer.runtime import Topology
from sparkstreamer.runtime.serialization import canonical_json_bytes

from .camera import validate_absolute_c2w, validate_normalized_intrinsics
from .codec import (
    H3_AUDIO_FPS_TOLERANCE,
    H3_AUDIO_FRAME_STRIDE,
    H3_AUDIO_HIDDEN_DIM,
    H3_AUDIO_HOP_LENGTH,
    H3_AUDIO_LATENT_RTOL,
    H3_AUDIO_LATENTS,
    H3_AUDIO_MAX_RIGHT_PAD,
    H3_AUDIO_SAMPLES_PER_FRAME_STRIDE,
    H3_AUDIO_SAMPLING_RATE,
    H3_AUDIO_SOURCE_FPS,
    H3_AUDIO_WINDOW_SAMPLES,
    H3_AV_PREENCODE_VERSION,
    H3_PREENCODE_VERSION,
)
from .geometry import STABLE_STAGE0P5_GEOMETRY, latent_aligned_pixel_indices

H3_AUDIO_TENSORS = ("audio_latents", "audio_present")
H3_READER_SAMPLING_VERSION = "h3-finite-worker-epochs.v1"
H3_MAX_EMPTY_EPOCHS = 64


class SparkARCameraFilterError(DataContractError):
    pass


def h3_encoder_contract(
    *,
    encoder_identity: str = "official-minimax-h3",
    silence_artifact_profile: Mapping[str, Any] | None = None,
    format_version: str = H3_PREENCODE_VERSION,
    silence_latents_digest: str | None = None,
) -> EncoderContract:
    if format_version not in {H3_PREENCODE_VERSION, H3_AV_PREENCODE_VERSION}:
        raise DataContractError(f"unsupported H3 preencode format_version {format_version!r}")
    if silence_latents_digest is not None and (
        format_version != H3_AV_PREENCODE_VERSION or silence_artifact_profile is None
    ):
        raise DataContractError(
            f"only a silence-bound {H3_AV_PREENCODE_VERSION} contract records silence bits"
        )
    geometry = STABLE_STAGE0P5_GEOMETRY
    extras = {
        "encoder_identity": encoder_identity,
        "qwen_hidden_state": 50,
        "qwen_presentation": "<Picture 1> joint image+caption",
        "video_vae_posterior": "sample(seed=42)-fp16-round",
        "video_vae_normalization": "config.latents_mean_std",
        "source_fps_policy": "audit_only",
        "frame_sampling": "exact_contiguous",
    }
    if silence_artifact_profile is not None:
        silence_profile = json.loads(json.dumps(dict(silence_artifact_profile), sort_keys=True))
        if silence_profile != h3_silence_profile():
            raise DataContractError("H3 silence artifact profile is unsupported")
        extras["silence_artifact_profile"] = silence_profile
    tensors = (
        TensorSpec("target_latents", (24, 47, 48, 84), "bfloat16"),
        TensorSpec("anchor_latents", (24, 1, 48, 84), "bfloat16"),
        TensorSpec("prompt_embeds", (None, 5120), "bfloat16"),
        TensorSpec("text_token_tags", (None,), "int64"),
        TensorSpec("source_frame_indices", (158,), "int64"),
        TensorSpec("camera_c2w", (158, 4, 4), "float32"),
        TensorSpec("camera_K", (158, 3, 3), "float32"),
    )
    if format_version == H3_AV_PREENCODE_VERSION:
        extras["audio_encoding_profile"] = h3_audio_profile()
        if silence_artifact_profile is not None:
            extras["silence_latents_digest"] = _require_digest(silence_latents_digest)
        tensors = (
            *tensors,
            TensorSpec("audio_latents", (2, H3_AUDIO_HIDDEN_DIM, H3_AUDIO_LATENTS), "bfloat16"),
            TensorSpec("audio_present", (), "uint8"),
        )
    return EncoderContract(
        schema="sparkstreamer.encoder.v1",
        family="minimax_h3",
        format_version=format_version,
        pixel_frames=geometry.pixel_frames,
        latent_frames=geometry.encoded_latents,
        height=geometry.height,
        width=geometry.width,
        camera_convention="absolute_c2w+normalized_K",
        tensors=tensors,
        extras=extras,
    )


def _require_digest(value: Any) -> str:
    text = str(value or "")
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise DataContractError("H3 silence latents digest must be 64 lowercase hex characters")
    return text


def h3_silence_digest(latents: Any) -> str:

    import torch

    value = latents.detach().to("cpu").contiguous()
    digest = hashlib.blake2s(
        f"sparkstreamer.minimax-h3-silence-latents.v1|{value.dtype}|{list(value.shape)}|".encode()
    )
    digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def h3_audio_profile() -> dict[str, Any]:

    return {
        "schema": "sparkstreamer.minimax-h3-audio-profile.v1",
        "format": H3_AV_PREENCODE_VERSION,
        "encoder": "official-audiovae",
        "posterior": "mode",
        "normalization": "audio_vae.config.latents_mean_std",
        "precision": "fp32",
        "tf32": "off",
        "audio_sampling_rate": H3_AUDIO_SAMPLING_RATE,
        "audio_hop_length": H3_AUDIO_HOP_LENGTH,
        "waveform": "float32_stereo",
        "channel_encoding": "left_right_as_batch",
        "mono_policy": "duplicate_to_stereo",
        "loudness_normalization": "none",
        "window_encoding": "independent_per_training_window",
        "window_samples": H3_AUDIO_WINDOW_SAMPLES,
        "short_tail_policy": "zero_pad_right",
        "max_right_pad_samples": H3_AUDIO_MAX_RIGHT_PAD,
        "video_fps": 24,
        "audio_rows_source_fps": H3_AUDIO_SOURCE_FPS,
        "audio_rows_source_fps_tolerance": H3_AUDIO_FPS_TOLERANCE,
        "start_frame_multiple": H3_AUDIO_FRAME_STRIDE,
        "sample_offset": (
            f"start_frame/{H3_AUDIO_FRAME_STRIDE}*{H3_AUDIO_SAMPLES_PER_FRAME_STRIDE}"
        ),
        "absent_audio": "shared_encoded_silence",
        "comparison": {
            "real_audio_latents": {"metric": "relative_l2", "tolerance": H3_AUDIO_LATENT_RTOL},
            "silence": "bitwise",
        },
        "mono_detection": "identical_waveform_channels_or_latent_channels_within_tolerance",
        "tensors": {
            "audio_latents": {
                "shape": [2, H3_AUDIO_HIDDEN_DIM, H3_AUDIO_LATENTS],
                "dtype": "bfloat16",
            },
            "audio_present": {"shape": [], "dtype": "uint8", "values": [0, 1]},
        },
    }


def h3_silence_profile(*, pixel_frames: int = 158) -> dict[str, Any]:

    lengths = {153: 255, 158: 263, 170: 283}
    if pixel_frames not in lengths:
        raise DataContractError("unsupported H3 silence duration")
    return {
        "schema": "sparkstreamer.minimax-h3-silence-profile.v1",
        "artifact": "official-audiovae-encoded-stereo-zero-waveform",
        "format": H3_PREENCODE_VERSION,
        "waveform": "real_stereo_zero_waveform",
        "audio_sampling_rate": 32_000,
        "audio_hop_length": 800,
        "normalization": "audio_vae.config.latents_mean_std",
        "posterior": "mode",
        "tensor": {
            "key": f"silence_{pixel_frames}f",
            "shape": [2, 32, lengths[pixel_frames]],
            "dtype": "bfloat16",
        },
    }


def _validate_generation_profile(profile: Mapping[str, Any]) -> None:

    version = profile.get("format_version")
    extras = profile.get("extras", {})
    names = {str(spec.get("name")) for spec in profile.get("tensors", ())}
    if version == H3_PREENCODE_VERSION:
        if names & set(H3_AUDIO_TENSORS) or "audio_encoding_profile" in extras:
            raise DataContractError(
                f"{H3_PREENCODE_VERSION} encoder contract must not declare per-sample audio"
            )
        return
    if version != H3_AV_PREENCODE_VERSION:
        raise DataContractError(f"unsupported H3 preencode format_version {version!r}")
    if extras.get("audio_encoding_profile") != h3_audio_profile():
        raise DataContractError(
            f"{H3_AV_PREENCODE_VERSION} encoder contract audio encoding profile differs"
        )
    if extras.get("silence_artifact_profile") is None:
        raise DataContractError(
            f"{H3_AV_PREENCODE_VERSION} encoder contract must bind its encoded-silence artifact"
        )
    expected = h3_encoder_contract(
        encoder_identity=str(extras.get("encoder_identity", "")),
        silence_artifact_profile=extras["silence_artifact_profile"],
        format_version=H3_AV_PREENCODE_VERSION,
        silence_latents_digest=extras.get("silence_latents_digest"),
    )
    if json.loads(json.dumps(expected.as_dict(), sort_keys=True)) != dict(profile):
        raise DataContractError(
            f"{H3_AV_PREENCODE_VERSION} encoder contract differs from the supported "
            "tensor and encoding profile"
        )


def _encoder_profile(payload: Mapping[str, Any]) -> dict[str, Any]:
    schema = str(payload.get("schema") or "")
    if schema == "sparkstreamer.encoder.v1":
        try:
            contract = EncoderContract(
                schema=schema,
                family=str(payload["family"]),
                format_version=str(payload["format_version"]),
                pixel_frames=int(payload["pixel_frames"]),
                latent_frames=int(payload["latent_frames"]),
                height=int(payload["height"]),
                width=int(payload["width"]),
                camera_convention=str(payload["camera_convention"]),
                tensors=tuple(TensorSpec(**value) for value in payload["tensors"]),
                extras=dict(payload.get("extras", {})),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise DataContractError("invalid H3 encoder contract") from exc
        if contract.family != "minimax_h3":
            raise DataContractError("H3 encoder contract selected a different family")
        profile = json.loads(json.dumps(contract.as_dict(), sort_keys=True))
        _validate_generation_profile(profile)
        return profile
    if schema == "sparkstreamer_minimax_h3_encoder_contract_v1":
        if not isinstance(payload.get("silence"), Mapping):
            raise DataContractError("H3 provider encoder contract lacks its silence receipt")
        return json.loads(
            json.dumps(
                h3_encoder_contract(encoder_identity="official-minimax-h3-codec").as_dict(),
                sort_keys=True,
            )
        )
    raise DataContractError(f"unsupported H3 encoder contract schema {schema!r}")


def read_encoder_contract(path: str | Path) -> tuple[Mapping[str, Any], Mapping[str, Any]]:

    source = Path(path)
    try:
        payload = json.loads(source.read_bytes())
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DataContractError(f"cannot read H3 encoder contract {source}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise DataContractError("H3 encoder contract JSON must contain an object")
    return dict(payload), _encoder_profile(payload)


@dataclass(frozen=True)
class SparkARArtifactBatch:
    sample_id: str
    start_frame: int
    plan_fingerprint: str
    target_latents: Any
    anchor_latents: Any
    prompt_embeds: Any
    text_token_tags: Any
    source_frame_indices: Any
    camera_viewmats: Any
    camera_K: Any
    source_fps: float | None
    validation_slot: int | None = None
    validation_noise_seed: int | None = None
    rollout_camera_viewmats: Any = None
    rollout_camera_K: Any = None
    dataset_source: str = ""
    audio_latents: Any = None
    audio_present: bool | None = None


def _safetensors_format(payload: bytes) -> str | None:

    if len(payload) < 8:
        raise DataContractError("H3 preencoded member is not valid safetensors")
    size = int.from_bytes(payload[:8], "little")
    if size <= 0 or 8 + size > len(payload):
        raise DataContractError("H3 preencoded member is not valid safetensors")
    try:
        header = json.loads(payload[8 : 8 + size])
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise DataContractError("H3 preencoded member has an invalid safetensors header") from exc
    metadata = header.get("__metadata__") if isinstance(header, Mapping) else None
    if not isinstance(metadata, Mapping) or metadata.get("format") is None:
        return None
    return str(metadata["format"])


def _contract_digest(profile: Mapping[str, Any]) -> str:

    return hashlib.blake2s(canonical_json(dict(profile))).hexdigest()


def h3_v1_projection(encoder_profile: Mapping[str, Any]) -> dict[str, Any]:

    values = json.loads(json.dumps(dict(encoder_profile)))
    values["format_version"] = H3_PREENCODE_VERSION
    values["tensors"] = [
        spec
        for spec in values.get("tensors", [])
        if not (isinstance(spec, Mapping) and spec.get("name") in H3_AUDIO_TENSORS)
    ]
    extras = values.get("extras")
    if isinstance(extras, dict):
        extras.pop("audio_encoding_profile", None)
        extras.pop("silence_latents_digest", None)
    return values


def _is_v1_row(row: IndexRow) -> bool:
    metadata = row.values.get("metadata", {})
    declared = metadata.get("format_version") if isinstance(metadata, Mapping) else None
    return declared is None or str(declared) == H3_PREENCODE_VERSION


def validate_generation_rows(
    rows: Sequence[IndexRow], encoder_profile: Mapping[str, Any], *, silent_v1_rows: bool = False
) -> None:

    version = str(encoder_profile.get("format_version") or H3_PREENCODE_VERSION)
    if silent_v1_rows and version != H3_AV_PREENCODE_VERSION:
        raise DataContractError(f"silent v1 rows need an {H3_AV_PREENCODE_VERSION} encoder contract")
    expected_digest = _contract_digest(encoder_profile) if version != H3_PREENCODE_VERSION else ""
    for row in rows:
        metadata = row.values.get("metadata", {})
        declared = metadata.get("format_version") if isinstance(metadata, Mapping) else None
        if silent_v1_rows and _is_v1_row(row):
            continue
        if declared is not None and str(declared) != version:
            raise DataContractError(
                f"H3 sample {row.sample_id!r} is {declared!r} but the encoder contract is "
                f"{version!r}; silence-only and per-sample-audio generations cannot be mixed"
            )
        if version == H3_PREENCODE_VERSION:
            continue
        if declared is None:
            raise DataContractError(
                f"H3 sample {row.sample_id!r} lacks its {version} generation metadata"
            )
        if row.values.get("encoder_contract_digest") != expected_digest:
            raise DataContractError(
                f"H3 sample {row.sample_id!r} was encoded under a different {version} contract"
            )


def read_audio_tensors(
    tensors: Mapping[str, Any],
    *,
    payload: bytes,
    encoder_profile: Mapping[str, Any],
    sample_id: str,
    silence_latents: Any = None,
    silent_v1: bool = False,
) -> tuple[Any, bool | None]:

    import torch

    version = str(encoder_profile.get("format_version") or H3_PREENCODE_VERSION)
    present_names = sorted(set(H3_AUDIO_TENSORS) & set(tensors))
    if silent_v1:
        if version != H3_AV_PREENCODE_VERSION:
            raise DataContractError(f"silent v1 rows need an {H3_AV_PREENCODE_VERSION} encoder contract")
        stored_format = _safetensors_format(payload)
        if present_names or stored_format not in (None, H3_PREENCODE_VERSION):
            raise DataContractError(
                f"H3 sample {sample_id!r} is indexed as {H3_PREENCODE_VERSION} but holds "
                f"{present_names or stored_format!r}"
            )
        expected = {str(spec["name"]) for spec in h3_v1_projection(encoder_profile)["tensors"]}
        if set(tensors) != expected:
            raise DataContractError(
                f"H3 sample {sample_id!r} tensors differ from {H3_PREENCODE_VERSION}: "
                f"got {sorted(tensors)}, expected {sorted(expected)}"
            )
        if silence_latents is None:
            raise DataContractError(
                f"{version} reading requires the run's encoded silence (bind_silence_latents)"
            )
        return silence_latents.clone(), False
    if version == H3_PREENCODE_VERSION:
        if present_names:
            raise DataContractError(
                f"H3 sample {sample_id!r} carries {present_names} but the encoder contract is "
                f"{H3_PREENCODE_VERSION}; silence-only and per-sample-audio generations "
                "cannot be mixed"
            )
        return None, None
    stored_format = _safetensors_format(payload)
    if stored_format != version:
        raise DataContractError(
            f"H3 sample {sample_id!r} tensor format {stored_format!r} differs from {version!r}"
        )
    expected = {str(spec["name"]) for spec in encoder_profile.get("tensors", ())}
    if set(tensors) != expected:
        raise DataContractError(
            f"H3 sample {sample_id!r} tensors differ from {version}: "
            f"got {sorted(tensors)}, expected {sorted(expected)}"
        )
    audio = tensors["audio_latents"]
    present = tensors["audio_present"]
    if tuple(audio.shape) != (2, H3_AUDIO_HIDDEN_DIM, H3_AUDIO_LATENTS):
        raise DataContractError(f"H3 audio_latents must be [2,32,263], got {tuple(audio.shape)}")
    if audio.dtype != torch.bfloat16:
        raise DataContractError("H3 audio_latents must be BF16")
    if not bool(torch.isfinite(audio.float()).all()):
        raise DataContractError("H3 audio_latents contains non-finite values")
    if tuple(present.shape) != () or present.dtype != torch.uint8:
        raise DataContractError("H3 audio_present must be a uint8 scalar")
    flag = int(present.item())
    if flag not in {0, 1}:
        raise DataContractError(f"H3 audio_present must be 0 or 1, got {flag}")
    if silence_latents is None:
        raise DataContractError(
            f"{version} reading requires the run's encoded silence (bind_silence_latents)"
        )
    if not flag and not torch.equal(audio, silence_latents):
        raise DataContractError(
            f"H3 sample {sample_id!r} has audio_present=0 but does not hold the run's "
            "shared encoded silence"
        )
    return audio.contiguous(), bool(flag)


def _reader_rows_digest(rows: Sequence[IndexRow]) -> str:
    digest = hashlib.blake2s()
    for row in rows:
        digest.update(canonical_json_bytes({"ordinal": row.ordinal, "values": dict(row.values)}))
    return digest.hexdigest()


@dataclass
class _SparkARWorkerCursor:
    identity: ReaderIdentity
    epoch: int
    cursor: int
    plans: tuple[SamplePlan, ...]


class SparkARPlanMultiplexer:

    def __init__(
        self,
        rows: Sequence[IndexRow],
        sampling: SamplingConfig,
        topology: Topology,
        *,
        num_workers: int,
        state_schema: str,
        reader_settings: Mapping[str, Any] | None = None,
    ) -> None:
        self.rows = tuple(rows)
        self.sampling = sampling
        self.topology = topology
        self.num_workers = int(num_workers)
        self.state_schema = str(state_schema)
        if self.num_workers < 1:
            raise DataContractError("H3 reader num_workers must be positive")
        self.workers = [
            _SparkARWorkerCursor(
                identity=ReaderIdentity.from_topology(
                    topology, worker_id=worker_id, num_workers=self.num_workers
                ),
                epoch=0,
                cursor=0,
                plans=(),
            )
            for worker_id in range(self.num_workers)
        ]
        self.reader_identity_digest = hashlib.blake2s(
            canonical_json_bytes(
                {
                    "sampling_version": H3_READER_SAMPLING_VERSION,
                    "max_empty_epochs": H3_MAX_EMPTY_EPOCHS,
                    "index_rows_digest": _reader_rows_digest(self.rows),
                    "sampling": asdict(sampling),
                    "workers": [asdict(worker.identity) for worker in self.workers],
                    "reader_settings": dict(reader_settings or {}),
                }
            )
        ).hexdigest()
        for worker in self.workers:
            worker.plans = self._plans_for_epoch(worker.identity, 0)
        self.epoch = 0
        self.next_worker = 0
        self.empty_epochs = 0
        self.epoch_filter_stats = {"accepted": 0, "rejected": 0}

    def _owns_occurrences(self, sampler: CanonicalSampler, epoch: int) -> bool:
        identity = sampler.identity
        if self.sampling.partition_mode == "node_shard":
            groups = sampler.node_shard_groups(epoch)
            rows = (row for _, group in groups for row in group)
            owner, readers = identity.local_reader, identity.local_readers
        else:
            rows = iter(self.rows)
            owner, readers = identity.global_reader, identity.total_readers
        virtual_index = 0
        for row in rows:
            if (owner - virtual_index) % readers < row.epoch_repeats:
                return True
            virtual_index += row.epoch_repeats
        return False

    def _plans_for_epoch(
        self,
        identity: ReaderIdentity,
        epoch: int,
    ) -> tuple[SamplePlan, ...]:
        sampler = CanonicalSampler(self.rows, self.sampling, identity)
        plans: tuple[SamplePlan, ...] = ()
        for current in range(epoch + 1):
            plans = (
                tuple(sampler.iter_epoch(current))
                if self._owns_occurrences(sampler, current)
                else ()
            )
        return plans

    @staticmethod
    def _fingerprint(workers: Sequence[_SparkARWorkerCursor]) -> str:
        if len(workers) == 1:
            return plan_fingerprint(workers[0].plans)
        digest = hashlib.blake2s(b"sparkstreamer.minimax-h3-worker-plan.v1\n")
        for worker in workers:
            digest.update(
                f"{worker.identity.worker_id}\t{plan_fingerprint(worker.plans)}\n".encode()
            )
        return digest.hexdigest()

    @property
    def current_plan_fingerprint(self) -> str:
        return self._fingerprint(self.workers)

    @property
    def epoch_exhausted(self) -> bool:
        return all(worker.cursor == len(worker.plans) for worker in self.workers)

    def record_filter_outcome(self, *, accepted: bool) -> None:
        self.epoch_filter_stats["accepted" if accepted else "rejected"] += 1

    def state_dict(self, *, encoder_profile: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "schema": self.state_schema,
            "sampling_version": H3_READER_SAMPLING_VERSION,
            "reader_identity_digest": self.reader_identity_digest,
            "epoch": self.epoch,
            "empty_epochs": self.empty_epochs,
            "epoch_filter_stats": dict(self.epoch_filter_stats),
            "num_workers": self.num_workers,
            "next_worker": self.next_worker,
            "workers": [
                {
                    "worker_id": worker.identity.worker_id,
                    "epoch": worker.epoch,
                    "cursor": worker.cursor,
                    "plan_fingerprint": plan_fingerprint(worker.plans),
                }
                for worker in self.workers
            ],
            "plan_fingerprint": self.current_plan_fingerprint,
            "encoder_profile": json.loads(json.dumps(dict(encoder_profile), sort_keys=True)),
        }

    @staticmethod
    def _state_int(values: Mapping[str, Any], key: str) -> int:
        value = values.get(key)
        if type(value) is not int or value < 0:
            raise DataContractError(f"H3 reader checkpoint {key} must be a non-negative integer")
        return value

    def _validated_state(
        self,
        values: Mapping[str, Any],
        *,
        encoder_profile: Mapping[str, Any],
    ) -> tuple[list[_SparkARWorkerCursor], int, int, int, dict[str, int]]:
        if not isinstance(values, Mapping) or values.get("schema") != self.state_schema:
            raise DataContractError("unsupported H3 reader checkpoint schema")
        if values.get("sampling_version") != H3_READER_SAMPLING_VERSION:
            raise DataContractError("H3 reader sampling version changed at resume")
        if values.get("reader_identity_digest") != self.reader_identity_digest:
            raise DataContractError("H3 reader index/sampling/topology identity changed at resume")
        expected_encoder = json.loads(json.dumps(dict(encoder_profile), sort_keys=True))
        if values.get("encoder_profile") != expected_encoder:
            raise DataContractError("H3 reader encoder profile changed at resume")
        if self._state_int(values, "num_workers") != self.num_workers:
            raise DataContractError("H3 reader worker count changed at resume")
        epoch = self._state_int(values, "epoch")
        raw_workers = values.get("workers")
        if not isinstance(raw_workers, list) or len(raw_workers) != self.num_workers:
            raise DataContractError("H3 reader checkpoint worker states differ")
        restored: list[_SparkARWorkerCursor] = []
        for expected_id, raw in enumerate(raw_workers):
            if not isinstance(raw, Mapping) or self._state_int(raw, "worker_id") != expected_id:
                raise DataContractError("H3 reader checkpoint worker order differs")
            if self._state_int(raw, "epoch") != epoch:
                raise DataContractError("H3 reader workers must share one resume epoch")
            cursor = self._state_int(raw, "cursor")
            identity = self.workers[expected_id].identity
            plans = self._plans_for_epoch(identity, epoch)
            if raw.get("plan_fingerprint") != plan_fingerprint(plans):
                raise DataContractError("H3 reader worker plan changed at resume")
            if cursor > len(plans):
                raise DataContractError("H3 reader resume cursor is outside its epoch")
            restored.append(_SparkARWorkerCursor(identity, epoch, cursor, plans))
        next_worker = self._state_int(values, "next_worker")
        if next_worker >= self.num_workers:
            raise DataContractError("H3 reader next worker is outside its worker count")
        if values.get("plan_fingerprint") != self._fingerprint(restored):
            raise DataContractError("H3 reader aggregate plan changed at resume")
        empty_epochs = self._state_int(values, "empty_epochs")
        if empty_epochs > min(H3_MAX_EMPTY_EPOCHS, epoch) or (
            empty_epochs and any(worker.plans for worker in restored)
        ):
            raise DataContractError("H3 reader empty epoch count is inconsistent")
        raw_stats = values.get("epoch_filter_stats")
        if not isinstance(raw_stats, Mapping) or set(raw_stats) != {"accepted", "rejected"}:
            raise DataContractError("H3 reader checkpoint epoch filter stats differ")
        stats = {key: self._state_int(raw_stats, key) for key in ("accepted", "rejected")}
        if sum(stats.values()) > sum(worker.cursor for worker in restored):
            raise DataContractError("H3 reader epoch filter stats exceed consumed candidates")
        return restored, next_worker, epoch, empty_epochs, stats

    def validate_state_dict(
        self,
        values: Mapping[str, Any],
        *,
        encoder_profile: Mapping[str, Any],
    ) -> None:

        self._validated_state(values, encoder_profile=encoder_profile)

    def load_state_dict(
        self,
        values: Mapping[str, Any],
        *,
        encoder_profile: Mapping[str, Any],
    ) -> None:
        restored, next_worker, epoch, empty_epochs, stats = self._validated_state(
            values, encoder_profile=encoder_profile
        )
        self.workers = restored
        self.next_worker = next_worker
        self.epoch = epoch
        self.empty_epochs = empty_epochs
        self.epoch_filter_stats = stats

    def next_plan(self) -> SamplePlan:
        while True:
            for offset in range(self.num_workers):
                worker_id = (self.next_worker + offset) % self.num_workers
                worker = self.workers[worker_id]
                if worker.cursor < len(worker.plans):
                    self.empty_epochs = 0
                    plan = worker.plans[worker.cursor]
                    worker.cursor += 1
                    self.next_worker = (worker_id + 1) % self.num_workers
                    return plan
            is_empty = not any(worker.plans for worker in self.workers)
            if is_empty and self.empty_epochs >= H3_MAX_EMPTY_EPOCHS:
                raise DataContractError(
                    f"H3 logical reader rank {self.workers[0].identity.rank} found no "
                    f"occurrences after skipping {H3_MAX_EMPTY_EPOCHS} empty epochs; "
                    "check index epoch_repeats, node-shard assignment and DP/worker topology"
                )
            epoch = self.epoch + 1
            restored = [
                _SparkARWorkerCursor(
                    worker.identity, epoch, 0, self._plans_for_epoch(worker.identity, epoch)
                )
                for worker in self.workers
            ]
            self.workers = restored
            self.epoch = epoch
            self.next_worker = 0
            self.empty_epochs = self.empty_epochs + 1 if is_empty else 0
            if any(worker.plans for worker in restored):
                self.empty_epochs = 0
            self.epoch_filter_stats = {"accepted": 0, "rejected": 0}


def validate_fixed_validation_rows(
    rows: tuple[IndexRow, ...],
    *,
    logical_world_size: int,
    sample_count: int | None = None,
    selection_seed: int = 0,
    noise_seed: int = 0,
    require_preencoded_identity: bool = False,
) -> tuple[IndexRow, ...]:

    logical_world = int(logical_world_size)
    slots = logical_world if sample_count is None else int(sample_count)
    if logical_world <= 0 or slots <= 0 or slots % logical_world:
        raise DataContractError(
            "H3 fixed validation sample count must form complete logical-DP waves: "
            f"sample_count={slots} logical_world_size={logical_world_size}"
        )
    if len(rows) < slots:
        raise DataContractError(
            "recipe test index has fewer rows than validation.sample_count: "
            f"rows={len(rows)} sample_count={slots}"
        )
    selected = select_index_rows(rows, sample_count=len(rows), seed=selection_seed)
    if int(noise_seed) < 0 or int(noise_seed) + slots > 2**63:
        raise DataContractError("H3 validation noise seed is outside [0, 2**63)")
    normalized = []
    for candidate, row in enumerate(selected):
        values = dict(row.values)
        try:
            start = int(values["start_frame"])
            shard_size = int(values["shard_size"])
        except (KeyError, TypeError, ValueError) as exc:
            raise DataContractError(
                f"H3 recipe test row {row.sample_id!r} lacks start/shard identity"
            ) from exc
        if start < 0 or row.epoch_repeats != 1 or shard_size <= 0:
            raise DataContractError(f"H3 recipe test row {row.sample_id!r} is invalid")
        if require_preencoded_identity:
            required = {
                "h3_preencoded_member",
                "h3_provenance_member",
                "manifest_member",
                "shard_generation",
            }
            missing = sorted(name for name in required if values.get(name) in (None, ""))
            if missing:
                raise DataContractError(f"H3 recipe test row {row.sample_id!r} lacks {missing}")
            generation = str(values["shard_generation"]).strip()
            if not generation:
                raise DataContractError(
                    f"H3 recipe test row {row.sample_id!r} lacks provider generation"
                )
        normalized.append(IndexRow.from_mapping(candidate, values))
    return tuple(normalized)


def _member_for(row: Any) -> str:
    values = row.values
    members = values.get("members")
    if isinstance(members, Mapping):
        for suffix in ("tensors.safetensors", "h3.safetensors", "preencoded.safetensors"):
            if suffix in members:
                return str(members[suffix])
        candidates = [
            str(value) for key, value in members.items() if str(key).endswith(".safetensors")
        ]
        if len(candidates) == 1:
            return candidates[0]
    for key in ("h3_preencoded_member", "preencoded_member"):
        if values.get(key):
            return str(values[key])
    raise DataContractError(f"H3 index row {row.sample_id!r} lacks a tensor member")


def align_h3_camera(tensors: Mapping[str, Any], *, audit_latents: int = 47) -> tuple[Any, Any]:
    import torch

    if audit_latents not in {45, 47}:
        raise DataContractError("H3 camera audit must cover 45 Stage1 or 47 physical latents")

    def invert_se3_torch(matrices: Any) -> Any:
        rotation = matrices[..., :3, :3]
        rotation_inverse = rotation.transpose(-1, -2)
        output = torch.zeros_like(matrices)
        output[..., :3, :3] = rotation_inverse
        output[..., :3, 3] = -torch.einsum(
            "...ij,...j->...i",
            rotation_inverse,
            matrices[..., :3, 3],
        )
        output[..., 3, 3] = 1.0
        return output

    if "camera_token_viewmats" in tensors or "camera_token_K" in tensors:
        if "camera_token_viewmats" not in tensors or "camera_token_K" not in tensors:
            raise DataContractError("token camera artifact is incomplete")
        raw_views = tensors["camera_token_viewmats"]
        raw_intrinsics = tensors["camera_token_K"]
        if raw_views.dtype != torch.float32 or raw_intrinsics.dtype != torch.float32:
            raise DataContractError("token camera artifacts must be FP32")
        views = raw_views.contiguous()
        intrinsics = raw_intrinsics.contiguous()
        expected = 47 * 1008
        if tuple(views.shape) != (expected, 4, 4) or tuple(intrinsics.shape) != (
            expected,
            3,
            3,
        ):
            raise DataContractError("token camera artifact has the wrong packed shape")
        if not bool(torch.isfinite(views).all()) or not bool(torch.isfinite(intrinsics).all()):
            raise DataContractError("token camera artifact contains non-finite values")
        validate_normalized_intrinsics(intrinsics.cpu().numpy())
        if float(views[: audit_latents * 1008].abs().max().item()) > 20.0:
            raise SparkARCameraFilterError("token camera artifact exceeds the magnitude guard")
        return views, intrinsics
    if "camera_c2w" not in tensors or "camera_K" not in tensors:
        raise DataContractError("H3 tensors require camera_c2w and camera_K")
    if tensors["camera_c2w"].dtype != torch.float32 or tensors["camera_K"].dtype != torch.float32:
        raise DataContractError("H3 structured camera artifacts must be FP32")
    c2w = tensors["camera_c2w"].detach().cpu()
    K = tensors["camera_K"].detach().cpu()
    indices = torch.from_numpy(latent_aligned_pixel_indices(158)).long()
    if c2w.shape[0] == 158:
        c2w = c2w.index_select(0, indices)
    elif c2w.shape[0] != 47:
        raise DataContractError("camera_c2w must have 158 pixel or 47 latent rows")
    if K.shape == (3, 3):
        K = K.unsqueeze(0).expand(47, -1, -1).clone()
    elif K.shape[0] == 158:
        K = K.index_select(0, indices)
    elif K.shape[0] != 47:
        raise DataContractError("camera_K must have 158 pixel, 47 latent, or one static row")
    validate_absolute_c2w(c2w.numpy())
    validate_normalized_intrinsics(K.numpy())
    first_w2c = invert_se3_torch(c2w[:1])[0]
    relative_c2w = torch.matmul(first_w2c.unsqueeze(0), c2w)
    relative_c2w[0] = torch.eye(4, dtype=relative_c2w.dtype)
    views = invert_se3_torch(relative_c2w).contiguous()
    translation = torch.linalg.vector_norm(views[:audit_latents, :3, 3], dim=-1)
    if float(translation.max()) > 20.0 or float(views[:audit_latents].abs().max()) > 20.0:
        raise SparkARCameraFilterError("H3 camera exceeds the magnitude guards")
    return views, K.contiguous()


class SparkARPreencodedStream:

    def __init__(
        self,
        *,
        root: str,
        index: str,
        topology: Topology,
        seed: int,
        encoder_contract_path: str,
        cache_dir: str | None = None,
        cache_max_gib: float = 256.0,
        gcs_prefetch_shards: int = 0,
        shuffle_buffer: int = 4096,
        num_workers: int = 1,
        fixed_validation: bool = False,
        fixed_validation_sample_count: int | None = None,
        fixed_validation_selection_seed: int = 0,
        fixed_validation_noise_seed: int = 0,
        fixed_validation_sample_ids: Sequence[str] | None = None,
        camera_audit_latents: int = 47,
        silent_v1_rows: bool = False,
    ) -> None:
        self.camera_audit_latents = int(camera_audit_latents)
        self.silent_v1_rows = bool(silent_v1_rows)
        rows = read_index(index)
        index_rows_digest = _reader_rows_digest(rows)
        normalized: list[IndexRow] = []
        for row in rows:
            values = dict(row.values)
            indices = values.get("source_frame_indices")
            if values.get("num_frames") is None and isinstance(indices, (list, tuple)):
                try:
                    values["num_frames"] = max(int(value) for value in indices) + 1
                except (TypeError, ValueError) as exc:
                    raise DataContractError(
                        f"H3 sample {row.sample_id!r} has invalid source_frame_indices"
                    ) from exc
            if values.get("num_frames") is None and values.get("start_frame") is not None:
                try:
                    start_frame = int(values["start_frame"])
                except (TypeError, ValueError) as exc:
                    raise DataContractError(
                        f"H3 sample {row.sample_id!r} has invalid start_frame"
                    ) from exc
                if start_frame < 0:
                    raise DataContractError(f"H3 sample {row.sample_id!r} has negative start_frame")
                values["num_frames"] = start_frame + 158
            metadata = values.get("metadata", {})
            if (
                values.get("fps") is None
                and isinstance(metadata, Mapping)
                and metadata.get("source_fps") is not None
            ):
                values["fps"] = metadata["source_fps"]
            normalized.append(IndexRow.from_mapping(row.ordinal, values))
        self.rows = tuple(normalized)
        self.topology = topology
        self.fixed_validation = bool(fixed_validation)
        self.fixed_validation_sample_count = (
            int(fixed_validation_sample_count) if self.fixed_validation else 0
        )
        self.fixed_validation_noise_seed = int(fixed_validation_noise_seed)
        self.fixed_validation_successes = 0
        if self.fixed_validation and int(num_workers) != 1:
            raise DataContractError("H3 fixed validation requires one deterministic worker")
        if self.fixed_validation:
            frozen_ids = (
                tuple(str(value) for value in fixed_validation_sample_ids)
                if fixed_validation_sample_ids is not None
                else None
            )
            if frozen_ids is None:
                self.rows = validate_fixed_validation_rows(
                    self.rows,
                    logical_world_size=topology.dp_world_size,
                    sample_count=fixed_validation_sample_count,
                    selection_seed=fixed_validation_selection_seed,
                    noise_seed=fixed_validation_noise_seed,
                    require_preencoded_identity=True,
                )
            else:
                expected = int(fixed_validation_sample_count or 0)
                if len(frozen_ids) != expected or expected % int(topology.dp_world_size):
                    raise DataContractError(
                        "H3 frozen validation sample IDs do not form complete waves"
                    )
                by_id = {row.sample_id: row for row in self.rows}
                if len(by_id) != len(self.rows):
                    raise DataContractError("H3 test index contains duplicate sample IDs")
                restored = []
                for slot, sample_id in enumerate(frozen_ids):
                    try:
                        row = by_id[sample_id]
                    except KeyError as exc:
                        raise DataContractError(
                            f"H3 frozen validation sample {sample_id!r} left the test index"
                        ) from exc
                    validated = validate_fixed_validation_rows(
                        (row,),
                        logical_world_size=1,
                        sample_count=1,
                        noise_seed=0,
                        require_preencoded_identity=True,
                    )[0]
                    restored.append(IndexRow.from_mapping(slot, dict(validated.values)))
                self.rows = tuple(restored)
        self.sampling = SamplingConfig(
            seed=int(seed),
            pixel_frames=158,
            random_start=False,
            fixed_start_from_index=True,
            shuffle_buffer=1 if self.fixed_validation else int(shuffle_buffer),
            partition_mode="global_occurrence" if self.fixed_validation else "node_shard",
        )
        self.encoder_contract, self.encoder_profile = read_encoder_contract(encoder_contract_path)
        validate_generation_rows(self.rows, self.encoder_profile, silent_v1_rows=self.silent_v1_rows)
        resolver = resolver_from_config(root, cache_dir=cache_dir, max_gib=cache_max_gib)
        self.shards = TarShardReader(resolver, max_open=4)
        self.plan = SparkARPlanMultiplexer(
            self.rows,
            self.sampling,
            topology,
            num_workers=int(num_workers),
            state_schema="sparkstreamer.minimax-h3-reader.v4",
            reader_settings={
                "index_rows_digest": index_rows_digest,
                "camera_audit_latents": self.camera_audit_latents,
                "silent_v1_rows": self.silent_v1_rows,
                "fixed_validation": self.fixed_validation,
                "fixed_validation_sample_count": self.fixed_validation_sample_count,
                "fixed_validation_selection_seed": int(fixed_validation_selection_seed),
                "fixed_validation_noise_seed": self.fixed_validation_noise_seed,
            },
        )
        self.identity = self.plan.workers[0].identity
        prefetch_data = {
            "transport": {"kind": "gcs" if root.startswith("gs://") else "local"},
            "partition_mode": self.sampling.partition_mode,
            "gcs_prefetch_shards": gcs_prefetch_shards,
        }
        prefetch_sampler = CanonicalSampler(self.rows, self.sampling, self.identity)
        self._shard_prefetcher = build_shard_prefetcher(
            prefetch_data,
            rows=self.rows,
            sampler=prefetch_sampler,
            resolver=resolver,
            node_leader=int(topology.local_rank) == 0,
        )

    @property
    def epoch(self) -> int:
        return self.plan.workers[0].epoch

    @property
    def cursor(self) -> int:
        return self.plan.workers[0].cursor

    @property
    def _plans(self) -> tuple[SamplePlan, ...]:
        return self.plan.workers[0].plans

    @property
    def current_plan_fingerprint(self) -> str:
        return self.plan.current_plan_fingerprint

    def state_dict(self) -> dict[str, Any]:
        values = self.plan.state_dict(encoder_profile=self.encoder_profile)
        values["fixed_validation_successes"] = self.fixed_validation_successes
        return values

    def bind_silence_latents(self, silence_latents: Any) -> None:

        value = silence_latents.detach().to("cpu").contiguous()
        if self.encoder_profile.get("format_version") == H3_AV_PREENCODE_VERSION:
            expected = self.encoder_profile.get("extras", {}).get("silence_latents_digest")
            if h3_silence_digest(value) != expected:
                raise DataContractError(
                    f"{H3_AV_PREENCODE_VERSION} samples were encoded with a different silence; "
                    "use the preencode output's silence/h3-silence-158f.safetensors"
                )
        self.silence_latents = value

    def validate_state_dict(self, values: Mapping[str, Any]) -> None:

        self.plan.validate_state_dict(values, encoder_profile=self.encoder_profile)
        successes = self.plan._state_int(values, "fixed_validation_successes")
        limit = (
            self.fixed_validation_sample_count // int(self.topology.dp_world_size)
            if self.fixed_validation
            else 0
        )
        accepted = self.plan._state_int(values["epoch_filter_stats"], "accepted")
        if successes > limit or (self.fixed_validation and successes < accepted):
            raise DataContractError("H3 reader fixed validation successes are inconsistent")

    def load_state_dict(self, values: Mapping[str, Any]) -> None:
        self.validate_state_dict(values)
        self.plan.load_state_dict(values, encoder_profile=self.encoder_profile)
        self.fixed_validation_successes = values["fixed_validation_successes"]

    def close(self) -> None:
        prefetcher = getattr(self, "_shard_prefetcher", None)
        if prefetcher is not None:
            prefetcher.close()
        self.shards.close()

    def __iter__(self) -> Iterator[SparkARArtifactBatch]:
        while True:
            yield self.next()

    def _check_camera_epoch(self) -> None:
        stats = self.plan.epoch_filter_stats
        if self.plan.epoch_exhausted and stats["rejected"] and not stats["accepted"]:
            context = "recipe test index" if self.fixed_validation else "training reader"
            raise SparkARCameraFilterError(
                f"H3 {context} has no camera-safe candidate in nonempty logical epoch "
                f"{self.plan.epoch} ({stats['rejected']} rejected); check camera artifacts "
                "and the magnitude guard"
            )

    def next(self) -> SparkARArtifactBatch:
        self._check_camera_epoch()
        while True:
            current_worker = self.plan.next_worker
            try:
                batch = self._next_once()
            except SparkARCameraFilterError:
                self.plan.record_filter_outcome(accepted=False)
                self._check_camera_epoch()
                continue
            except Exception:
                self.plan.next_worker = current_worker
                raise
            self.plan.record_filter_outcome(accepted=True)
            if not self.fixed_validation:
                return batch
            slot = self.fixed_validation_successes * int(self.topology.dp_world_size) + int(
                self.topology.dp_rank
            )
            if slot >= self.fixed_validation_sample_count:
                raise DataContractError("H3 fixed validation requested more cases than configured")
            self.fixed_validation_successes += 1
            return replace(
                batch,
                validation_slot=slot,
                validation_noise_seed=self.fixed_validation_noise_seed + slot,
            )

    def _next_once(self) -> SparkARArtifactBatch:
        plan = self.plan.next_plan()
        row = self.rows[plan.row_ordinal]
        prefetcher = getattr(self, "_shard_prefetcher", None)
        if prefetcher is not None:
            prefetcher.prepare(plan)
        return self.read_artifact(row, plan)

    def read_artifact(self, row: IndexRow, plan: SamplePlan) -> SparkARArtifactBatch:

        silent_v1 = getattr(self, "silent_v1_rows", False) and _is_v1_row(row)
        row_profile = row.values.get("encoder_profile")
        expected_profile = h3_v1_projection(self.encoder_profile) if silent_v1 else self.encoder_profile
        if row_profile is not None and row_profile != expected_profile:
            raise DataContractError(f"H3 sample {row.sample_id!r} encoder profile differs")
        payload = self.shards.read(row, _member_for(row))
        try:
            import torch
            from safetensors.torch import load

            tensors = load(payload)
        except (ImportError, ValueError) as exc:
            raise DataContractError("H3 preencoded member is not valid safetensors") from exc
        required = {
            "target_latents",
            "anchor_latents",
            "prompt_embeds",
            "text_token_tags",
            "source_frame_indices",
        }
        if not required <= set(tensors):
            raise DataContractError(f"H3 preencoded member lacks {sorted(required - set(tensors))}")
        target = tensors["target_latents"]
        anchor = tensors["anchor_latents"]
        prompt = tensors["prompt_embeds"]
        tags = tensors["text_token_tags"]
        indices = tensors["source_frame_indices"]
        if tuple(target.shape) != (24, 47, 48, 84) or tuple(anchor.shape) != (
            24,
            1,
            48,
            84,
        ):
            raise DataContractError("H3 VisualVAE tensor geometry differs")
        target_dtype = str(target.dtype).removeprefix("torch.")
        anchor_dtype = str(anchor.dtype).removeprefix("torch.")
        if target_dtype != "bfloat16" or anchor_dtype != "bfloat16":
            raise DataContractError("H3 VisualVAE artifacts must be BF16")
        if prompt.dtype != torch.bfloat16:
            raise DataContractError("H3 Qwen prompt artifacts must be BF16")
        if tags.dtype != torch.int64:
            raise DataContractError("H3 text token tags must be INT64")
        if indices.dtype != torch.int64:
            raise DataContractError("H3 source-frame indices must be INT64")
        if prompt.ndim != 2 or prompt.shape[-1] != 5120 or tags.shape != prompt.shape[:1]:
            raise DataContractError("H3 Qwen prompt artifacts differ")
        for name, tensor in (
            ("target_latents", target),
            ("anchor_latents", anchor),
            ("prompt_embeds", prompt),
        ):
            if not bool(torch.isfinite(tensor.float()).all()):
                raise DataContractError(f"H3 {name} contains non-finite values")
        if tuple(indices.shape) != (158,) or not np.all(np.diff(indices.numpy()) == 1):
            raise DataContractError("H3 source indices must be 158 exact contiguous frames")
        if tuple(int(value) for value in indices.tolist()) != tuple(plan.source_frame_indices):
            raise DataContractError("H3 tensor source indices differ from the sample plan")
        audio_latents, audio_present = read_audio_tensors(
            tensors,
            payload=payload,
            encoder_profile=self.encoder_profile,
            sample_id=row.sample_id,
            silence_latents=getattr(self, "silence_latents", None),
            silent_v1=silent_v1,
        )
        views, K = align_h3_camera(tensors, audit_latents=self.camera_audit_latents)
        metadata = row.values.get("metadata", {})
        declared_audio = metadata.get("audio_present") if isinstance(metadata, Mapping) else None
        if (
            audio_present is not None
            and declared_audio is not None
            and (declared_audio not in (0, 1) or bool(declared_audio) != audio_present)
        ):
            raise DataContractError(
                f"H3 sample {row.sample_id!r} index audio_present={declared_audio!r} "
                "differs from its tensor"
            )
        source_fps = row.values.get("fps")
        if source_fps is None and isinstance(metadata, Mapping):
            source_fps = metadata.get("source_fps")
        if source_fps is not None:
            source_fps = float(source_fps)
            if not np.isfinite(source_fps) or source_fps <= 0:
                raise DataContractError("H3 source FPS must be positive when present")
        return SparkARArtifactBatch(
            sample_id=row.sample_id,
            start_frame=plan.start_frame,
            plan_fingerprint=self.current_plan_fingerprint,
            target_latents=target.contiguous(),
            anchor_latents=anchor.contiguous(),
            prompt_embeds=prompt.contiguous(),
            text_token_tags=tags.contiguous(),
            source_frame_indices=indices.contiguous(),
            camera_viewmats=views,
            camera_K=K,
            source_fps=source_fps,
            validation_slot=None,
            validation_noise_seed=None,
            dataset_source=row.sample_id.split("/")[0],
            audio_latents=audio_latents,
            audio_present=audio_present,
        )


def load_silence_latents(
    path: str | Path, *, pixel_frames: int = 158
) -> tuple[Any, Mapping[str, Any]]:

    source = Path(path)
    if not source.is_file():
        raise DataContractError(f"H3 silence artifact is missing: {source}")
    try:
        from safetensors.torch import load_file

        tensors = load_file(str(source), device="cpu")
    except (ImportError, ValueError) as exc:
        raise DataContractError("H3 silence artifact is not valid safetensors") from exc
    lengths = {153: 255, 158: 263, 170: 283}
    if pixel_frames not in lengths:
        raise DataContractError("H3 silence supports the encoded 153/158/170-frame profiles")
    key = f"silence_{pixel_frames}f"
    if key not in tensors:
        raise DataContractError(f"H3 silence artifact lacks the required {key!r} tensor")
    value = tensors[key].contiguous()
    if (
        tuple(value.shape) != (2, 32, lengths[pixel_frames])
        or str(value.dtype).removeprefix("torch.") != "bfloat16"
    ):
        raise DataContractError(f"H3 silence must be BF16 [2,32,{lengths[pixel_frames]}]")
    if not bool(value.isfinite().all()):
        raise DataContractError("H3 silence contains non-finite values")
    return value, h3_silence_profile(pixel_frames=pixel_frames)


__all__ = [
    "H3_AUDIO_TENSORS",
    "H3_MAX_EMPTY_EPOCHS",
    "H3_READER_SAMPLING_VERSION",
    "SparkARArtifactBatch",
    "SparkARPlanMultiplexer",
    "SparkARPreencodedStream",
    "align_h3_camera",
    "h3_audio_profile",
    "h3_encoder_contract",
    "h3_silence_digest",
    "h3_silence_profile",
    "load_silence_latents",
    "read_audio_tensors",
    "read_encoder_contract",
    "validate_fixed_validation_rows",
    "validate_generation_rows",
]
