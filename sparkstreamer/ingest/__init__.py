# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from sparkstreamer.backends.minimax_h3.raw_data import (
    decode_camera,
    decode_resize_video,
    decode_wav_audio,
    h3_audio_window_plan,
    parse_wav_header,
    require_audio_source_fps,
)
from sparkstreamer.config.loader import canonical_json
from sparkstreamer.data.archive import TarShardReader
from sparkstreamer.data.index import (
    read_index,
    validate_relative_key,
    write_index_jsonl_gz,
)
from sparkstreamer.data.transport import LocalResolver
from sparkstreamer.errors import DataContractError
from sparkstreamer.runtime.create_only import publish_directory_no_replace
from sparkstreamer.runtime.media import resolve_ffmpeg_executable

from .camera import (
    canonical_intrinsics,
    default_static_c2w,
    load_camera_track,
    read_intrinsics_candidate,
    write_deterministic_npz,
    write_deterministic_npy,
)
from .media import prepare_audio_member, probe_video
from .raw_wds import write_raw_shard

SOURCE_FRAMES = 158
TEST_FRAMES = 170
LOCAL_GENERATION_PREFIX = "local-digest:"
MANIFEST_SCHEMA = "sparkstreamer.raw-sample.v1"
REPORT_SCHEMA = "sparkstreamer.ingest-report.v1"


@dataclass(frozen=True)
class ManifestEntry:
    ordinal: int
    key: str
    video: str
    caption: str
    camera: str | None
    intrinsics: str | None
    audio: str | None
    scene: str
    split: str | None


@dataclass(frozen=True)
class PreparedRawSample:
    ordinal: int
    values: dict[str, Any]
    members: dict[str, Path]


def _load_manifest(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise DataContractError(f"cannot read ingest manifest {source}: {exc}") from exc
    try:
        document = json.loads(text)
    except json.JSONDecodeError:
        document = None
    if isinstance(document, list):
        if not document:
            raise DataContractError("ingest manifest is an empty list")
        return [dict(entry) for entry in document]
    if isinstance(document, dict):
        return [document]  # a JSONL manifest with one entry parses as a single object
    if document is not None:
        raise DataContractError("ingest manifest must be a JSON array or JSONL objects")
    entries = []
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise DataContractError(f"invalid JSON at {source}:{line_number}: {exc}") from exc
    if not entries:
        raise DataContractError("ingest manifest contains no entries")
    return entries


def _entry_caption(entry: Mapping[str, Any]) -> str:
    caption = entry.get("caption")
    if isinstance(caption, str):
        return caption
    prompt = entry.get("prompt")
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, Mapping):
        text = prompt.get("text")
        if isinstance(text, str):
            return text
    return ""


def _parse_manifest(rows: list[dict[str, Any]]) -> tuple[ManifestEntry, ...]:
    entries = []
    for ordinal, entry in enumerate(rows):
        if not isinstance(entry, Mapping):
            raise DataContractError(f"ingest manifest row {ordinal} is not an object")
        key = entry.get("key")
        if not isinstance(key, str) or not key:
            raise DataContractError(f"ingest manifest row {ordinal} key must be a non-empty string")
        key = validate_relative_key(key, field="manifest key")
        if "/" in key:
            raise DataContractError(f"ingest manifest key must be a single path component: {key!r}")
        video = entry.get("video")
        if not isinstance(video, str) or not video:
            raise DataContractError(f"ingest manifest row {ordinal} video must be a path string")
        optional: dict[str, str | None] = {}
        for field in ("camera", "intrinsics", "audio"):
            value = entry.get(field)
            if value is not None and not isinstance(value, str):
                raise DataContractError(
                    f"ingest manifest row {ordinal} {field} must be a path string"
                )
            optional[field] = value
        scene = entry.get("scene")
        if scene is not None and not isinstance(scene, str):
            raise DataContractError(f"ingest manifest row {ordinal} scene must be a string")
        split = entry.get("split")
        if split is not None and split not in ("train", "test"):
            raise DataContractError(f"ingest manifest row {ordinal} split must be train or test")
        entries.append(
            ManifestEntry(
                ordinal=ordinal,
                key=key,
                video=video,
                caption=_entry_caption(entry),
                camera=optional["camera"],
                intrinsics=optional["intrinsics"],
                audio=optional["audio"],
                scene=str(scene) if scene else "",
                split=split,
            )
        )
    keys = [entry.key for entry in entries]
    if len(keys) != len(set(keys)):
        raise DataContractError("ingest manifest contains duplicate keys")
    return tuple(entries)


def _resolve_split(
    entry: ManifestEntry, *, num_frames: int, test_percent: float, split_seed: int
) -> str:
    if entry.split is not None:
        if entry.split == "test" and num_frames < TEST_FRAMES:
            raise DataContractError(
                f"manifest key {entry.key!r} is split=test but has {num_frames} frames; test clips need "
                f"at least {TEST_FRAMES} (stage-1 validation reads a {TEST_FRAMES}-frame camera trajectory)"
            )
        return entry.split
    if num_frames < TEST_FRAMES:
        return "train"
    bucket = int(hashlib.sha256(f"{split_seed}:{entry.key}".encode()).hexdigest()[:16], 16)
    return "test" if bucket % 10000 < round(test_percent * 100) else "train"


def _prepare_one(
    ordinal: int,
    entry: ManifestEntry,
    work_dir: Path,
    dataset: str,
) -> PreparedRawSample:
    sample_id = f"{dataset}/{entry.key}/s0000"
    video_path = Path(entry.video)
    if not video_path.is_file():
        raise DataContractError(f"sample {sample_id!r} video is missing: {video_path}")
    probe = probe_video(video_path)
    if probe.num_frames < SOURCE_FRAMES:
        raise DataContractError(
            f"sample {sample_id!r} has {probe.num_frames} frames; at least "
            f"{SOURCE_FRAMES} are required for the H3 source window"
        )

    values: dict[str, Any] = {
        "sample_id": sample_id,
        "key": entry.key,
        "dataset": dataset,
        "caption": entry.caption,
        "fps": probe.fps,
        "height": probe.height,
        "width": probe.width,
        "num_frames": probe.num_frames,
        "epoch_repeats": 1,
        "start_frame": 0,
        "source_frame_indices": list(range(SOURCE_FRAMES)),
        "video_member": f"{entry.key}.video{probe.container}",
        "camera_member": f"{entry.key}.camera.npz",
        "manifest_member": f"{entry.key}.manifest.json",
    }
    members: dict[str, Path] = {values["video_member"]: video_path}

    audio_path = Path(entry.audio) if entry.audio is not None else None
    if audio_path is not None and not audio_path.is_file():
        raise DataContractError(f"sample {sample_id!r} audio is missing: {audio_path}")
    audio_record = prepare_audio_member(
        video_path=video_path,
        requested_audio=audio_path,
        target=work_dir / f"{entry.key}.audio.wav",
    )
    manifest_audio: dict[str, Any] | None = None
    if audio_record is not None:
        require_audio_source_fps(probe.fps, sample_id=sample_id)
        values["audio_member"] = f"{entry.key}.audio.wav"
        values["audio_sample_offset"] = 0
        values["audio_latents"] = 263
        members[values["audio_member"]] = work_dir / f"{entry.key}.audio.wav"
        manifest_audio = {
            "source": audio_record["source"],
            "sample_rate": audio_record["sample_rate"],
            "channels": audio_record["channels"],
            "offset_samples": 0,
        }

    camera_path = Path(entry.camera) if entry.camera is not None else None
    camera_source = "default_static"
    if camera_path is not None:
        if not camera_path.is_file():
            raise DataContractError(f"sample {sample_id!r} camera is missing: {camera_path}")
        c2w = load_camera_track(camera_path, num_frames=probe.num_frames, sample_id=sample_id)
        camera_source = "user_provided"
    else:
        c2w = default_static_c2w(probe.num_frames)
    write_deterministic_npz(work_dir / f"{entry.key}.camera.npz", {"c2w": c2w})
    members[values["camera_member"]] = work_dir / f"{entry.key}.camera.npz"

    manifest_intrinsics: dict[str, Any] | None = None
    if entry.intrinsics is not None:
        intrinsics_path = Path(entry.intrinsics)
        if not intrinsics_path.is_file():
            raise DataContractError(
                f"sample {sample_id!r} intrinsics is missing: {intrinsics_path}"
            )
        candidate, provenance = read_intrinsics_candidate(intrinsics_path)
        if candidate is None or provenance is None:
            raise DataContractError(f"sample {sample_id!r} intrinsics file declares no K arrays")
        matrices = canonical_intrinsics(candidate, num_frames=probe.num_frames, sample_id=sample_id)
        target = work_dir / f"{entry.key}.intrinsics.npy"
        write_deterministic_npy(target, matrices)
        values["intrinsics_member"] = f"{entry.key}.intrinsics.npy"
        members[values["intrinsics_member"]] = target
        manifest_intrinsics = {"source": provenance}

    manifest: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "sample_id": sample_id,
        "key": entry.key,
        "prompt": {"text": entry.caption},
        "video": {
            "fps": probe.fps,
            "width": probe.width,
            "height": probe.height,
            "num_frames": probe.num_frames,
        },
        "camera": {"convention": "absolute_c2w", "source": camera_source},
        "metadata": {"scene": entry.scene or dataset},
    }
    if manifest_audio is not None:
        manifest["audio"] = manifest_audio
    if manifest_intrinsics is not None:
        manifest["intrinsics"] = manifest_intrinsics
    manifest_path = work_dir / f"{entry.key}.manifest.json"
    manifest_path.write_bytes(canonical_json(manifest))
    members[values["manifest_member"]] = manifest_path

    return PreparedRawSample(ordinal=ordinal, values=values, members=members)


def _replay_check(staging: Path, rows: list[dict[str, Any]]) -> None:

    resolver = LocalResolver(staging)
    index_rows = read_index(staging / "raw-wds" / str(rows[0]["dataset"]) / "meta.jsonl.gz")
    with TarShardReader(resolver, max_open=4) as shards:
        for row in index_rows:
            video_bytes = shards.read(row, row.values["video_member"])
            source_indices = tuple(int(value) for value in row.values["source_frame_indices"])
            _frames, transform = decode_resize_video(video_bytes, source_indices)
            camera_bytes = shards.read(row, row.values["camera_member"])
            intrinsics_name = row.values.get("intrinsics_member")
            intrinsics_bytes = (
                shards.read(row, intrinsics_name) if intrinsics_name else None
            )
            decode_camera(
                camera_bytes, source_indices, transform, intrinsics_bytes=intrinsics_bytes
            )
            audio_name = row.values.get("audio_member")
            if audio_name:
                audio_bytes = shards.read(row, audio_name)
                header = parse_wav_header(audio_bytes)
                h3_audio_window_plan(
                    sample_rate=header.sample_rate,
                    channels=header.channels,
                    num_samples=header.num_samples,
                    start_frame=0,
                    sample_offset=row.values["audio_sample_offset"],
                    audio_latents=row.values["audio_latents"],
                )
                decode_wav_audio(audio_bytes)


def run_ingest(
    *,
    manifest: str | Path,
    output: str | Path,
    dataset: str = "custom",
    samples_per_shard: int = 8,
    test_percent: float = 5.0,
    split_seed: int = 42,
    workers: int = 1,
    check: bool = False,
) -> int:

    if isinstance(samples_per_shard, bool) or not isinstance(samples_per_shard, int) or samples_per_shard < 1:
        raise DataContractError("samples_per_shard must be a positive integer")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise DataContractError("workers must be a positive integer")
    if isinstance(test_percent, bool) or not isinstance(test_percent, (int, float)) or not (
        0 <= test_percent <= 100
    ):
        raise DataContractError("test_percent must be a number in [0, 100]")
    if isinstance(split_seed, bool) or not isinstance(split_seed, int) or split_seed < 0:
        raise DataContractError("split_seed must be a non-negative integer")
    dataset = validate_relative_key(dataset, field="dataset")
    if "/" in dataset:
        raise DataContractError("dataset must be a single path component")

    resolve_ffmpeg_executable()
    entries = _parse_manifest(_load_manifest(manifest))
    manifest_path = Path(manifest)
    manifest_digest = hashlib.blake2s(manifest_path.read_bytes()).hexdigest()
    output_root = Path(output).expanduser()
    if output_root.exists():
        raise DataContractError(f"ingest output already exists: {output_root}")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    output_root = output_root.resolve().parent / output_root.name
    staging = output_root.parent / f".{output_root.name}.{uuid.uuid4().hex}.partial"
    work = output_root.parent / f".{output_root.name}.{uuid.uuid4().hex}.work"
    staging.mkdir(mode=0o755, parents=False)
    work.mkdir(mode=0o755, parents=False)
    try:
        prepared: list[PreparedRawSample] = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_prepare_one, entry.ordinal, entry, work, dataset)
                for entry in entries
            ]
            for future in futures:
                prepared.append(future.result())
        prepared.sort(key=lambda item: item.ordinal)

        entry_by_ordinal = {entry.ordinal: entry for entry in entries}
        shard_count = (len(prepared) + samples_per_shard - 1) // samples_per_shard
        rows: list[dict[str, Any]] = []
        for shard_index in range(shard_count):
            group = prepared[
                shard_index * samples_per_shard : (shard_index + 1) * samples_per_shard
            ]
            relative = (
                f"raw-wds/{dataset}/{dataset}-raw-{shard_index:05d}-of-{shard_count:05d}.tar"
            )
            receipt, member_digests = write_raw_shard(
                staging,
                relative,
                [(item.values["key"], item.members) for item in group],
            )
            for item, digests in zip(group, member_digests):
                values = dict(item.values)
                values["shard"] = relative
                values["split"] = _resolve_split(
                    entry_by_ordinal[item.ordinal],
                    num_frames=int(item.values["num_frames"]),
                    test_percent=test_percent,
                    split_seed=split_seed,
                )
                values.update(
                    {
                        "shard_size": receipt.size,
                        "shard_digest": receipt.digest,
                        "shard_md5_b64": receipt.md5_b64,
                        "shard_generation": f"{LOCAL_GENERATION_PREFIX}{receipt.digest}",
                        "member_digest": digests,
                    }
                )
                rows.append(values)

        meta_path = staging / "raw-wds" / dataset / "meta.jsonl.gz"
        index_digest = write_index_jsonl_gz(meta_path, rows)
        read_index(meta_path)

        if check:
            _replay_check(staging, rows)

        train_count = sum(1 for row in rows if row["split"] == "train")
        report = {
            "schema": REPORT_SCHEMA,
            "dataset": dataset,
            "samples": len(rows),
            "shards": shard_count,
            "train": train_count,
            "test": len(rows) - train_count,
            "samples_per_shard": samples_per_shard,
            "test_percent": test_percent,
            "split_seed": split_seed,
            "source_frames": SOURCE_FRAMES,
            "index": f"raw-wds/{dataset}/meta.jsonl.gz",
            "index_digest": index_digest,
            "manifest_digest": manifest_digest,
            "check": bool(check),
        }
        (staging / "raw-wds" / dataset / "ingest-report.json").write_bytes(
            canonical_json(report)
        )
        shutil.rmtree(work, ignore_errors=True)
        publish_directory_no_replace(
            staging,
            output_root,
            error_type=DataContractError,
            label="ingest output",
        )
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        shutil.rmtree(work, ignore_errors=True)
        raise
    return len(rows)


__all__ = ["run_ingest"]