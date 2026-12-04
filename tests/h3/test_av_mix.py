# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import pytest

from sparkstreamer.backends.minimax_h3.artifacts import (
    SparkARPreencodedStream,
    h3_encoder_contract,
    h3_silence_digest,
    h3_silence_profile,
)
from sparkstreamer.backends.minimax_h3.av_mix import _epoch_profile, _shard_runs, mix_h3_av
from sparkstreamer.backends.minimax_h3.codec import H3_AV_PREENCODE_VERSION
from sparkstreamer.data.index import IndexRow, read_index
from sparkstreamer.errors import DataContractError
from sparkstreamer.runtime import Topology

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

SILENCE = torch.randn((2, 32, 263), generator=torch.Generator().manual_seed(2)).to(torch.bfloat16)
VIDEO_SETS = ("dsa", "dsb", "dsc")


def _contract(identity: str = "unit-test") -> Any:
    return h3_encoder_contract(
        encoder_identity=identity,
        silence_artifact_profile=h3_silence_profile(),
        format_version=H3_AV_PREENCODE_VERSION,
        silence_latents_digest=h3_silence_digest(SILENCE),
    )


def _write(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    return path


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")


def _video_release(root: Path, *, runs: int, rows_per_run: int) -> tuple[Path, Path, Path]:

    train, test, raw = [], [], []
    for index in range(runs):
        dataset = VIDEO_SETS[index % len(VIDEO_SETS)]
        shard = f"latent/{dataset}/shards/{index:05d}.tar"
        _touch(root / shard)
        for offset in range(rows_per_run):
            sample = f"{dataset}/v{index:05d}-{offset}"
            train.append(
                {
                    "sample_id": f"{sample}/h3-158f-occ-0",
                    "key": sample,
                    "shard": shard,
                    "start_frame": 0,
                    "metadata": {"source_fps": 24.0},
                }
            )
    for dataset in VIDEO_SETS:
        shard = f"latent/{dataset}/shards/test.tar"
        _touch(root / shard)
        _touch(root / f"raw/{dataset}/test.tar")
        for offset in range(3):
            sample = f"{dataset}/test{offset}"
            test.append(
                {
                    "sample_id": f"{sample}/h3-158f-occ-0",
                    "key": sample,
                    "shard": shard,
                    "start_frame": 0,
                    "metadata": {"source_fps": 24.0},
                }
            )
            raw.append(
                {
                    "sample_id": sample,
                    "key": sample,
                    "shard": f"raw/{dataset}/test.tar",
                    "num_frames": 200,
                }
            )
    return (
        _write(root / "recipe/train.jsonl.gz", train),
        _write(root / "recipe/test.jsonl.gz", test),
        _write(root / "recipe/raw-test.jsonl.gz", raw),
    )


def _av_part(
    path: Path, *, shards: int, rows_per_shard: int, contract: Any, prefix: str = "liu"
) -> Path:
    rows, raw = [], []
    for shard_index in range(shards):
        shard = f"shards/rank-{shard_index:05d}-part-000000.tar"
        _touch(path / shard)
        for offset in range(rows_per_shard):
            sample = f"{prefix}-av/s{shard_index:03d}{offset}/s0000"
            rows.append(
                {
                    "sample_id": sample,
                    "key": sample,
                    "shard": shard,
                    "start_frame": 0,
                    "encoder_contract_digest": contract.digest,
                    "epoch_repeats": 1,
                    "metadata": {"format_version": H3_AV_PREENCODE_VERSION, "audio_present": 1},
                }
            )
            raw.append(
                {
                    "sample_id": sample,
                    "key": sample,
                    "shard": "shards/raw-train-000000.tar",
                    "num_frames": 175,
                }
            )
    _touch(path / "shards/raw-train-000000.tar")
    (path / "index.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    _write(path / "raw-index.jsonl.gz", raw)
    (path / "encoder-contract.json").write_text(json.dumps(contract.as_dict()))
    _touch(path / "silence/h3-silence-158f.safetensors")
    (path / "COMPLETE.json").write_text(
        json.dumps(
            {
                "schema": "sparkstreamer.minimax-h3-preencode-complete.v1",
                "format_version": H3_AV_PREENCODE_VERSION,
                "samples": len(rows),
                "encoder_contract_digest": contract.digest,
                "silence_digest": "s",
            }
        )
    )
    return path


def _mix(
    tmp_path: Path, root: Path, video: tuple[Path, Path, Path], parts: list[Path], **kw: Any
) -> Any:
    options = {"av_fraction": 0.3, "av_test_samples": 4, "place": "copy", "dp_world_size": 4}
    options.update(kw)
    return mix_h3_av(
        root=root,
        video_train_index=video[0],
        video_test_index=video[1],
        video_raw_test_index=video[2],
        av_parts=parts,
        output=tmp_path / "mix",
        **options,
    )


def test_av_rows_are_spread_through_the_epoch_at_the_requested_share(tmp_path: Path) -> None:
    root = tmp_path / "release"
    video = _video_release(root, runs=300, rows_per_run=4)
    part = _av_part(tmp_path / "pre-av1", shards=12, rows_per_shard=3, contract=_contract())
    report = _mix(tmp_path, root, video, [part], shuffle_buffer=16)

    train = read_index(tmp_path / "mix/train-index.jsonl.gz")
    av = [row for row in train if row.values.get("metadata", {}).get("format_version")]
    assert report["train"]["av_samples"] == 32
    assert abs(report["train"]["av_fraction"] - 0.3) < 0.03
    assert len(train) - len(av) == 1200
    runs = _shard_runs(train)
    assert sum(1 for shard, _ in runs if not shard.startswith("av1/")) == 300
    assert all(len(rows) <= 3 for shard, rows in runs if shard.startswith("av1/"))
    assert report["train"]["merged_adjacent_av_runs"] == 0
    originals = {row.sample_id: row for row in av if "mix_copy_of" not in row.values}
    for row in av:
        source = originals[row.values.get("mix_copy_of", row.sample_id)]
        assert row.shard == source.shard and row.values["key"] == source.values["key"]
        assert row.shard.startswith("av1/part00/shards/")
    assert all(0.15 <= share <= 0.45 for share in report["train"]["av_share_by_epoch_tenth"])
    appended = [row for row in train if row not in av] + av
    appended = [IndexRow.from_mapping(i, row.values) for i, row in enumerate(appended)]
    assert _epoch_profile(appended, seed=42, shuffle_buffer=16)[:5] == [0.0] * 5


def test_copies_of_one_shard_never_sit_next_to_each_other(tmp_path: Path) -> None:
    root = tmp_path / "release"
    video = _video_release(root, runs=4, rows_per_run=4)
    part = _av_part(tmp_path / "pre-av1", shards=2, rows_per_shard=2, contract=_contract())
    report = _mix(
        tmp_path,
        root,
        video,
        [part],
        av_fraction=0.8,
        av_test_samples=1,
        validation_slots_per_dataset=1,
    )
    runs = _shard_runs(read_index(tmp_path / "mix/train-index.jsonl.gz"))
    av_runs = [rows for shard, rows in runs if shard.startswith("av1/")]
    assert report["train"]["av_copies_min"] >= 20
    merged = sum(len(rows) // 2 - 1 for rows in av_runs if len(rows) > 2)
    assert merged == report["train"]["merged_adjacent_av_runs"] <= 2
    assert report["warnings"] == (
        [f"{merged} AV copies sit next to a copy of the same shard"] if merged else []
    )


def test_validation_gets_every_dataset_and_the_held_out_av_samples(tmp_path: Path) -> None:
    root = tmp_path / "release"
    video = _video_release(root, runs=30, rows_per_run=2)
    part = _av_part(tmp_path / "pre-av1", shards=4, rows_per_shard=3, contract=_contract())
    report = _mix(tmp_path, root, video, [part])

    test = read_index(tmp_path / "mix/test-index.jsonl.gz")
    held = {row.sample_id for row in test if row.sample_id.startswith("liu-av/")}
    train_ids = {
        row.values.get("mix_copy_of", row.sample_id)
        for row in read_index(tmp_path / "mix/train-index.jsonl.gz")
    }
    assert len(held) == 4 and not held & train_ids
    raw = {row.sample_id: row for row in read_index(tmp_path / "mix/raw-test-index.jsonl.gz")}
    assert all(raw[sample].shard == "av1/part00/shards/raw-train-000000.tar" for sample in held)
    assert report["test"]["validation_sample_count"] == 8
    assert report["test"]["av_validation_slots"] == 2
    overrides = report["config_overrides"]["data"]
    assert overrides["index_root"] == str(tmp_path / "mix") and overrides["silent_v1_rows"] is True
    assert (tmp_path / "mix/set-overrides.txt").read_text().count("--set ") == 12
    assert (root / "av1/part00/shards/raw-train-000000.tar").is_file()


def test_placement_modes_and_rejections(tmp_path: Path) -> None:
    root = tmp_path / "release"
    video = _video_release(root, runs=6, rows_per_run=2)
    part = _av_part(tmp_path / "pre-av1", shards=2, rows_per_shard=2, contract=_contract())
    with pytest.raises(DataContractError, match="not placed beneath the root"):
        _mix(tmp_path, root, video, [part], place="none", av_test_samples=1)
    assert not (tmp_path / "mix").exists()
    report = _mix(
        tmp_path,
        root,
        video,
        [part],
        place="hardlink",
        av_test_samples=1,
        validation_slots_per_dataset=1,
    )
    assert report["placement"] == {"linked": 3}
    assert (root / "av1/part00/shards/rank-00000-part-000000.tar").stat().st_ino == (
        part / "shards/rank-00000-part-000000.tar"
    ).stat().st_ino
    with pytest.raises(DataContractError, match="output already exists"):
        _mix(tmp_path, root, video, [part], place="none", av_test_samples=1)

    other = _av_part(
        tmp_path / "other", shards=1, rows_per_shard=2, contract=_contract("codec-b"), prefix="zhou"
    )
    with pytest.raises(DataContractError, match="different encoder contracts"):
        mix_h3_av(
            root=root,
            video_train_index=video[0],
            video_test_index=video[1],
            video_raw_test_index=video[2],
            av_parts=[part, other],
            output=tmp_path / "m2",
            av_fraction=0.3,
        )
    twin = _av_part(tmp_path / "twin", shards=1, rows_per_shard=2, contract=_contract())
    with pytest.raises(DataContractError, match="collides"):
        mix_h3_av(
            root=root,
            video_train_index=video[0],
            video_test_index=video[1],
            video_raw_test_index=video[2],
            av_parts=[part, twin],
            output=tmp_path / "m3",
            av_fraction=0.3,
        )
    with pytest.raises(DataContractError, match="strictly between"):
        mix_h3_av(
            root=root,
            video_train_index=video[0],
            video_test_index=video[1],
            video_raw_test_index=video[2],
            av_parts=[part],
            output=tmp_path / "m4",
            av_fraction=1.0,
        )


def _payload(sample_id: str, *, av: bool, contract: Any, seed: int) -> Any:
    from sparkstreamer.preencode import EncodedPayload

    values = {
        "target_latents": torch.zeros((24, 47, 48, 84), dtype=torch.bfloat16),
        "anchor_latents": torch.zeros((24, 1, 48, 84), dtype=torch.bfloat16),
        "prompt_embeds": torch.zeros((3, 5120), dtype=torch.bfloat16),
        "text_token_tags": torch.tensor([1, 0, 1], dtype=torch.int64),
        "source_frame_indices": torch.arange(0, 158, dtype=torch.int64),
        "camera_c2w": torch.eye(4, dtype=torch.float32).repeat(158, 1, 1),
        "camera_K": torch.eye(3, dtype=torch.float32).repeat(158, 1, 1),
    }
    metadata: dict[str, Any] = {"source_fps": 24.0}
    stored = "h3.158f.v1"
    if av:
        values["audio_latents"] = torch.randn(
            (2, 32, 263), generator=torch.Generator().manual_seed(seed)
        ).to(torch.bfloat16)
        values["audio_present"] = torch.tensor(1, dtype=torch.uint8)
        metadata.update(format_version=H3_AV_PREENCODE_VERSION, audio_present=1)
        stored = H3_AV_PREENCODE_VERSION
    return EncodedPayload(
        sample_id=sample_id,
        key=sample_id,
        source_sample_id=sample_id,
        start_frame=0,
        source_frame_indices=tuple(range(158)),
        encoder_contract_digest=contract.digest,
        members={
            "tensors.safetensors": safetensors_torch.save(values, metadata={"format": stored})
        },
        metadata=metadata,
    )


def test_mixed_index_reads_back_through_the_av1_reader(tmp_path: Path) -> None:
    from sparkstreamer.preencode import write_index, write_shard

    contract = _contract()
    root = tmp_path / "release"
    video_rows = write_shard(
        root,
        "latent/dsa/shards/0.tar",
        [
            _payload(f"dsa/v{i}/h3-158f-occ-0", av=False, contract=contract, seed=i)
            for i in range(3)
        ],
    ).rows
    rows = [dict(row) for row in video_rows]
    for row in rows:
        row.pop("encoder_contract_digest", None)
        row["metadata"].pop("format_version", None)
    _write(root / "train.jsonl.gz", rows[:2])
    _write(root / "test.jsonl.gz", rows[2:])
    _touch(root / "raw/dsa.tar")
    _write(
        root / "raw.jsonl.gz",
        [{"sample_id": "dsa/v2", "key": "dsa/v2", "shard": "raw/dsa.tar", "num_frames": 200}],
    )
    part = tmp_path / "pre-av1"
    receipt = write_shard(
        part,
        "shards/rank-00000-part-000000.tar",
        [_payload(f"liu-av/s{i}/s0000", av=True, contract=contract, seed=10 + i) for i in range(3)],
    )
    write_index(part / "index.jsonl", receipt.rows)
    _touch(part / "shards/raw.tar")
    _write(
        part / "raw-index.jsonl.gz",
        [
            {
                "sample_id": f"liu-av/s{i}/s0000",
                "key": f"s{i}",
                "shard": "shards/raw.tar",
                "num_frames": 175,
            }
            for i in range(3)
        ],
    )
    (part / "encoder-contract.json").write_text(json.dumps(contract.as_dict()))
    (part / "silence").mkdir()
    safetensors_torch.save_file(
        {"audio_latents": SILENCE}, str(part / "silence/h3-silence-158f.safetensors")
    )
    (part / "COMPLETE.json").write_text(
        json.dumps(
            {
                "schema": "sparkstreamer.minimax-h3-preencode-complete.v1",
                "format_version": H3_AV_PREENCODE_VERSION,
                "samples": 3,
                "encoder_contract_digest": contract.digest,
                "silence_digest": "s",
            }
        )
    )

    report = mix_h3_av(
        root=root,
        video_train_index=root / "train.jsonl.gz",
        video_test_index=root / "test.jsonl.gz",
        video_raw_test_index=root / "raw.jsonl.gz",
        av_parts=[part],
        output=tmp_path / "mix",
        av_fraction=0.75,
        av_test_samples=1,
        place="copy",
        dp_world_size=1,
        validation_slots_per_dataset=1,
    )
    assert report["train"]["av_rows"] == 6
    assert report["warnings"] == ["1 AV copies sit next to a copy of the same shard"]

    stream = SparkARPreencodedStream(
        root=str(root),
        index=str(tmp_path / "mix/train-index.jsonl.gz"),
        topology=Topology(1, 0, 1, 0, sp_size=1),
        seed=42,
        encoder_contract_path=str(tmp_path / "mix/encoder-contract.json"),
        shuffle_buffer=1,
        silent_v1_rows=True,
    )
    stream.bind_silence_latents(SILENCE)
    try:
        batches = [stream.next() for _ in range(len(stream.rows))]
    finally:
        stream.close()
    assert sorted(batch.audio_present for batch in batches) == [False] * 2 + [True] * 6
    audio: dict[str, Any] = {}
    for batch in batches:
        if batch.audio_present:
            source = batch.sample_id.split("~")[0]
            assert batch.dataset_source == "liu-av"
            audio.setdefault(source, batch.audio_latents)
            assert torch.equal(audio[source], batch.audio_latents)
        else:
            assert torch.equal(batch.audio_latents, SILENCE)
    assert len(audio) == 2
