# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sparkstreamer.data.index import read_index
from sparkstreamer.data.split_index import split_raw_latent
from sparkstreamer.data.transport import LocalResolver
from sparkstreamer.errors import DataContractError

RAW_SHARD = "raw-wds/a/a-raw-00000-of-00001.tar"
LATENT_SHARD = "shards/rank-00000-part-000000.tar"


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _raw(sample_id: str, split: str, num_frames: int = 175) -> dict:
    dataset = sample_id.split("/")[0]
    return {
        "sample_id": sample_id,
        "key": sample_id.split("/")[1],
        "shard": RAW_SHARD,
        "epoch_repeats": 1,
        "split": split,
        "num_frames": num_frames,
        "fps": 24.0,
        "caption": "",
        "dataset": dataset,
        "start_frame": 0,
        "source_frame_indices": list(range(158)),
        "video_member": "x.video.mp4",
        "camera_member": "x.camera.npz",
        "manifest_member": "x.manifest.json",
    }


def _ingest_tree(path: Path, rows: list[dict]) -> Path:

    (path / RAW_SHARD).parent.mkdir(parents=True, exist_ok=True)
    (path / RAW_SHARD).write_bytes(b"raw shard")
    index = path / "raw-wds" / "a" / "meta.jsonl"
    _write(index, rows)
    return index


def _preencode_dir(path: Path, sample_ids: list[str], *, samples: int | None = None) -> None:
    (path / "silence").mkdir(parents=True, exist_ok=True)
    (path / "shards").mkdir(parents=True, exist_ok=True)
    (path / LATENT_SHARD).write_bytes(b"latent shard")
    _write(
        path / "index.jsonl",
        [
            {"sample_id": sid, "key": sid.split("/")[1], "shard": LATENT_SHARD, "epoch_repeats": 1}
            for sid in sample_ids
        ],
    )
    (path / "COMPLETE.json").write_text(
        json.dumps(
            {
                "schema": "sparkstreamer.preencode-complete.v1",
                "format_version": "h3.158f.av1",
                "samples": len(sample_ids) if samples is None else samples,
                "encoder_contract_digest": "",
                "silence_digest": "",
            }
        ),
        encoding="utf-8",
    )
    (path / "encoder-contract.json").write_text("{}", encoding="utf-8")
    (path / "silence" / "h3-silence-158f.safetensors").write_bytes(b"silence")


def _fixture(root: Path, sample_ids: list[str], *, latent_parent: Path | None = None) -> tuple[Path, Path]:

    raw_index = _ingest_tree(
        root / "ingest", [_raw(sid, "test" if "k3" in sid else "train") for sid in sample_ids]
    )
    preencode = (latent_parent or root / "latent") / "run"
    _preencode_dir(preencode, sample_ids)
    return raw_index, preencode


class TestGuards:
    def test_root_must_be_an_existing_absolute_directory(self, tmp_path: Path) -> None:
        with pytest.raises(DataContractError, match="existing absolute directory"):
            split_raw_latent(raw_index=tmp_path / "raw.jsonl", output=tmp_path / "out", root="relative")
        with pytest.raises(DataContractError, match="place must be one of"):
            split_raw_latent(
                raw_index=tmp_path / "raw.jsonl", output=tmp_path / "out", root=tmp_path, place="move"
            )

    def test_missing_split_field(self, tmp_path: Path) -> None:
        row = _raw("a/k1/s0000", "train")
        del row["split"]
        index = _ingest_tree(tmp_path / "ingest", [row])
        with pytest.raises(DataContractError, match="lacks split=train|test"):
            split_raw_latent(raw_index=index, output=tmp_path / "out", root=tmp_path)

    def test_no_test_rows(self, tmp_path: Path) -> None:
        index = _ingest_tree(tmp_path / "ingest", [_raw("a/k1/s0000", "train")])
        with pytest.raises(DataContractError, match="no test rows"):
            split_raw_latent(raw_index=index, output=tmp_path / "out", root=tmp_path)

    def test_short_test_rows_are_skipped_by_stage1_not_refused(self, tmp_path: Path) -> None:
        sample_ids = ["a/k1/s0000", "a/k3/s0002", "a/k3b/s0003"]
        rows = [
            _raw("a/k1/s0000", "train"),
            _raw("a/k3/s0002", "test", num_frames=158),
            _raw("a/k3b/s0003", "test"),
        ]
        index = _ingest_tree(tmp_path / "ingest", rows)
        _preencode_dir(tmp_path / "latent" / "run", sample_ids)
        report = split_raw_latent(
            raw_index=index,
            latent_index=tmp_path / "latent" / "run" / "index.jsonl",
            output=tmp_path / "out",
            root=tmp_path,
        )
        assert report["validation"]["test_clips_by_dataset"] == {"a": 2}
        assert report["validation"]["stage1_eligible_by_dataset"] == {"a": 1}
        assert any("fewer than 170 frames" in warning for warning in report["warnings"])

    def test_all_short_test_rows_leave_stage1_without_a_case(self, tmp_path: Path) -> None:
        rows = [_raw("a/k1/s0000", "train"), _raw("a/k3/s0002", "test", num_frames=169)]
        index = _ingest_tree(tmp_path / "ingest", rows)
        _preencode_dir(tmp_path / "latent" / "run", ["a/k1/s0000", "a/k3/s0002"])
        with pytest.raises(DataContractError, match="every test row has fewer than 170 frames"):
            split_raw_latent(
                raw_index=index,
                latent_index=tmp_path / "latent" / "run" / "index.jsonl",
                output=tmp_path / "out",
                root=tmp_path,
            )


class TestRawOnly:
    def test_raw_only_outputs(self, tmp_path: Path) -> None:
        index = _ingest_tree(
            tmp_path / "ingest",
            [_raw("a/k1/s0000", "train"), _raw("a/k2/s0001", "train"), _raw("a/k3/s0002", "test")],
        )
        output = tmp_path / "out"
        report = split_raw_latent(raw_index=index, output=output, root=tmp_path)
        assert report["samples"] == {"train": 2, "test": 1}
        assert report["latent"] is None
        assert report["validation"] is None
        assert report["config_overrides"] is None
        assert sorted(report["files"]) == ["inference-plan.json", "raw-test-index.jsonl.gz"]
        test_rows = read_index(output / "raw-test-index.jsonl.gz")
        assert [row.sample_id for row in test_rows] == ["a/k3/s0002"]
        assert test_rows[0].shard == f"ingest/{RAW_SHARD}"
        plan = json.loads((output / "inference-plan.json").read_text(encoding="utf-8"))
        assert [row["sample_id"] for row in plan] == ["a/k3/s0002"]
        assert (tmp_path / plan[0]["shard"]).is_file()
        assert not (output / "set-overrides.txt").exists()


class TestLatentMode:
    def test_trees_beneath_the_root_are_rebased_in_place(self, tmp_path: Path) -> None:
        sample_ids = ["a/k1/s0000", "a/k2/s0001", "a/k3/s0002", "a/k4/s0003"]
        raw_index, preencode = _fixture(tmp_path, sample_ids)
        output = tmp_path / "out"
        report = split_raw_latent(
            raw_index=raw_index, latent_index=preencode / "index.jsonl", output=output, root=tmp_path
        )
        assert report["samples"] == {"train": 3, "test": 1}
        assert report["latent"]["train"] == 3 and report["latent"]["test"] == 1
        assert report["placement"] == {
            "raw": {"mode": "in_place", "prefix": "ingest"},
            "latent": {"mode": "in_place", "prefix": "latent/run"},
        }
        train = read_index(output / "train-index.jsonl.gz")
        assert [row.sample_id for row in train] == ["a/k1/s0000", "a/k2/s0001", "a/k4/s0003"]
        assert {row.shard for row in train} == {f"latent/run/{LATENT_SHARD}"}
        raw_test = read_index(output / "raw-test-index.jsonl.gz")
        assert raw_test[0].shard == f"ingest/{RAW_SHARD}"
        resolver = LocalResolver(tmp_path)
        for row in (*train, *read_index(output / "test-index.jsonl.gz"), *raw_test):
            assert resolver.resolve(row).is_file()
        overrides = (output / "set-overrides.txt").read_text(encoding="utf-8")
        assert f"--set data.transport.root={tmp_path.resolve()}" in overrides
        assert "--set data.train_index=train-index.jsonl.gz" in overrides
        assert "--set data.preencode_version=h3.158f.av1" in overrides
        assert "--set validation.balance_by_dataset=true" in overrides
        assert "sample_count" not in overrides
        assert any("validate 48 cases" in warning for warning in report["warnings"])
        assert report["config_overrides"]["data"]["index_root"] == str(output.resolve())

    def test_a_tree_outside_the_root_needs_place(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        sample_ids = ["a/k1/s0000", "a/k3/s0002"]
        raw_index, preencode = _fixture(root, sample_ids, latent_parent=tmp_path / "elsewhere")
        with pytest.raises(DataContractError, match="is not beneath the root"):
            split_raw_latent(
                raw_index=raw_index, latent_index=preencode / "index.jsonl", output=tmp_path / "out", root=root
            )
        report = split_raw_latent(
            raw_index=raw_index,
            latent_index=preencode / "index.jsonl",
            output=tmp_path / "out",
            root=root,
            place="hardlink",
        )
        assert report["placement"]["latent"] == {
            "mode": "hardlink",
            "prefix": "latent/run",
            "files": {"linked": 1},
        }
        placed = root / "latent" / "run" / LATENT_SHARD
        assert placed.is_file() and placed.stat().st_ino == (preencode / LATENT_SHARD).stat().st_ino

    @pytest.mark.parametrize(
        "mutate, message",
        [
            ("extra", "must cover the same sample_ids"),
            ("missing", "must cover the same sample_ids"),
            ("samples", "COMPLETE.json records"),
            ("contract", "preencode output lacks encoder-contract"),
        ],
    )
    def test_latent_contract_errors(self, tmp_path: Path, mutate: str, message: str) -> None:
        sample_ids = ["a/k1/s0000", "a/k3/s0002"]
        raw_index, preencode = _fixture(tmp_path, sample_ids)
        if mutate == "extra":
            _preencode_dir(preencode, sample_ids + ["a/k9/s0009"])
        elif mutate == "missing":
            _preencode_dir(preencode, sample_ids[:1])
        elif mutate == "samples":
            _preencode_dir(preencode, sample_ids, samples=7)
        else:
            (preencode / "encoder-contract.json").unlink()
        with pytest.raises(DataContractError, match=message):
            split_raw_latent(
                raw_index=raw_index, latent_index=preencode / "index.jsonl", output=tmp_path / "out", root=tmp_path
            )

    def test_output_exists_and_missing_raw_tree(self, tmp_path: Path) -> None:
        sample_ids = ["a/k1/s0000", "a/k3/s0002"]
        raw_index, preencode = _fixture(tmp_path, sample_ids)
        output = tmp_path / "out"
        split_raw_latent(raw_index=raw_index, latent_index=preencode / "index.jsonl", output=output, root=tmp_path)
        with pytest.raises(DataContractError, match="already exists"):
            split_raw_latent(
                raw_index=raw_index, latent_index=preencode / "index.jsonl", output=output, root=tmp_path
            )
        (tmp_path / "ingest" / RAW_SHARD).unlink()
        with pytest.raises(DataContractError, match="cannot find the raw tree"):
            split_raw_latent(raw_index=raw_index, output=tmp_path / "out2", root=tmp_path)
