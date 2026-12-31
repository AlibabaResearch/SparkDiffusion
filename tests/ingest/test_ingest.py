# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import tarfile
import wave
from pathlib import Path

import numpy as np
import pytest

from sparkstreamer.data.index import read_index, write_index_jsonl_gz
from sparkstreamer.errors import DataContractError
from sparkstreamer.ingest import _load_manifest, _parse_manifest, _resolve_split, run_ingest
from sparkstreamer.ingest.camera import (
    canonical_intrinsics,
    default_static_c2w,
    load_camera_track,
    read_intrinsics_candidate,
    write_deterministic_npz,
    write_deterministic_npy,
)
from sparkstreamer.ingest.media import _run_ffmpeg, _wav_record, prepare_audio_member, video_has_audio
from sparkstreamer.ingest.raw_wds import write_raw_shard
from sparkstreamer.runtime.media import resolve_ffmpeg_executable


def _ffmpeg_available() -> bool:
    try:
        resolve_ffmpeg_executable()
    except DataContractError:
        return False
    return True


ffmpeg = pytest.mark.skipif(not _ffmpeg_available(), reason="ffmpeg is required")


def _entry(**overrides: object) -> dict:
    entry: dict = {"key": "clip01", "video": "/tmp/clip01.mp4", "caption": "c"}
    entry.update(overrides)
    return entry


def _write_wav(path: Path, *, rate: int = 32000, seconds: float = 7.0, channels: int = 1) -> None:
    frames = int(rate * seconds)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x00\x00" * frames)


class TestManifest:
    def test_jsonl_and_array_forms(self, tmp_path: Path) -> None:
        entries = [_entry(key="a"), _entry(key="b")]
        (tmp_path / "array.json").write_text(json.dumps(entries))
        (tmp_path / "lines.jsonl").write_text(
            "".join(json.dumps(entry) + "\n" for entry in entries)
        )
        for name in ("array.json", "lines.jsonl"):
            parsed = _parse_manifest(_load_manifest(tmp_path / name))
            assert [entry.key for entry in parsed] == ["a", "b"]

    def test_single_line_jsonl(self, tmp_path: Path) -> None:
        (tmp_path / "one.jsonl").write_text(json.dumps(_entry(key="a")) + "\n")
        parsed = _parse_manifest(_load_manifest(tmp_path / "one.jsonl"))
        assert [entry.key for entry in parsed] == ["a"]

    def test_multi_line_single_object_is_refused(self, tmp_path: Path) -> None:
        (tmp_path / "pretty.json").write_text(json.dumps(_entry(key="a"), indent=2))
        with pytest.raises(DataContractError, match="JSON array or JSONL"):
            _load_manifest(tmp_path / "pretty.json")

    def test_array_of_non_objects(self, tmp_path: Path) -> None:
        (tmp_path / "bad.json").write_text(json.dumps(["a.mp4"]))
        with pytest.raises(DataContractError, match="not an object"):
            _parse_manifest(_load_manifest(tmp_path / "bad.json"))

    def test_prompt_text_and_scene(self) -> None:
        parsed = _parse_manifest(
            [
                {"key": "a", "video": "/tmp/a.mp4", "prompt": {"text": "hello"}},
                {"key": "b", "video": "/tmp/b.mp4", "prompt": "plain"},
                {"key": "c", "video": "/tmp/c.mp4"},
            ]
        )
        assert [entry.caption for entry in parsed] == ["hello", "plain", ""]

    @pytest.mark.parametrize(
        "entry, message",
        [
            (_entry(key=""), "key"),
            (_entry(key="a/b"), "single path component"),
            (_entry(key="../a"), "non-portable"),
            (_entry(video=None), "video"),
            (_entry(split="valid"), "split"),
            (_entry(camera=3), "camera"),
        ],
    )
    def test_invalid_entries(self, entry: dict, message: str) -> None:
        with pytest.raises(DataContractError, match=message):
            _parse_manifest([entry])

    def test_duplicate_keys_rejected(self) -> None:
        with pytest.raises(DataContractError, match="duplicate"):
            _parse_manifest([_entry(), _entry()])


class TestSplit:
    def test_explicit_split_wins(self) -> None:
        parsed = _parse_manifest([_entry()])
        assert _resolve_split(parsed[0], num_frames=175, test_percent=0.0, split_seed=42) == "train"
        parsed = _parse_manifest([_entry(split="test")])
        assert _resolve_split(parsed[0], num_frames=175, test_percent=0.0, split_seed=42) == "test"

    def test_hash_split_is_deterministic(self) -> None:
        parsed = _parse_manifest([_entry()])
        first = _resolve_split(parsed[0], num_frames=175, test_percent=5.0, split_seed=42)
        second = _resolve_split(parsed[0], num_frames=175, test_percent=5.0, split_seed=42)
        assert first == second
        assert _resolve_split(parsed[0], num_frames=175, test_percent=100.0, split_seed=42) == "test"
        assert _resolve_split(parsed[0], num_frames=175, test_percent=0.0, split_seed=42) == "train"

    def test_clips_shorter_than_the_validation_window_stay_in_train(self) -> None:
        parsed = _parse_manifest([_entry()])
        assert _resolve_split(parsed[0], num_frames=158, test_percent=100.0, split_seed=42) == "train"
        parsed = _parse_manifest([_entry(split="test")])
        with pytest.raises(DataContractError, match="at least 170"):
            _resolve_split(parsed[0], num_frames=169, test_percent=0.0, split_seed=42)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"samples_per_shard": 0},
            {"workers": 0},
            {"test_percent": -1.0},
            {"test_percent": 101.0},
            {"split_seed": -1},
            {"dataset": "a/b"},
        ],
    )
    def test_parameter_guards_raise_before_io(self, kwargs: dict) -> None:
        with pytest.raises(DataContractError):
            run_ingest(manifest="/nonexistent", output="/tmp/nonexistent-out", **kwargs)


class TestCameraMembers:
    def test_deterministic_npz_bytes(self, tmp_path: Path) -> None:
        value = {"c2w": default_static_c2w(4)}
        first, second = tmp_path / "a.npz", tmp_path / "b.npz"
        write_deterministic_npz(first, value)
        write_deterministic_npz(second, value)
        assert first.read_bytes() == second.read_bytes()

    def test_deterministic_npy(self, tmp_path: Path) -> None:
        target = tmp_path / "k.npy"
        write_deterministic_npy(target, default_static_c2w(3))
        assert np.load(target).shape == (3, 4, 4)

    def test_load_track_inverts_w2c(self, tmp_path: Path) -> None:
        c2w = default_static_c2w(6)
        c2w[:, :3, 3] = 1.0
        path = tmp_path / "camera.npz"
        np.savez(path, w2c=np.linalg.inv(c2w).astype(np.float32))
        loaded = load_camera_track(path, num_frames=6, sample_id="x")
        np.testing.assert_allclose(loaded, c2w, rtol=1e-5, atol=1e-5)

    def test_load_track_rejects_short_track(self, tmp_path: Path) -> None:
        path = tmp_path / "camera.npz"
        np.savez(path, c2w=default_static_c2w(3))
        with pytest.raises(DataContractError, match="covers 3 frames"):
            load_camera_track(path, num_frames=5, sample_id="x")

    def test_intrinsics_forms(self, tmp_path: Path) -> None:
        pixel = np.array([[752.8, 0.0, 675.0], [0.0, 727.9, 373.0], [0.0, 0.0, 1.0]], np.float32)
        static = tmp_path / "static.npy"
        np.save(static, pixel)
        candidate, provenance = read_intrinsics_candidate(static)
        assert provenance == "static.npy"
        matrices = canonical_intrinsics(candidate, num_frames=5, sample_id="x")
        assert matrices.shape == (5, 3, 3)
        vectors = tmp_path / "vectors.npz"
        np.savez(vectors, fx=np.full(2, 752.8), fy=np.full(2, 727.9))
        candidate, provenance = read_intrinsics_candidate(vectors)
        assert provenance == "vectors.npz:fx,fy"
        assert canonical_intrinsics(candidate, num_frames=2, sample_id="x").shape == (2, 3, 3)

    def test_static_intrinsics_vector_covers_full_clip(self, tmp_path: Path) -> None:
        path = tmp_path / "intrinsics.npy"
        np.save(path, [752.8, 727.9, 675.0, 373.0])
        candidate, _ = read_intrinsics_candidate(path)
        matrices = canonical_intrinsics(candidate, num_frames=170, sample_id="x")
        expected = np.array([[752.8, 0.0, 675.0], [0.0, 727.9, 373.0], [0.0, 0.0, 1.0]], np.float32)
        np.testing.assert_array_equal(matrices, np.broadcast_to(expected, (170, 3, 3)))

    def test_short_intrinsics_track_is_not_static(self) -> None:
        with pytest.raises(DataContractError, match="cover 1 frames"):
            canonical_intrinsics(np.ones((1, 4)), num_frames=170, sample_id="x")

    def test_intrinsics_errors(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.npy"
        np.save(path, np.zeros((2, 5), np.float32))
        candidate, _ = read_intrinsics_candidate(path)
        with pytest.raises(DataContractError, match="unsupported shape"):
            canonical_intrinsics(candidate, num_frames=3, sample_id="x")
        empty = tmp_path / "empty.npz"
        np.savez(empty, other=np.zeros(3))
        assert read_intrinsics_candidate(empty) == (None, None)


class TestRawShards:
    def _build(self, root: Path) -> tuple[dict, dict]:
        root.mkdir(parents=True)
        files = {
            "a.video.mp4": root / "a.video.mp4",
            "a.manifest.json": root / "a.manifest.json",
        }
        files["a.video.mp4"].write_bytes(b"video-a")
        files["a.manifest.json"].write_bytes(b"{}")
        receipt, digests = write_raw_shard(
            root / "out", "raw-wds/ds/ds-raw-00000-of-00001.tar", [("a", files)]
        )
        return {
            "size": receipt.size,
            "digest": receipt.digest,
            "md5_b64": receipt.md5_b64,
            "members": digests,
            "path": root / "out" / receipt.relative_path,
        }, files

    def test_deterministic_tar_and_member_digests(self, tmp_path: Path) -> None:
        first, _ = self._build(tmp_path / "one")
        second, _ = self._build(tmp_path / "two")
        assert first["path"].read_bytes() == second["path"].read_bytes()
        assert first["size"] == second["size"]
        assert first["digest"] == second["digest"]
        assert len(first["md5_b64"]) == 24
        assert set(first["members"][0]) == {"a.video.mp4", "a.manifest.json"}
        assert all(len(digest) == 64 for digest in first["members"][0].values())
        with tarfile.open(first["path"], "r:") as archive:
            members = archive.getmembers()
            assert [info.name for info in members] == ["a.manifest.json", "a.video.mp4"]
            assert all(info.mtime == 0 and info.mode == 0o644 for info in members)

    def test_duplicate_keys_and_existing_target(self, tmp_path: Path) -> None:
        files = {"a.video.mp4": tmp_path / "a.video.mp4"}
        files["a.video.mp4"].write_bytes(b"v")
        with pytest.raises(DataContractError, match="duplicate sample keys"):
            write_raw_shard(tmp_path / "o", "raw.tar", [("a", files), ("a", files)])
        write_raw_shard(tmp_path / "o", "raw.tar", [("a", files)])
        with pytest.raises(DataContractError, match="already exists"):
            write_raw_shard(tmp_path / "o", "raw.tar", [("a", files)])

    def test_missing_staged_member(self, tmp_path: Path) -> None:
        with pytest.raises(DataContractError, match="staged member is missing"):
            write_raw_shard(
                tmp_path / "o", "raw.tar", [("a", {"a.video.mp4": tmp_path / "nope.mp4"})]
            )


def test_write_index_jsonl_gz_deterministic(tmp_path: Path) -> None:
    rows = [
        {
            "sample_id": "a",
            "key": "a",
            "shard": "raw-wds/ds/ds-raw-00000-of-00001.tar",
            "epoch_repeats": 1,
        },
        {
            "sample_id": "b",
            "key": "b",
            "shard": "raw-wds/ds/ds-raw-00000-of-00001.tar",
        },
    ]
    first, second = tmp_path / "a.jsonl.gz", tmp_path / "b.jsonl.gz"
    write_index_jsonl_gz(first, rows)
    write_index_jsonl_gz(second, rows)
    assert first.read_bytes() == second.read_bytes()
    assert first.read_bytes()[4:8] == b"\x00\x00\x00\x00"
    assert read_index(first)[0].sample_id == "a"


class TestAudio:
    def test_wav_record_window(self, tmp_path: Path) -> None:
        path = tmp_path / "ok.wav"
        _write_wav(path, seconds=7.0)
        record = _wav_record(path, label="test")
        assert record == {"sample_rate": 32000, "channels": 1, "num_samples": 224000}

    def test_wav_record_rejects_bad_rate_and_length(self, tmp_path: Path) -> None:
        wrong_rate = tmp_path / "rate.wav"
        _write_wav(wrong_rate, rate=44100, seconds=7.0)
        with pytest.raises(DataContractError, match="32000 Hz"):
            _wav_record(wrong_rate, label="test")
        short = tmp_path / "short.wav"
        _write_wav(short, seconds=1.0)
        with pytest.raises(DataContractError, match="does not fit"):
            _wav_record(short, label="test")

    @ffmpeg
    def test_prepare_audio_member_from_user_file(self, tmp_path: Path) -> None:
        source = tmp_path / "user.wav"
        _write_wav(source, rate=44100, seconds=7.5)
        record = prepare_audio_member(
            video_path=tmp_path / "unused.mp4",
            requested_audio=source,
            target=tmp_path / "staged.wav",
        )
        assert record is not None
        assert record["sample_rate"] == 32000
        assert record["source"] == "user_file"
        assert (tmp_path / "staged.wav").is_file()

    @ffmpeg
    def test_video_has_audio_detection(self, tmp_path: Path) -> None:
        silent = tmp_path / "silent.mp4"
        talking = tmp_path / "talking.mp4"
        _run_ffmpeg(
            [
                "-f", "lavfi", "-i", "testsrc2=size=128x96:rate=24",
                "-frames:v", "2", "-c:v", "libx264", str(silent),
            ],
            label="make silent video",
        )
        assert video_has_audio(silent) is False
        _run_ffmpeg(
            [
                "-f", "lavfi", "-i", "testsrc2=size=128x96:rate=24",
                "-f", "lavfi", "-t", "1.5", "-i", "sine=frequency=440:sample_rate=44100",
                "-frames:v", "2", "-shortest", "-c:v", "libx264", "-c:a", "aac", str(talking),
            ],
            label="make talking video",
        )
        assert video_has_audio(talking) is True