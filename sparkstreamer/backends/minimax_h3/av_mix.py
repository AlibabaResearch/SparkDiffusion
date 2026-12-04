# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import random
import shutil
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

from sparkstreamer.data.index import IndexRow, read_index, validate_relative_key
from sparkstreamer.data.sampling import CanonicalSampler, ReaderIdentity, SamplingConfig
from sparkstreamer.data.transport import LocalResolver
from sparkstreamer.errors import DataContractError

from .artifacts import _is_v1_row, read_encoder_contract, validate_generation_rows
from .codec import H3_AV_PREENCODE_VERSION
from .validation_stream import source_video_id, validation_candidates

MIX_SCHEMA = "sparkstreamer.minimax-h3-av-mix.v1"
COMPLETE_SCHEMA = "sparkstreamer.minimax-h3-preencode-complete.v1"
SILENCE_MEMBER = "silence/h3-silence-158f.safetensors"
VALIDATION_FRAMES = 170
PLACE_MODES = ("none", "copy", "hardlink")


@dataclass(frozen=True)
class AVPart:

    name: str
    path: Path
    rows: tuple[IndexRow, ...]
    raw_rows: Mapping[str, IndexRow]
    contract_digest: str
    silence_digest: str


@dataclass(frozen=True)
class _Group:
    part: AVPart
    shard: str
    rows: tuple[IndexRow, ...]


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DataContractError(f"cannot read {path}: {exc}") from exc


def _first_existing(path: Path, names: Sequence[str]) -> Path:
    for name in names:
        if (path / name).is_file():
            return path / name
    raise DataContractError(f"{path} lacks {' or '.join(names)}")


def load_av_part(path: Path, name: str) -> AVPart:

    path = path.expanduser().resolve()
    complete = _read_json(path / "COMPLETE.json")
    if complete.get("schema") != COMPLETE_SCHEMA:
        raise DataContractError(f"{path}/COMPLETE.json is not {COMPLETE_SCHEMA}")
    if complete.get("format_version") != H3_AV_PREENCODE_VERSION:
        raise DataContractError(f"{path} is not an {H3_AV_PREENCODE_VERSION} preencode output")
    rows = read_index(_first_existing(path, ("index.jsonl", "index.jsonl.gz")))
    if len(rows) != int(complete.get("samples", -1)):
        raise DataContractError(
            f"{path} index has {len(rows)} rows but COMPLETE.json records {complete.get('samples')}"
        )
    digest = str(complete.get("encoder_contract_digest") or "")
    for row in rows:
        if _is_v1_row(row):
            raise DataContractError(
                f"{path} row {row.sample_id!r} is not {H3_AV_PREENCODE_VERSION}"
            )
        if row.values.get("encoder_contract_digest") != digest:
            raise DataContractError(f"{path} row {row.sample_id!r} has another encoder contract")
        if row.epoch_repeats != 1:
            raise DataContractError(f"{path} row {row.sample_id!r} already has epoch_repeats")
    for member in ("encoder-contract.json", SILENCE_MEMBER):
        if not (path / member).is_file():
            raise DataContractError(f"{path} lacks {member}")
    raw = read_index(_first_existing(path, ("raw-index.jsonl.gz", "raw-index.jsonl")))
    return AVPart(
        name=name,
        path=path,
        rows=rows,
        raw_rows={row.sample_id: row for row in raw},
        contract_digest=digest,
        silence_digest=str(complete.get("silence_digest") or ""),
    )


def _shard_runs(rows: Iterable[IndexRow]) -> list[tuple[str, list[IndexRow]]]:

    runs: list[tuple[str, list[IndexRow]]] = []
    for row in rows:
        if runs and runs[-1][0] == row.shard:
            runs[-1][1].append(row)
        else:
            runs.append((row.shard, [row]))
    return runs


def _rank(seed: int, value: str) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()


def _start_frame(row: IndexRow) -> int:
    if row.values.get("start_frame") is not None:
        return int(row.values["start_frame"])
    indices = row.values.get("source_frame_indices")
    if isinstance(indices, (list, tuple)) and indices:
        return int(min(indices))
    raise DataContractError(f"H3 sample {row.sample_id!r} has no start frame")


def _stage1_eligible(row: IndexRow, raw_rows: Mapping[str, IndexRow]) -> bool:

    raw = raw_rows.get(source_video_id(row))
    return (
        raw is not None and int(raw.values["num_frames"]) >= _start_frame(row) + VALIDATION_FRAMES
    )


def _placed(part: AVPart, av_dest: str, shard: str) -> str:
    return validate_relative_key(f"{av_dest}/{part.name}/{shard}")


def _av_row(part: AVPart, av_dest: str, row: IndexRow, copy: int) -> dict[str, Any]:
    values = dict(row.values)
    values["shard"] = _placed(part, av_dest, row.shard)
    if copy:
        values["sample_id"] = f"{row.sample_id}~r{copy:03d}"
        values["mix_copy_of"] = row.sample_id
    return values


def _copies(groups: Sequence[_Group], target: float, seed: int) -> list[int]:

    rows = sum(len(group.rows) for group in groups)
    per_row = target / rows
    if per_row <= 1.0:
        return [1] * len(groups)
    base = math.floor(per_row)
    extra_rows = target - base * rows
    order = sorted(
        range(len(groups)),
        key=lambda i: _rank(seed, f"copy:{groups[i].part.name}:{groups[i].shard}"),
    )
    copies = [base] * len(groups)
    added = 0
    for index in order:
        if added + len(groups[index].rows) / 2 > extra_rows:
            break
        copies[index] += 1
        added += len(groups[index].rows)
    return copies


def _interleave(
    video_runs: Sequence[tuple[str, list[IndexRow]]],
    av_runs: Sequence[tuple[str, list[dict[str, Any]]]],
    seed: int,
) -> tuple[list[dict[str, Any]], int]:

    rng = random.Random(seed)
    order = list(range(len(av_runs)))
    rng.shuffle(order)
    slots = max(1, len(video_runs))
    buckets: list[list[int]] = [[] for _ in range(slots)]
    for position, index in enumerate(order):
        buckets[min(slots - 1, int((position + rng.random()) * slots / len(order)))].append(index)
    merged: list[dict[str, Any]] = []
    carry: list[int] = []
    merged_runs = 0

    def emit(pending: list[int], *, final: bool) -> list[int]:
        nonlocal merged_runs
        last = merged[-1]["shard"] if merged else None
        while pending:
            choice = next((i for i in pending if av_runs[i][0] != last), None)
            if choice is None:
                if not final:
                    return pending
                choice = pending[0]
                merged_runs += 1
            pending.remove(choice)
            merged.extend(av_runs[choice][1])
            last = av_runs[choice][0]
        return pending

    for slot in range(slots):
        carry = emit(carry + buckets[slot], final=False)
        if slot < len(video_runs):
            merged.extend(dict(row.values) for row in video_runs[slot][1])
    emit(carry, final=True)
    return merged, merged_runs


def _epoch_profile(
    rows: Sequence[IndexRow], *, seed: int, shuffle_buffer: int = 4096, deciles: int = 10
) -> list[float]:

    sampler = CanonicalSampler(
        rows,
        SamplingConfig(
            seed=seed,
            pixel_frames=158,
            random_start=False,
            fixed_start_from_index=True,
            shuffle_buffer=shuffle_buffer,
            partition_mode="node_shard",
        ),
        ReaderIdentity(rank=0, world_size=1),
    )
    flags: list[bool] = []
    for _, group in sampler.node_shard_groups(0):
        for row in group:
            flags.extend([not _is_v1_row(row)] * row.epoch_repeats)
    bounds = [round(i * len(flags) / deciles) for i in range(deciles + 1)]
    return [
        round(sum(flags[start:stop]) / max(1, stop - start), 4)
        for start, stop in pairwise(bounds)
    ]


def _write_index(path: Path, rows: Iterable[Mapping[str, Any]]) -> str:
    digest = hashlib.sha256()
    with (
        path.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as handle,
    ):
        for values in rows:
            line = (
                json.dumps(
                    values,
                    allow_nan=False,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    sort_keys=True,
                )
                + "\n"
            ).encode()
            digest.update(line)
            handle.write(line)
    return digest.hexdigest()


def place_file(source: Path, target: Path, mode: str) -> str:
    size = source.stat().st_size
    if target.exists():
        if not target.is_file() or target.stat().st_size != size:
            raise DataContractError(f"{target} exists with other content than {source}")
        return "present"
    if mode == "none":
        raise DataContractError(f"AV shard is not placed beneath the root: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if mode == "hardlink":
        os.link(source, target)
        return "linked"
    temporary = target.with_name(f".{target.name}.partial")
    shutil.copyfile(source, temporary)
    if temporary.stat().st_size != size:
        temporary.unlink(missing_ok=True)
        raise DataContractError(f"short copy of {source}")
    os.replace(temporary, target)
    return "copied"


def mix_h3_av(
    *,
    root: Path,
    video_train_index: Path,
    video_test_index: Path,
    video_raw_test_index: Path,
    av_parts: Sequence[Path],
    output: Path,
    av_fraction: float,
    av_dest: str = "av1",
    place: str = "none",
    av_test_samples: int = 16,
    dp_world_size: int = 4,
    validation_slots_per_dataset: int = 2,
    seed: int = 42,
    shuffle_buffer: int = 4096,
) -> dict[str, Any]:

    root = root.expanduser()
    if not root.is_absolute() or not root.is_dir():
        raise DataContractError(f"--root must be an existing absolute directory: {root}")
    av_dest = validate_relative_key(av_dest, field="av_dest")
    if place not in PLACE_MODES:
        raise DataContractError(f"place must be one of {PLACE_MODES}")
    if not 0.0 < float(av_fraction) < 1.0:
        raise DataContractError("av_fraction must lie strictly between 0 and 1")
    if not av_parts:
        raise DataContractError("at least one AV preencode output is required")
    if av_test_samples < 0 or dp_world_size < 1 or validation_slots_per_dataset < 1:
        raise DataContractError("AV test samples, DP world size and slots must be valid counts")
    output = output.expanduser().resolve()
    if output.exists():
        raise DataContractError(f"output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    video_train = read_index(video_train_index)
    video_test = read_index(video_test_index)
    video_raw = {row.sample_id: row for row in read_index(video_raw_test_index)}
    for label, rows in (("train", video_train), ("test", video_test)):
        foreign = [row.sample_id for row in rows if not _is_v1_row(row)]
        if foreign:
            raise DataContractError(f"video {label} index holds non-v1 rows: {foreign[:3]}")

    parts = [load_av_part(Path(path), f"part{index:02d}") for index, path in enumerate(av_parts)]
    if (
        len({part.contract_digest for part in parts}) != 1
        or len({part.silence_digest for part in parts}) != 1
    ):
        raise DataContractError(
            "AV parts were encoded under different encoder contracts or silences"
        )
    taken = {row.sample_id for row in (*video_train, *video_test)}
    taken_raw = set(video_raw)
    for part in parts:
        for sample_id in (row.sample_id for row in part.rows):
            if sample_id in taken:
                raise DataContractError(f"AV sample ID {sample_id!r} collides with another row")
            taken.add(sample_id)
        for sample_id in part.raw_rows:
            if sample_id in taken_raw:
                raise DataContractError(f"AV raw sample ID {sample_id!r} collides with another row")
            taken_raw.add(sample_id)
    video_shards = {row.shard for row in (*video_train, *video_test, *video_raw.values())}
    clash = sorted(
        video_shards & {f"{av_dest}/{part.name}/{row.shard}" for part in parts for row in part.rows}
    )
    if clash:
        raise DataContractError(f"av_dest {av_dest!r} overlaps released shards: {clash[:3]}")

    eligible = sorted(
        (
            (part, row)
            for part in parts
            for row in part.rows
            if _stage1_eligible(row, part.raw_rows)
        ),
        key=lambda item: _rank(seed, f"test:{item[1].sample_id}"),
    )
    if len(eligible) < av_test_samples:
        raise DataContractError(
            f"only {len(eligible)} AV samples have {VALIDATION_FRAMES} raw frames; "
            f"cannot hold out {av_test_samples}"
        )
    held = eligible[:av_test_samples]
    held_ids = {row.sample_id for _, row in held}
    groups = [
        _Group(part, shard, tuple(rows))
        for part in parts
        for shard, rows in sorted(
            _shard_runs(
                sorted((r for r in part.rows if r.sample_id not in held_ids), key=lambda r: r.shard)
            ),
            key=lambda run: run[0],
        )
    ]
    if not groups:
        raise DataContractError("no AV rows remain for training after the hold-out")

    video_occurrences = sum(row.epoch_repeats for row in video_train)
    av_rows = sum(len(group.rows) for group in groups)
    target = float(av_fraction) / (1.0 - float(av_fraction)) * video_occurrences
    copies = _copies(groups, target, seed)
    av_runs = [
        (
            _placed(group.part, av_dest, group.shard),
            [_av_row(group.part, av_dest, row, copy) for row in group.rows],
        )
        for group, count in zip(groups, copies, strict=True)
        for copy in range(count)
    ]
    train_values, merged_runs = _interleave(_shard_runs(video_train), av_runs, seed)
    test_values = [dict(row.values) for row in video_test] + [
        _av_row(part, av_dest, row, 0) for part, row in held
    ]
    raw_values = [dict(row.values) for row in video_raw.values()] + [
        {
            **part.raw_rows[source_video_id(row)].values,
            "shard": _placed(part, av_dest, part.raw_rows[source_video_id(row)].shard),
        }
        for part, row in held
    ]

    needed: dict[Path, Path] = {}
    for part in parts:
        shards = {row.shard for row in part.rows}
        shards |= {part.raw_rows[source_video_id(row)].shard for p, row in held if p is part}
        for shard in shards:
            needed[part.path / shard] = root / _placed(part, av_dest, shard)
    placement = Counter(place_file(source, target, place) for source, target in sorted(needed.items()))

    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        digests = {
            "train-index.jsonl.gz": _write_index(staging / "train-index.jsonl.gz", train_values),
            "test-index.jsonl.gz": _write_index(staging / "test-index.jsonl.gz", test_values),
            "raw-test-index.jsonl.gz": _write_index(
                staging / "raw-test-index.jsonl.gz", raw_values
            ),
        }
        shutil.copyfile(parts[0].path / "encoder-contract.json", staging / "encoder-contract.json")
        (staging / "silence").mkdir()
        shutil.copyfile(parts[0].path / SILENCE_MEMBER, staging / SILENCE_MEMBER)

        _, profile = read_encoder_contract(staging / "encoder-contract.json")
        train_rows = read_index(staging / "train-index.jsonl.gz")
        test_rows = read_index(staging / "test-index.jsonl.gz")
        raw_rows = {row.sample_id: row for row in read_index(staging / "raw-test-index.jsonl.gz")}
        validate_generation_rows(train_rows, profile, silent_v1_rows=True)
        validate_generation_rows(test_rows, profile, silent_v1_rows=True)
        valid_rows = [row for row in test_rows if _stage1_eligible(row, raw_rows)]
        datasets = Counter(row.sample_id.split("/")[0] for row in valid_rows)
        sample_count = (
            math.ceil(len(datasets) * validation_slots_per_dataset / dp_world_size) * dp_world_size
        )
        try:
            slots = validation_candidates(
                valid_rows, sample_count=sample_count, seed=seed, balance=True
            )
        except DataContractError as exc:
            raise DataContractError(
                f"validation with {sample_count} slots over {len(datasets)} datasets fails "
                f"({exc}); lower validation_slots_per_dataset"
            ) from exc
        resolver = LocalResolver(root)
        needed_rows = {row.shard: row for row in (*train_rows, *test_rows)}
        for reserve in slots:
            for row in reserve:
                raw = raw_rows[source_video_id(row)]
                needed_rows.setdefault(raw.shard, raw)
        missing: list[str] = []
        for row in needed_rows.values():
            try:
                resolver.resolve(row)
            except DataContractError as exc:
                missing.append(str(exc))
        if missing:
            raise DataContractError(
                f"{len(missing)} shards do not resolve beneath the root: {missing[:3]}"
            )
        av_names = {row.sample_id.split("/")[0] for _, row in held}
        av_occurrences = sum(1 for row in train_rows if not _is_v1_row(row))
        warnings = []
        if av_occurrences / len(train_rows) > float(av_fraction) + 0.02:
            warnings.append(
                "the AV rows alone exceed the requested share; each AV sample is listed once"
            )
        if not held:
            warnings.append("no AV sample is held out: validation reports no audio loss")
        if merged_runs:
            warnings.append(f"{merged_runs} AV copies sit next to a copy of the same shard")
        report = {
            "schema": MIX_SCHEMA,
            "root": str(root),
            "av_dest": av_dest,
            "place": place,
            "placement": dict(placement),
            "inputs": {
                "video_train_index": str(Path(video_train_index).resolve()),
                "video_test_index": str(Path(video_test_index).resolve()),
                "video_raw_test_index": str(Path(video_raw_test_index).resolve()),
                "av_parts": {part.name: str(part.path) for part in parts},
            },
            "encoder_contract_digest": parts[0].contract_digest,
            "silence_digest": parts[0].silence_digest,
            "train": {
                "video_occurrences": video_occurrences,
                "video_shard_runs": len(_shard_runs(video_train)),
                "av_samples": av_rows,
                "av_shard_runs": len(groups),
                "av_copies_min": min(copies),
                "av_copies_max": max(copies),
                "av_rows": av_occurrences,
                "requested_av_fraction": float(av_fraction),
                "av_fraction": round(av_occurrences / len(train_rows), 6),
                "merged_adjacent_av_runs": merged_runs,
                "av_share_by_epoch_tenth": _epoch_profile(
                    train_rows, seed=seed, shuffle_buffer=shuffle_buffer
                ),
            },
            "test": {
                "video_rows": len(video_test),
                "av_rows": len(held),
                "stage1_eligible_by_dataset": dict(sorted(datasets.items())),
                "validation_sample_count": sample_count,
                "av_validation_slots": sum(
                    1 for reserve in slots if reserve[0].sample_id.split("/")[0] in av_names
                ),
            },
            "files": digests,
            "warnings": warnings,
        }
        overrides = {
            "data": {
                "transport": {"kind": "local", "root": str(root)},
                "index_root": str(output),
                "train_index": "train-index.jsonl.gz",
                "test_index": "test-index.jsonl.gz",
                "raw_test_index": "raw-test-index.jsonl.gz",
                "encoder_contract_path": str(output / "encoder-contract.json"),
                "silence_latents_path": str(output / SILENCE_MEMBER),
                "preencode_version": H3_AV_PREENCODE_VERSION,
                "silent_v1_rows": True,
            },
            "validation": {"sample_count": sample_count, "balance_by_dataset": True},
        }
        report["config_overrides"] = overrides
        (staging / "mix-report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (staging / "set-overrides.txt").write_text(
            "".join(f"--set {key}={value}\n" for key, value in _flatten(overrides)),
            encoding="utf-8",
        )
        os.rename(staging, output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return report


def _flatten(values: Mapping[str, Any], prefix: str = "") -> list[tuple[str, Any]]:
    items: list[tuple[str, Any]] = []
    for key, value in values.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            items.extend(_flatten(value, f"{name}."))
        else:
            items.append((name, json.dumps(value) if isinstance(value, bool) else value))
    return items
