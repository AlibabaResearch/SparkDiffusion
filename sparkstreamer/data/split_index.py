# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from sparkstreamer.backends.minimax_h3.av_mix import PLACE_MODES, place_file
from sparkstreamer.data.index import IndexRow, read_index, write_index_jsonl_gz
from sparkstreamer.data.transport import LocalResolver
from sparkstreamer.errors import DataContractError

SPLIT_SCHEMA = "sparkstreamer.raw-index-split.v2"
VALIDATION_FRAMES = 170
SILENCE_MEMBER = "silence/h3-silence-158f.safetensors"
RECIPE_SAMPLE_COUNTS = (12, 48)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DataContractError(f"cannot read {path}: {exc}") from exc


def _file_digest(path: Path) -> str:
    digest = hashlib.blake2s()
    with path.open("rb") as handle:
        while chunk := handle.read(16 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _num_frames(row: IndexRow) -> int:
    try:
        return int(row.values["num_frames"])
    except (KeyError, TypeError, ValueError) as exc:
        raise DataContractError(f"raw row {row.sample_id!r} lacks an integer num_frames") from exc


def _tree_base(index_path: Path, rows: tuple[IndexRow, ...], label: str) -> Path:

    first = rows[0].shard
    for base in index_path.resolve().parents:
        if (base / first).is_file():
            return base
    raise DataContractError(
        f"cannot find the {label} tree of {index_path}: no parent directory holds {first}"
    )


def _rebase(
    rows: tuple[IndexRow, ...],
    *,
    base: Path,
    root: Path,
    label: str,
    place: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:

    try:
        prefix = base.relative_to(root).as_posix()
        placement = {"mode": "in_place", "prefix": prefix}
    except ValueError:
        if place == "none":
            raise DataContractError(
                f"the {label} tree {base} is not beneath the root {root}; choose a root that holds "
                "both trees, or pass --place hardlink|copy to place it under the root"
            ) from None
        prefix = f"{label}/{base.name}"
        counts = Counter(
            place_file(base / shard, root / prefix / shard, place)
            for shard in sorted({row.shard for row in rows})
        )
        placement = {"mode": place, "prefix": prefix, "files": dict(sorted(counts.items()))}
    values = []
    for row in rows:
        moved = dict(row.values)
        if prefix not in ("", "."):
            moved["shard"] = f"{prefix}/{row.shard}"
        values.append(moved)
    return values, placement


def _flatten(values: Mapping[str, Any], prefix: str = "") -> list[tuple[str, Any]]:
    items: list[tuple[str, Any]] = []
    for key, value in values.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            items.extend(_flatten(value, f"{name}."))
        else:
            items.append((name, json.dumps(value) if isinstance(value, bool) else value))
    return items


def split_raw_latent(
    *,
    raw_index: str | Path,
    latent_index: str | Path | None = None,
    output: str | Path,
    root: str | Path,
    place: str = "none",
) -> dict[str, Any]:

    if place not in PLACE_MODES:
        raise DataContractError(f"place must be one of {PLACE_MODES}")
    root_path = Path(root).expanduser()
    if not root_path.is_absolute() or not root_path.is_dir():
        raise DataContractError(f"root must be an existing absolute directory: {root}")
    root_path = root_path.resolve()

    raw_rows = read_index(raw_index)
    for row in raw_rows:
        split = row.values.get("split")
        if split not in ("train", "test"):
            raise DataContractError(
                f"raw row {row.sample_id!r} lacks split=train|test (has {split!r}); "
                "ingest assigns the split when the manifest entry omits one"
            )
    test_raw = [row for row in raw_rows if row.values["split"] == "test"]
    if not test_raw:
        raise DataContractError("the raw index has no test rows; at least one is required")
    short = sorted(
        {row.sample_id for row in test_raw if _num_frames(row) < VALIDATION_FRAMES}
    )
    if latent_index is not None and len(short) == len(test_raw):
        raise DataContractError(
            f"every test row has fewer than {VALIDATION_FRAMES} frames, so stage-1 validation has "
            f"no case (it reads the {VALIDATION_FRAMES}-frame camera trajectory): {short[:3]}"
        )
    warnings: list[str] = []
    if short:
        warnings.append(
            f"{len(short)} test rows have fewer than {VALIDATION_FRAMES} frames; stage-1 "
            f"validation skips them: {short[:3]}"
        )

    raw_by_id = {row.sample_id: row for row in raw_rows}
    split_of = {sid: raw_by_id[sid].values["split"] for sid in raw_by_id}

    latent_rows: tuple[IndexRow, ...] = ()
    preencode_dir: Path | None = None
    format_version: str | None = None
    contract_digest = silence_digest = ""
    if latent_index is not None:
        latent_path = Path(latent_index)
        preencode_dir = latent_path.parent
        latent_rows = read_index(latent_path)
        complete = _read_json(preencode_dir / "COMPLETE.json")
        format_version = complete.get("format_version")
        if not isinstance(format_version, str) or not format_version:
            raise DataContractError(f"{preencode_dir}/COMPLETE.json lacks format_version")
        if len(latent_rows) != int(complete.get("samples", -1)):
            raise DataContractError(
                f"{latent_path} has {len(latent_rows)} rows but COMPLETE.json records "
                f"{complete.get('samples')} samples"
            )
        contract_digest = str(complete.get("encoder_contract_digest") or "")
        silence_digest = str(complete.get("silence_digest") or "")
        latent_ids = {row.sample_id for row in latent_rows}
        missing = sorted(sid for sid in raw_by_id if sid not in latent_ids)
        extra = sorted(row.sample_id for row in latent_rows if row.sample_id not in raw_by_id)
        if missing or extra:
            raise DataContractError(
                "the latent index and the raw index must cover the same sample_ids; "
                f"missing latent rows: {missing[:3]}, latent rows absent from raw: {extra[:3]}"
            )
        for member in ("encoder-contract.json", SILENCE_MEMBER):
            if not (preencode_dir / member).is_file():
                raise DataContractError(f"preencode output lacks {member}: {preencode_dir}")

    raw_values, raw_placement = _rebase(
        raw_rows,
        base=_tree_base(Path(raw_index), raw_rows, "raw"),
        root=root_path,
        label="raw",
        place=place,
    )
    raw_by_shifted = dict(zip((row.sample_id for row in raw_rows), raw_values))
    latent_values: list[dict[str, Any]] = []
    latent_placement: dict[str, Any] | None = None
    if latent_rows:
        latent_values, latent_placement = _rebase(
            latent_rows, base=preencode_dir.resolve(), root=root_path, label="latent", place=place
        )

    resolver = LocalResolver(root_path)
    unresolved: list[str] = []
    for values in {str(v["shard"]): v for v in (*raw_values, *latent_values)}.values():
        try:
            resolver.resolve(IndexRow.from_mapping(0, values))
        except DataContractError as exc:
            unresolved.append(str(exc))
    if unresolved:
        raise DataContractError(
            f"{len(unresolved)} shards do not resolve beneath the root {root_path}: {unresolved[:3]}"
        )

    train_latent = [v for v in latent_values if split_of[v["sample_id"]] == "train"]
    test_latent = [v for v in latent_values if split_of[v["sample_id"]] == "test"]
    test_raw_values = [raw_by_shifted[row.sample_id] for row in test_raw]

    test_sources: dict[str, int] = dict(
        sorted(Counter(v["sample_id"].split("/")[0] for v in test_latent).items())
    )
    short_ids = set(short)
    stage1_sources: dict[str, int] = dict(
        sorted(
            Counter(
                v["sample_id"].split("/")[0] for v in test_latent if v["sample_id"] not in short_ids
            ).items()
        )
    )
    if latent_rows:
        for count, scope, by_dataset in (
            (RECIPE_SAMPLE_COUNTS[0], "stage 1", stage1_sources),
            (RECIPE_SAMPLE_COUNTS[1], "stages 2-7", test_sources),
        ):
            quota = -(-count // max(1, len(by_dataset)))
            thin = {name: n for name, n in by_dataset.items() if n < quota}
            if thin or not by_dataset:
                warnings.append(
                    f"{scope} of the released configs validate {count} cases ({quota} distinct test "
                    f"clips per dataset); these datasets have fewer: {thin or by_dataset}. Lower "
                    "validation.sample_count with --set (the launcher rounds it up to whole DP waves)"
                )

    output_path = Path(output).expanduser().resolve()
    if output_path.exists():
        raise DataContractError(f"output already exists: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    staging = Path(tempfile.mkdtemp(prefix=f".{output_path.name}.", dir=output_path.parent))
    try:
        files: dict[str, str] = {
            "raw-test-index.jsonl.gz": write_index_jsonl_gz(
                staging / "raw-test-index.jsonl.gz",
                test_raw_values,
            )
        }
        plan = test_raw_values
        (staging / "inference-plan.json").write_text(
            json.dumps(plan, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        files["inference-plan.json"] = _file_digest(staging / "inference-plan.json")

        overrides: dict[str, Any] | None = None
        if latent_rows:
            files["train-index.jsonl.gz"] = write_index_jsonl_gz(
                staging / "train-index.jsonl.gz",
                train_latent,
            )
            files["test-index.jsonl.gz"] = write_index_jsonl_gz(
                staging / "test-index.jsonl.gz",
                test_latent,
            )
            shutil.copyfile(
                preencode_dir / "encoder-contract.json",
                staging / "encoder-contract.json",
            )
            (staging / "silence").mkdir()
            shutil.copyfile(preencode_dir / SILENCE_MEMBER, staging / SILENCE_MEMBER)
            files["encoder-contract.json"] = _file_digest(staging / "encoder-contract.json")
            files[SILENCE_MEMBER] = _file_digest(staging / SILENCE_MEMBER)
            overrides = {
                "data": {
                    "index_root": str(output_path),
                    "train_index": "train-index.jsonl.gz",
                    "test_index": "test-index.jsonl.gz",
                    "raw_test_index": "raw-test-index.jsonl.gz",
                    "encoder_contract_path": str(output_path / "encoder-contract.json"),
                    "silence_latents_path": str(output_path / SILENCE_MEMBER),
                    "preencode_version": format_version,
                    "transport": {"kind": "local", "root": str(root_path)},
                },
                "validation": {"balance_by_dataset": True},
            }
            (staging / "set-overrides.txt").write_text(
                "".join(f"--set {key}={value}\n" for key, value in _flatten(overrides)),
                encoding="utf-8",
            )
            files["set-overrides.txt"] = _file_digest(staging / "set-overrides.txt")

        report: dict[str, Any] = {
            "schema": SPLIT_SCHEMA,
            "inputs": {
                "raw_index": str(Path(raw_index).resolve()),
                "latent_index": str(Path(latent_index).resolve()) if latent_index else None,
            },
            "root": str(root_path),
            "placement": {"raw": raw_placement, "latent": latent_placement},
            "samples": {
                "train": len(raw_rows) - len(test_raw),
                "test": len(test_raw),
            },
            "latent": (
                {
                    "train": len(train_latent),
                    "test": len(test_latent),
                    "format_version": format_version,
                    "encoder_contract_digest": contract_digest,
                    "silence_digest": silence_digest,
                }
                if latent_rows
                else None
            ),
            "validation": (
                {
                    "test_clips_by_dataset": test_sources,
                    "stage1_eligible_by_dataset": stage1_sources,
                    "recipe_sample_counts": {"stage 1": RECIPE_SAMPLE_COUNTS[0], "stages 2-7": RECIPE_SAMPLE_COUNTS[1]},
                }
                if latent_rows
                else None
            ),
            "warnings": warnings,
            "files": files,
            "config_overrides": overrides,
        }
        (staging / "split-report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.rename(staging, output_path)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return report


__all__ = ["split_raw_latent"]