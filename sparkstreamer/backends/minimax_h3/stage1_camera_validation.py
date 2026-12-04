# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import copy
import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

from .stage0p5_validation import H3_LATENT_FRAMES, camera_variant

H3_STAGE1_CAMERA_CONDITIONS = ("own", "static", "reversed", "stop")
H3_STAGE1_VIDEO_BLOCKS = 9
H3_CHUNK_LATENTS = 5


def parse_loss_camera(validation: Mapping[str, Any]) -> tuple[tuple[str, ...], tuple[int, ...]]:

    conditions = validation.get("loss_camera_conditions", ["own"])
    if (
        not isinstance(conditions, Sequence)
        or isinstance(conditions, str)
        or not conditions
        or any(not isinstance(c, str) or c not in H3_STAGE1_CAMERA_CONDITIONS for c in conditions)
        or len(set(conditions)) != len(conditions)
    ):
        raise ValueError(
            f"validation.loss_camera_conditions must be distinct values of {list(H3_STAGE1_CAMERA_CONDITIONS)}"
        )
    if "own" not in conditions:
        raise ValueError("validation.loss_camera_conditions must include own (the deltas are against it)")
    chunks = validation.get("loss_camera_chunks")
    if "stop" in conditions:
        if chunks is None:
            raise ValueError("validation.loss_camera_conditions: stop needs validation.loss_camera_chunks")
    elif chunks is not None:
        raise ValueError("validation.loss_camera_chunks is only used with loss_camera_conditions: stop")
    if chunks is None:
        return tuple(conditions), ()
    if (
        not isinstance(chunks, Sequence)
        or isinstance(chunks, str)
        or not chunks
        or any(isinstance(k, bool) or not isinstance(k, int) or not 1 <= k < H3_STAGE1_VIDEO_BLOCKS for k in chunks)
        or len(set(chunks)) != len(chunks)
    ):
        raise ValueError(
            f"validation.loss_camera_chunks must be distinct integers in [1,{H3_STAGE1_VIDEO_BLOCKS - 1}]"
        )
    return tuple(conditions), tuple(int(k) for k in chunks)


def camera_stop_variant(batch: Any, chunk: int) -> Any:

    if not 1 <= chunk < H3_STAGE1_VIDEO_BLOCKS:
        raise ValueError(f"stop chunk must lie in [1,{H3_STAGE1_VIDEO_BLOCKS - 1}], got {chunk}")
    first = H3_CHUNK_LATENTS * chunk

    def changed(value: Any) -> Any:
        count = int(value.shape[0])
        if count % H3_LATENT_FRAMES:
            raise ValueError(f"camera path of {count} entries is not latent aligned")
        grouped = value.reshape(H3_LATENT_FRAMES, count // H3_LATENT_FRAMES, *value.shape[1:]).clone()
        grouped[first:] = grouped[first - 1 : first]
        return grouped.reshape(value.shape).contiguous()

    views, K = changed(batch.camera_viewmats), changed(batch.camera_K)
    if dataclasses.is_dataclass(batch):
        return dataclasses.replace(batch, camera_viewmats=views, camera_K=K)
    clone = copy.copy(batch)
    clone.camera_viewmats, clone.camera_K = views, K
    return clone


def camera_counterfactual(batch: Any, condition: str, chunk: int | None = None) -> Any:
    if condition == "stop":
        return camera_stop_variant(batch, int(chunk))
    return camera_variant(batch, condition)


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def camera_delta_report(
    cases: Sequence[Mapping[str, Any]], levels: Sequence[float], conditions: Sequence[str], chunks: Sequence[int]
) -> dict[str, Any]:

    names = [str(level) for level in levels]
    n_levels = len(names)
    report: dict[str, Any] = {"conditions": list(conditions), "cases": len(cases)}
    def column(rows: Sequence[Sequence[Sequence[float]]], li: int, block: int) -> list[float]:
        return [row[li][block] for row in rows]

    own = [case["video_block_raw_mse"] for case in cases]
    audio_cases = [case for case in cases if case.get("audio_present")]
    for condition in conditions:
        if condition == "own":
            continue
        if condition == "stop":
            per_chunk: dict[str, Any] = {}
            for k in chunks:
                cond = [case["camera"]["stop"][str(k)]["video_block_raw_mse"] for case in cases]
                by_level = {
                    names[li]: _mean([c[li] for c in cond]) / _mean(column(own, li, k)) - 1.0 for li in range(n_levels)
                }
                case_delta = [
                    _mean(c) / _mean([o[li][k] for li in range(n_levels)]) - 1.0 for c, o in zip(cond, own)
                ]
                entry: dict[str, Any] = {
                    "delta": _mean(list(by_level.values())),
                    "by_noise_level": by_level,
                    "cases_positive": sum(1 for d in case_delta if d > 0),
                    "cases": len(cases),
                    "delta_by_case": case_delta,
                }
                if audio_cases:
                    entry["audio_delta"] = _mean(
                        [
                            _mean(case["camera"]["stop"][str(k)]["audio_raw_mse"]) / _mean(case["audio_raw_mse"]) - 1.0
                            for case in audio_cases
                        ]
                    )
                per_chunk[str(k)] = entry
            report["stop"] = {"by_chunk": per_chunk}
            continue
        cond = [case["camera"][condition]["video_block_raw_mse"] for case in cases]
        blocks = len(own[0][0])
        by_level_block = {
            names[li]: [_mean(column(cond, li, b)) / _mean(column(own, li, b)) - 1.0 for b in range(blocks)]
            for li in range(n_levels)
        }
        by_block = [_mean([by_level_block[name][b] for name in names]) for b in range(blocks)]
        positive = [
            sum(
                1
                for c, o in zip(cond, own)
                if _mean([c[li][b] for li in range(n_levels)]) > _mean([o[li][b] for li in range(n_levels)])
            )
            for b in range(blocks)
        ]
        entry = {
            "by_block": by_block,
            "by_noise_level": by_level_block,
            "cases_positive_by_block": positive,
            "cases": len(cases),
            "video_total": _mean([_mean([_mean(c[li]) for li in range(n_levels)]) for c in cond])
            / _mean([_mean([_mean(o[li]) for li in range(n_levels)]) for o in own])
            - 1.0,
        }
        if audio_cases:
            entry["audio_delta"] = _mean(
                [
                    _mean(case["camera"][condition]["audio_raw_mse"]) / _mean(case["audio_raw_mse"]) - 1.0
                    for case in audio_cases
                ]
            )
        report[condition] = entry
    return report


__all__ = [
    "H3_STAGE1_CAMERA_CONDITIONS",
    "camera_counterfactual",
    "camera_delta_report",
    "camera_stop_variant",
    "parse_loss_camera",
]
