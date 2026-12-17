# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import copy
import dataclasses
import math
from collections.abc import Mapping
from contextlib import nullcontext
from typing import Any

H3_STAGE0P5_VALIDATION_LOSS_VERSION = "h3-stage0p5-validation-loss.v1"
H3_STAGE0P5_CAMERA_CONDITIONS = ("own", "static", "reversed")
H3_LATENT_FRAMES = 47


def camera_variant(batch: Any, kind: str) -> Any:

    if kind == "own":
        return batch
    if kind not in H3_STAGE0P5_CAMERA_CONDITIONS:
        raise ValueError(f"unknown camera condition {kind!r}")

    def changed(value: Any) -> Any:
        count = int(value.shape[0])
        if count % H3_LATENT_FRAMES:
            raise ValueError(f"camera path of {count} entries is not latent aligned")
        grouped = value.reshape(H3_LATENT_FRAMES, count // H3_LATENT_FRAMES, *value.shape[1:])
        grouped = grouped[:1].expand_as(grouped) if kind == "static" else grouped.flip(0)
        return grouped.reshape(value.shape).contiguous()

    views, K = changed(batch.camera_viewmats), changed(batch.camera_K)
    if dataclasses.is_dataclass(batch):
        return dataclasses.replace(batch, camera_viewmats=views, camera_K=K)
    clone = copy.copy(batch)
    clone.camera_viewmats, clone.camera_K = views, K
    return clone


def stage0p5_validation_report(runtime: Any, step: int) -> Mapping[str, Any]:
    settings = runtime.config["validation"]["stage0p5_loss"]
    report: dict[str, Any] = {"loss": stage0p5_validation_loss(runtime)}
    if not settings.get("skip_generation", False):
        report["generation"] = runtime._validation_generation(step)
    return report


def _open_cases(runtime: Any) -> tuple[list[tuple[Any, int]], str]:
    from sparkstreamer.training import BatchIdentity

    from .runtime import _collective_call, _load_h3_validation_plan, _reader, _validation_schedule

    sample_count, num_waves = _validation_schedule(runtime.config["validation"], runtime.topology)
    frozen_plan, _path, _key, _digest = _load_h3_validation_plan(
        runtime.config, dist=runtime.dist, topology=runtime.topology, sample_count=sample_count
    )

    def open_stream() -> Any:
        opened = _reader(
            runtime.config,
            runtime.topology,
            index_field="test_index",
            fixed_validation=True,
            fixed_validation_sample_count=sample_count,
            fixed_validation_sample_ids=(
                tuple(case.sample_id for case in frozen_plan) if frozen_plan is not None else None
            ),
        )
        if runtime.audio_visual:
            try:
                opened.bind_silence_latents(runtime.silence)
            except Exception:
                opened.close()
                raise
        return opened

    stream = _collective_call(
        open_stream, dist=runtime.dist, topology=runtime.topology, label="stage0p5 validation reader setup"
    )
    batches = []
    try:
        if hasattr(stream, "prepare"):
            stream.prepare(runtime.dist)
        for _ in range(num_waves):
            batch = runtime._next_batch_collective(stream)
            seed = int(batch.validation_noise_seed)
            runtime.assert_sp_peer_identity(
                BatchIdentity(
                    (batch.sample_id,), (batch.start_frame,), (seed,), runtime._weights_id, batch.plan_fingerprint
                )
            )
            batches.append((batch, seed))
    finally:
        stream.close()
    return batches, "frozen_plan" if frozen_plan is not None else "reader_selection"


def _finite(value: Any) -> float | None:
    number = float(value.double().item())
    return number if math.isfinite(number) else None


def stage0p5_validation_loss(runtime: Any) -> dict[str, Any]:
    from .distributed import get_sp_rank

    torch = runtime.torch
    settings = runtime.config["validation"]["stage0p5_loss"]
    levels = [float(s) for s in settings["noise_levels"]]
    audio_levels = (
        [float(s) for s in settings["audio_noise_levels"]] if "audio_noise_levels" in settings else None
    )
    conditions = [str(c) for c in settings.get("audio_conditions", [runtime.audio_condition])]
    cameras = [str(c) for c in settings.get("camera_conditions", ["own"])]
    fused_prope = not bool(settings.get("disable_prope", False))
    batches, selection = _open_cases(runtime)

    records: list[dict[str, Any]] = []
    passes = []
    was_training = runtime.model.training
    runtime.model.eval()
    try:
        for name in map(str, settings.get("passes", runtime.config["validation"]["passes"])):
            if name == "ema" and runtime.ema is None:
                continue
            passes.append(name)
            context = runtime.ema.swapped_into(runtime.model) if name == "ema" else nullcontext()
            with context, torch.no_grad():
                for wave, (batch, seed) in enumerate(batches):
                    has_audio = getattr(batch, "audio_latents", None) is not None
                    present = bool(getattr(batch, "audio_present", False)) if has_audio else False
                    for condition in conditions:
                        scored_audio = condition == "data" and has_audio
                        video, audio = [], []
                        for index, level in enumerate(levels):
                            parts = runtime.core.forward_losses(
                                batch,
                                noise_seed=seed,
                                audio_loss_weight=1.0 if scored_audio else 0.0,
                                audio_condition=condition,
                                noise_level=level,
                                audio_noise_level=None if audio_levels is None else audio_levels[index],
                                fused_prope=fused_prope,
                            )
                            video.append(_finite(parts.video))
                            if scored_audio:
                                audio.append(_finite(parts.audio))
                        records.append(
                            {
                                "pass": name,
                                "condition": condition,
                                "camera": "own",
                                "sample_id": str(batch.sample_id),
                                "noise_seed": seed,
                                "wave": wave,
                                "audio_present": present,
                                "video": video,
                                "audio": audio if scored_audio and present else None,
                            }
                        )
                    for camera in cameras:
                        if camera == "own":
                            continue
                        moved = camera_variant(batch, camera)
                        video = [
                            _finite(
                                runtime.core.forward_losses(
                                    moved,
                                    noise_seed=seed,
                                    audio_loss_weight=0.0,
                                    audio_condition=conditions[0],
                                    noise_level=level,
                                    audio_noise_level=None if audio_levels is None else audio_levels[index],
                                    fused_prope=fused_prope,
                                ).video
                            )
                            for index, level in enumerate(levels)
                        ]
                        records.append(
                            {
                                "pass": name,
                                "condition": conditions[0],
                                "camera": camera,
                                "sample_id": str(batch.sample_id),
                                "noise_seed": seed,
                                "wave": wave,
                                "audio_present": present,
                                "video": video,
                                "audio": None,
                            }
                        )
    finally:
        runtime.model.train(was_training)

    local = records if get_sp_rank() == 0 else []
    if runtime.dist.is_initialized():
        gathered: list[Any] = [None] * runtime.dist.get_world_size()
        runtime.dist.all_gather_object(gathered, local)
        local = [item for part in gathered for item in part]
    local.sort(
        key=lambda item: (item["pass"], item["condition"], item["camera"], item["sample_id"], item["noise_seed"])
    )

    def mean(values: list[float | None]) -> float | None:
        kept = [value for value in values if value is not None]
        return sum(kept) / len(kept) if kept else None

    report: dict[str, Any] = {
        "version": H3_STAGE0P5_VALIDATION_LOSS_VERSION,
        "noise_levels": levels,
        "audio_noise_levels": audio_levels,
        "audio_conditions": conditions,
        "camera_conditions": cameras,
        "fused_prope": fused_prope,
        "selection": selection,
        "cases": len({(r["sample_id"], r["noise_seed"]) for r in local}),
        "sample_ids": sorted({r["sample_id"] for r in local}),
        "nonfinite": sum(
            value is None for r in local for value in (*r["video"], *(r["audio"] or ()))
        ),
    }
    if runtime.ema is not None:
        report["ema_residual"] = float(runtime.ema.decay) ** int(runtime.ema.num_updates)
    for name in passes:
        entry: dict[str, Any] = {}
        for condition in conditions:
            rows = [r for r in local if r["pass"] == name and r["condition"] == condition and r["camera"] == "own"]
            video = [mean([r["video"][k] for r in rows]) for k in range(len(levels))]
            item: dict[str, Any] = {"video_by_noise_level": dict(zip(map(str, levels), video))}
            with_audio = [r for r in rows if r["audio"] is not None]
            if with_audio:
                audio = [mean([r["audio"][k] for r in with_audio]) for k in range(len(levels))]
                key = "audio_by_audio_noise_level" if audio_levels is not None else "audio_by_video_noise_level"
                item[key] = dict(zip(map(str, audio_levels or levels), audio))
                item["cases_with_audio"] = len(with_audio)
            entry[condition] = item
        if {"data", "silence"} <= set(conditions):
            pairs = {
                str(level): (
                    entry["data"]["video_by_noise_level"][str(level)],
                    entry["silence"]["video_by_noise_level"][str(level)],
                )
                for level in levels
            }
            entry["video_data_minus_silence"] = {
                key: None if None in pair else pair[0] - pair[1] for key, pair in pairs.items()
            }
        if len(cameras) > 1:
            entry["camera"] = _camera_entry(local, name, conditions[0], cameras, levels)
        report[name] = entry
    report["per_case"] = local
    return report


def _camera_entry(
    local: list[dict[str, Any]], name: str, condition: str, cameras: list[str], levels: list[float]
) -> dict[str, Any]:

    def by_case(camera: str) -> dict[tuple[str, int], list[float | None]]:
        return {
            (r["sample_id"], r["noise_seed"]): r["video"]
            for r in local
            if r["pass"] == name and r["condition"] == condition and r["camera"] == camera
        }

    own = by_case("own")
    entry: dict[str, Any] = {"condition": condition}
    for camera in cameras:
        if camera == "own":
            continue
        moved = by_case(camera)
        item: dict[str, Any] = {"video_by_noise_level": {}, "video_minus_own": {}, "relative": {}}
        for k, level in enumerate(levels):
            pairs = [
                (moved[key][k], own[key][k])
                for key in moved
                if key in own and moved[key][k] is not None and own[key][k] is not None
            ]
            if not pairs:
                continue
            mean_moved = sum(x for x, _ in pairs) / len(pairs)
            mean_own = sum(y for _, y in pairs) / len(pairs)
            item["video_by_noise_level"][str(level)] = mean_moved
            item["video_minus_own"][str(level)] = mean_moved - mean_own
            item["relative"][str(level)] = mean_moved / mean_own - 1.0 if mean_own else None
        entry[camera] = item
    return entry


__all__ = [
    "H3_STAGE0P5_CAMERA_CONDITIONS",
    "H3_STAGE0P5_VALIDATION_LOSS_VERSION",
    "camera_variant",
    "stage0p5_validation_loss",
    "stage0p5_validation_report",
]
