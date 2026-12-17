# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import product
from typing import Any

from .eval_sampler import (
    H3_CHUNK_EULER,
    H3_CHUNK_EULER_MAX_STEPS,
    check_history,
    parse_eval_sampler,
    parse_histories,
    SparkARChunkEuler,
)

WEIGHT_SOURCES = ("live", "ema")
QAT_MODES = ("auto", "off", "on")
SGF_STEPS = 4
KINDS = ("flow_matching", "causal_cd", "sgf")


@dataclass(frozen=True)
class EvalRun:

    weights: str
    history: str
    steps: int
    qat: bool = False
    seed_offset: int = 0

    @property
    def name(self) -> str:
        name = f"{self.weights}-{self.history}-{self.steps}step" + ("-qat" if self.qat else "")
        return name + (f"-seed{self.seed_offset:+d}" if self.seed_offset else "")


@dataclass(frozen=True)
class CheckpointEvalPlan:
    kind: str
    load_stage: str
    sampler: str
    runs: tuple[EvalRun, ...]
    qat_modes: tuple[str, ...] = ("auto",)

    @property
    def weights(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(run.weights for run in self.runs))

    def runs_for(self, weights: str) -> tuple[EvalRun, ...]:
        return tuple(run for run in self.runs if run.weights == weights)


def _unique(values: Sequence[str], what: str) -> tuple[str, ...]:
    values = tuple(values)
    if not values:
        raise ValueError(f"{what}: give at least one")
    if len(set(values)) != len(values):
        raise ValueError(f"{what}: {list(values)} lists a value twice")
    return values


def checkpoint_kind(config: Mapping[str, Any]) -> str:
    train = config.get("train") or {}
    validation = config.get("validation") or {}
    if train.get("audio_layout", "prefix") != "chunk_causal" or validation.get("generate_audio") is not True:
        raise ValueError(
            "AV-curriculum checkpoint sampling needs a chunk-causal AV config (train.audio_layout: chunk_causal, "
            "validation.generate_audio: true)"
        )
    stage = str(train.get("stage"))
    if stage == "stage2":
        if "crossdistill" in train:
            raise ValueError("CrossDistill Stage2 samples with its relay; this sampler covers native SGF only")
        return "sgf"
    if stage == "stage1" and train.get("stage1_attention", "mask") == "segmented":
        objective = train.get("objective")
        if objective == "causal_cd":
            return "causal_cd"
        if objective == "flow_matching":
            return "flow_matching"
        raise ValueError(f"stage-1 objective {objective!r} is not a AV-curriculum stage (flow_matching or causal_cd)")
    raise ValueError(f"train.stage {stage!r} is not a AV-curriculum stage 2-7 config")


def checkpoint_eval_plan(
    config: Mapping[str, Any],
    *,
    weights: Sequence[str] = ("live",),
    histories: Sequence[str] | None = None,
    steps: int | None = None,
    qat: Sequence[str] = ("auto",),
    seed_offset: int = 0,
) -> CheckpointEvalPlan:
    if isinstance(seed_offset, bool) or not isinstance(seed_offset, int):
        raise ValueError("--noise-seed-offset must be an integer")
    kind = checkpoint_kind(config)
    qat_modes = _unique(qat, "--qat")
    for mode in qat_modes:
        if mode not in QAT_MODES:
            raise ValueError(f"--qat must be among {list(QAT_MODES)}, got {mode!r}")
    if "auto" in qat_modes and len(qat_modes) > 1:
        raise ValueError("--qat auto follows each checkpoint; give it alone, or list off / on")
    if "on" in qat_modes and kind == "causal_cd":
        raise ValueError("--qat on: stage 4 (causal CD) is never trained with QAT (train.qat does not support it)")
    weights = _unique(weights, "--weights")
    for source in weights:
        if source not in WEIGHT_SOURCES:
            raise ValueError(f"--weights must be among {list(WEIGHT_SOURCES)}, got {source!r}")
    histories = parse_histories(config) if histories is None else _unique(histories, "--history")
    for mode in histories:
        check_history(mode)
    if steps is not None and (isinstance(steps, bool) or not isinstance(steps, int)):
        raise ValueError("--steps must be an integer")
    if kind == "flow_matching":
        sampler = parse_eval_sampler(config, "validation")
        if not isinstance(sampler, SparkARChunkEuler):
            raise ValueError(f"a multi-step stage config must declare validation.eval_sampler {H3_CHUNK_EULER}")
        steps = sampler.num_steps if steps is None else steps
        if not 2 <= steps <= H3_CHUNK_EULER_MAX_STEPS:
            raise ValueError(f"--steps of a multi-step stage must be in [2,{H3_CHUNK_EULER_MAX_STEPS}]")
        sampler_name = H3_CHUNK_EULER
    else:
        if steps not in (None, SGF_STEPS):
            stage = "stage 4 (causal CD)" if kind == "causal_cd" else "stages 5/6 (SGF)"
            raise ValueError(
                f"{stage} samples with the four-step SGF sampler it was trained for; --steps must be 4"
            )
        steps = SGF_STEPS
        sampler_name = "sgf"
    runs = tuple(EvalRun(source, mode, steps, seed_offset=seed_offset) for source, mode in product(weights, histories))
    return CheckpointEvalPlan(
        kind=kind,
        load_stage="stage2" if kind == "sgf" else "stage1",
        sampler=sampler_name,
        runs=runs,
        qat_modes=qat_modes,
    )


def checkpoint_runs(plan: CheckpointEvalPlan, trained_with_qat: bool) -> tuple[tuple[EvalRun, ...], bool]:
    flags = []
    dropped = False
    for mode in plan.qat_modes:
        flag = trained_with_qat if mode == "auto" else mode == "on"
        if flag and not trained_with_qat:
            dropped = True
            continue
        flags.append(flag)
    runs = tuple(replace(run, qat=qat) for run in plan.runs for qat in flags)
    return runs, dropped


def generation_settings(plan: CheckpointEvalPlan, run: EvalRun) -> Any:
    from .eval_sampler import SparkARGenerationSettings

    metadata: dict[str, Any] = {}
    sampler = None
    if plan.sampler == H3_CHUNK_EULER:
        sampler = SparkARChunkEuler(run.steps)
        metadata = {
            "sample_solver": H3_CHUNK_EULER,
            "num_inference_steps": run.steps,
            "eval_sampler": sampler.details(),
        }
    if run.history != "self":
        metadata["diag_history"] = run.history
    return SparkARGenerationSettings(run.steps, metadata, sampler, run.history)


def checkpoint_step(path: Any) -> int:
    name = str(path).rstrip("/").rsplit("/", 1)[-1]
    prefix, _, digits = name.rpartition("_")
    if prefix != "checkpoint_model" or not digits.isdigit():
        raise ValueError(f"not a checkpoint_model_<step> directory: {path}")
    return int(digits)


__all__ = [
    "CheckpointEvalPlan",
    "EvalRun",
    "KINDS",
    "QAT_MODES",
    "SGF_STEPS",
    "WEIGHT_SOURCES",
    "checkpoint_eval_plan",
    "checkpoint_kind",
    "checkpoint_runs",
    "checkpoint_step",
    "generation_settings",
]
