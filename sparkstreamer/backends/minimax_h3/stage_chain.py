# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

GPUS_PER_NODE = 8
SUPPORTED_GPUS_PER_NODE = (4, 8)
STAGE1 = "stage0p5-av"
CHAIN_A = (
    "causal-multi-dense-fm",
    "causal-multi-rola-d2-fm",
    "causal-few-rola-d2-cd",
    "causal-few-rola-d2-dmd-cd",
    "causal-few-rola-d2-dmd-cd-sgfplus",
    "causal-few-rola-d2-dmd-cd-sgfplus-extrap",
)
A_VARIANTS: dict[str, str] = {}
A_STAGES = (*CHAIN_A, *A_VARIANTS)
TRAIN_STAGES = (STAGE1, *A_STAGES)
A_HANDOFFS = {
    "causal-multi-dense-fm": {"student": STAGE1},
    "causal-multi-rola-d2-fm": {"student": "causal-multi-dense-fm"},
    "causal-few-rola-d2-cd": {"student": "causal-multi-rola-d2-fm", "cd_teacher": "causal-multi-dense-fm"},
    "causal-few-rola-d2-dmd-cd": {"student": "causal-few-rola-d2-cd", "teacher": STAGE1, "critic": STAGE1},
    "causal-few-rola-d2-dmd-cd-sgfplus": {"student": "causal-few-rola-d2-dmd-cd", "teacher": STAGE1, "critic": STAGE1},
    "causal-few-rola-d2-dmd-cd-sgfplus-extrap": {
        "student": "causal-few-rola-d2-dmd-cd-sgfplus", "teacher": STAGE1, "critic": STAGE1,
    },
}


def config_name(stage: str) -> str:

    if stage not in TRAIN_STAGES:
        raise ValueError(f"{stage!r} is not a AV-curriculum stage; expected one of {list(TRAIN_STAGES)}")
    return f"{stage}.yaml"


def a_handoff_overrides(stage: str, final_dir: Callable[[str], Path]) -> list[str]:

    return [
        f"checkpoint.initialization.{role}.path={json.dumps(str(final_dir(upstream)))}"
        for role, upstream in A_HANDOFFS.get(stage, {}).items()
    ]


def a_smoke_overrides(stage: str, run_root: Path, validation_root: Path) -> list[str]:

    name = f"smoke-{stage}"
    return [
        "train.max_steps=21",
        "checkpoint.save_steps=[20,21]",
        f"runtime.output_dir={json.dumps(str(run_root / name))}",
        f"runtime.validation_output_dir={json.dumps(str(validation_root / name))}",
    ]


def unresolved_placeholders(initialization: dict) -> list[str]:

    return [
        f"checkpoint.initialization.{role}.path={spec['path']}"
        for role, spec in initialization.items()
        if "<" in str(spec.get("path", "")) and "HANDOFF_STEP" in str(spec["path"])
    ]


def valid_world_sizes(
    *, sequence_parallel: int, micro_batch: int, global_batch: int, gpus_per_node: int, limit: int = 256
) -> list[int]:

    sizes = []
    for world in range(gpus_per_node, limit + 1, gpus_per_node):
        if world % sequence_parallel:
            continue
        per_update = world // sequence_parallel * micro_batch
        if global_batch % per_update == 0:
            sizes.append(world)
    return sizes


def scaled_overrides(
    *,
    stage: str,
    nodes: int,
    gpus_per_node: int,
    sequence_parallel: int,
    micro_batch: int,
    global_batch: int,
    sample_count: int,
    frozen_base_sharded: bool,
) -> list[str]:

    world = nodes * gpus_per_node
    if world % sequence_parallel:
        raise ValueError(
            f"{stage}: {world} GPUs are not divisible by its sequence-parallel size {sequence_parallel}"
        )
    per_update = world // sequence_parallel * micro_batch
    if global_batch % per_update:
        valid = valid_world_sizes(
            sequence_parallel=sequence_parallel, micro_batch=micro_batch, global_batch=global_batch,
            gpus_per_node=gpus_per_node,
        )
        raise ValueError(
            f"{stage}: {world} GPUs cannot keep the global batch {global_batch} "
            f"({world} / SP{sequence_parallel} x micro batch {micro_batch} = {per_update} samples per step does not "
            f"divide it); GPU counts that can: {valid}"
        )
    dp = world // sequence_parallel
    overrides = [
        f"distributed.world_size={world}",
        f"train.gradient_accumulation_steps={global_batch // per_update}",
    ]
    if sample_count % dp:
        overrides.append(f"validation.sample_count={-(-sample_count // dp) * dp}")
    if frozen_base_sharded:
        overrides.append(f"train.fsdp.frozen_base_shard_size={gpus_per_node}")
    return overrides
