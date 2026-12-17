# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0

import copy
from pathlib import Path

import pytest

from sparkstreamer.backends.minimax_h3.config import validate_h3_config
from sparkstreamer.backends.minimax_h3.runtime import _checkpoint_contract
from sparkstreamer.config import load_config
from sparkstreamer.errors import ConfigurationError

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "sparkstreamer" / "configs"
BASE = "causal-few-rola-d2-dmd-cd.yaml"


@pytest.fixture(autouse=True)
def _run_roots(monkeypatch):
    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", "/shared/run")
    monkeypatch.setenv("SPARKSTREAMER_VALIDATION_ROOT", "/local/validation")


def config(name=BASE):
    return load_config(EXAMPLES / name).mutable_copy()


def four_gpu():
    c = config(BASE)
    c["distributed"]["world_size"] = 4
    c["train"]["gradient_accumulation_steps"] = 1
    c["train"]["global_batch_size"] = 1
    c["train"]["fsdp"].update(
        execution_profile="training_cpu_state_v1",
        prefetch=False,
        frozen_base_shard_size=4,
        cpu_offload_roles=["teacher"],
        activation_input_offload_blocks=50,
        activation_input_pin_memory=True,
    )
    c["train"]["optimizer"]["state_device"] = "cpu"
    c["train"]["critic_optimizer"]["state_device"] = "cpu"
    c["checkpoint"]["ema"]["device"] = "cpu"
    return c


def contract(c):
    return _checkpoint_contract(config=c, encoder_profile={}, silence_profile={}, base_model={})


def test_four_gpu_stage2_cpu_placement_validates():
    assert validate_h3_config(four_gpu()).stage == "stage2"


def test_four_gpu_stage2_contract_records_the_placement():
    extras = contract(four_gpu()).extras
    assert extras["execution_profile"] == "training_cpu_state_v1"
    assert extras["ema_storage_device"] == "cpu"
    fsdp = extras["training_profile"]["fsdp"]
    assert fsdp["cpu_offload_roles"] == ["teacher"] and fsdp["frozen_base_shard_size"] == 4
    assert extras["activation_input_storage"] == "cpu_pinned_checkpoint_input"


@pytest.mark.parametrize(
    "path,value",
    [
        ("train.fsdp.cpu_offload_roles", ["critic"]),
        ("train.fsdp.cpu_offload_roles", ["student"]),
        ("train.fsdp.cpu_offload_roles", ["teacher", "teacher"]),
        ("train.fsdp.cpu_offload_roles", "teacher"),
        ("train.fsdp.cpu_offload", True),
        ("train.fsdp.frozen_base_shard_size", 2),
        ("train.fsdp.prefetch", True),
        ("train.critic_optimizer.state_device", "cuda"),
        ("train.optimizer.state_device", "cuda"),
        ("checkpoint.ema.device", "cuda"),
        ("train.global_batch_size", 2),
        ("distributed.world_size", 8),
        ("train.fsdp.activation_input_offload_blocks", 51),
        ("train.fsdp.activation_input_offload_blocks", True),
    ],
)
def test_four_gpu_stage2_rejects_other_placements(path, value):
    c = four_gpu()
    target = c
    for key in path.split(".")[:-1]:
        target = target[key]
    target[path.split(".")[-1]] = value
    with pytest.raises(ConfigurationError):
        validate_h3_config(c)


def test_released_stage2_may_offload_roles_placement_only():
    c = config(BASE)
    before = contract(c)
    c["train"]["fsdp"]["cpu_offload_roles"] = ["teacher"]
    validate_h3_config(c)
    assert contract(c) == before


def test_released_stage2_contract_is_unchanged_by_explicit_defaults():
    c = config(BASE)
    before = contract(c)
    explicit = copy.deepcopy(c)
    explicit["train"]["fsdp"]["cpu_offload_roles"] = []
    assert contract(explicit) == before


def test_released_stage2_may_offload_block_inputs_placement_only():
    c = config(BASE)
    before = contract(c)
    c["train"]["fsdp"]["activation_input_offload_blocks"] = 50
    validate_h3_config(c)
    assert contract(c) == before


def test_four_gpu_stage2_may_accumulate():
    c = four_gpu()
    c["train"].update(gradient_accumulation_steps=2, global_batch_size=2)
    validate_h3_config(c)
