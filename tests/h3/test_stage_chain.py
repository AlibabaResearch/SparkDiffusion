# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from sparkstreamer.backends.minimax_h3.stage_chain import (
    A_HANDOFFS,
    CHAIN_A,
    TRAIN_STAGES,
    a_handoff_overrides,
    a_smoke_overrides,
    config_name,
    scaled_overrides,
    unresolved_placeholders,
    valid_world_sizes,
)

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "sparkstreamer" / "configs"


def test_chain_a_is_the_seven_stage_curriculum() -> None:
    from sparkstreamer.backends.minimax_h3.stage_chain import A_STAGES, A_VARIANTS

    assert CHAIN_A == (
        "causal-multi-dense-fm",
        "causal-multi-rola-d2-fm",
        "causal-few-rola-d2-cd",
        "causal-few-rola-d2-dmd-cd",
        "causal-few-rola-d2-dmd-cd-sgfplus",
        "causal-few-rola-d2-dmd-cd-sgfplus-extrap",
    )
    assert A_VARIANTS == {} and A_STAGES == CHAIN_A


def test_each_stage_has_one_config() -> None:
    assert [config_name(stage) for stage in TRAIN_STAGES] == [f"{stage}.yaml" for stage in TRAIN_STAGES]
    for stage in TRAIN_STAGES:
        assert (EXAMPLES / config_name(stage)).is_file(), stage
    assert sorted(path.name for path in EXAMPLES.glob("*.yaml") if not path.name.startswith(("infer-", "preencode-"))) == sorted(
        config_name(stage) for stage in TRAIN_STAGES
    )


def test_unknown_stage_is_rejected() -> None:
    with pytest.raises(ValueError, match="not a AV-curriculum stage"):
        config_name("stage2-av")


def test_handoffs_follow_the_scheme() -> None:
    final = lambda name: Path("/run") / name / "checkpoint_model_000007"
    stage1 = 'checkpoint.initialization.{}.path="/run/stage0p5-av/checkpoint_model_000007"'
    assert a_handoff_overrides("causal-multi-dense-fm", final) == [stage1.format("student")]
    assert a_handoff_overrides("causal-multi-rola-d2-fm", final) == [
        'checkpoint.initialization.student.path="/run/causal-multi-dense-fm/checkpoint_model_000007"'
    ]
    assert a_handoff_overrides("causal-few-rola-d2-cd", final) == [
        'checkpoint.initialization.student.path="/run/causal-multi-rola-d2-fm/checkpoint_model_000007"',
        'checkpoint.initialization.cd_teacher.path="/run/causal-multi-dense-fm/checkpoint_model_000007"',
    ]
    assert a_handoff_overrides("causal-few-rola-d2-dmd-cd", final) == [
        'checkpoint.initialization.student.path="/run/causal-few-rola-d2-cd/checkpoint_model_000007"',
        stage1.format("teacher"), stage1.format("critic"),
    ]
    assert a_handoff_overrides("causal-few-rola-d2-dmd-cd-sgfplus", final) == [
        'checkpoint.initialization.student.path="/run/causal-few-rola-d2-dmd-cd/checkpoint_model_000007"',
        stage1.format("teacher"), stage1.format("critic"),
    ]
    assert a_handoff_overrides("causal-few-rola-d2-dmd-cd-sgfplus-extrap", final) == [
        'checkpoint.initialization.student.path="/run/causal-few-rola-d2-dmd-cd-sgfplus/checkpoint_model_000007"',
        stage1.format("teacher"), stage1.format("critic"),
    ]


def test_smoke_shortens_without_anyflow() -> None:
    overrides = a_smoke_overrides("causal-few-rola-d2-cd", Path("/run"), Path("/val"))
    assert overrides[:2] == ["train.max_steps=21", "checkpoint.save_steps=[20,21]"]
    assert json.loads(overrides[2].split("=", 1)[1]) == "/run/smoke-causal-few-rola-d2-cd"
    assert not any("anyflow" in item for item in overrides)


def test_example_placeholders_match_the_handoff_roles(monkeypatch) -> None:
    from sparkstreamer.config import load_config

    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", "/shared/run")
    monkeypatch.setenv("SPARKSTREAMER_VALIDATION_ROOT", "/local/validation")

    for stage in CHAIN_A:
        config = load_config(EXAMPLES / config_name(stage)).mutable_copy()
        init = config["checkpoint"]["initialization"]
        if stage in A_HANDOFFS:
            left = unresolved_placeholders(init)
            assert [item.split(".")[2] for item in left] == [
                role for role in A_HANDOFFS[stage] if role in init
            ], stage
            assert set(A_HANDOFFS[stage]) <= set(init)
        else:
            assert unresolved_placeholders(init) == []


def test_launcher_python_has_no_hardcoded_three_node_world() -> None:
    text = (ROOT / "scripts/sparkstreamer/launch_av_training.sh").read_text()
    assert "--nnodes=3" not in text and "24 // " not in text
    assert re.search(r"all-a\|causal-multi-dense-fm", text)
    assert re.search(r"\|causal-few-rola-d2-dmd-cd-sgfplus\) ;;", text)
    assert re.search(r"\|causal-few-rola-d2-dmd-cd-sgfplus-extrap\) ;;", text)


def test_stages_5_and_6_train_mxfp8_qat_and_6_continues_from_5(monkeypatch) -> None:
    from sparkstreamer.backends.minimax_h3.qat import SparkARQATConfig
    from sparkstreamer.config import load_config

    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", "/shared/run")
    monkeypatch.setenv("SPARKSTREAMER_VALIDATION_ROOT", "/local/validation")
    expected = SparkARQATConfig.from_mapping({"weight_format": "mxfp8", "activation_format": "mxfp8"})
    for stage in ("causal-few-rola-d2-dmd-cd", "causal-few-rola-d2-dmd-cd-sgfplus"):
        config = load_config(EXAMPLES / config_name(stage)).mutable_copy()
        qat = SparkARQATConfig.from_mapping(config["train"]["qat"])
        assert qat == expected and qat.weight_granularity == "block32" and qat.overrides == ()
        assert "length_extrapolation" not in config["train"]
    student = load_config(EXAMPLES / config_name("causal-few-rola-d2-dmd-cd-sgfplus")).mutable_copy()[
        "checkpoint"
    ]["initialization"]["student"]
    assert student["stage"] == "stage2" and student["weight_source"] == "live"
    assert "/causal-few-rola-d2-dmd-cd/checkpoint_model_<STAGE5_HANDOFF_STEP>" in student["path"]
    assert "stage1_attention" not in student


def test_launcher_length_extrap_switch_is_stage_5_6_only() -> None:
    text = (ROOT / "scripts/sparkstreamer/launch_av_training.sh").read_text()
    assert "LENGTH_EXTRAP_STAGES = ('causal-few-rola-d2-dmd-cd', 'causal-few-rola-d2-dmd-cd-sgfplus')" in text
    default = re.search(r"LENGTH_EXTRAP_DEFAULT = '(.+)'", text).group(1)
    from sparkstreamer.backends.minimax_h3.length_extrapolation import LengthExtrapolation

    parsed = LengthExtrapolation.from_mapping(json.loads(default))
    assert parsed.lengths == (50, 75, 100, 145) and parsed.score_stride == 45


def _flat(tree, prefix=()):
    if isinstance(tree, dict):
        out = {}
        for key, value in tree.items():
            out.update(_flat(value, (*prefix, key)))
        return out
    return {".".join(prefix): tree}


def test_stage_7_is_stage_6_with_mixed_lengths(monkeypatch) -> None:
    from sparkstreamer.backends.minimax_h3.length_extrapolation import LengthExtrapolation
    from sparkstreamer.config import load_config

    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", "/shared/run")
    monkeypatch.setenv("SPARKSTREAMER_VALIDATION_ROOT", "/local/validation")
    six = load_config(EXAMPLES / config_name("causal-few-rola-d2-dmd-cd-sgfplus")).mutable_copy()
    seven = load_config(EXAMPLES / config_name("causal-few-rola-d2-dmd-cd-sgfplus-extrap")).mutable_copy()
    a, b = _flat(six), _flat(seven)
    changed = {key for key in a.keys() | b.keys() if a.get(key, "<absent>") != b.get(key, "<absent>")}
    expected = {
        "name", "train.max_steps", "checkpoint.ema.device", "checkpoint.initialization.student.path",
        "runtime.output_dir", "runtime.validation_output_dir",
        *(f"train.length_extrapolation.{key}" for key in ("enabled", "lengths", "probs", "seed", "score_stride")),
    }
    expected |= {"checkpoint.save_every_steps", "checkpoint.save_steps", "validation.validate_every_steps"}
    assert changed == expected
    train, ckpt = seven["train"], seven["checkpoint"]
    assert seven["name"] == six["name"] + "-extrap"
    assert train["max_steps"] == 600 and ckpt["ema"]["device"] == "cpu"
    extrap = LengthExtrapolation.from_mapping(train["length_extrapolation"])
    launcher = re.search(r"LENGTH_EXTRAP_DEFAULT = '(.+)'", (ROOT / "scripts/sparkstreamer/launch_av_training.sh").read_text())
    assert extrap == LengthExtrapolation.from_mapping(json.loads(launcher.group(1)))
    assert extrap.lengths == (50, 75, 100, 145) and extrap.score_stride == 45 and extrap.seed == 0
    student = ckpt["initialization"]["student"]
    assert student["stage"] == "stage2" and student["weight_source"] == "live"
    assert student["path"] == "/shared/run/causal-few-rola-d2-dmd-cd-sgfplus/checkpoint_model_<STAGE6_HANDOFF_STEP>"
    every = ckpt["save_every_steps"]
    assert 600 in ckpt["save_steps"] or 600 % every == 0
    assert seven["runtime"]["output_dir"] == "/shared/run/causal-few-rola-d2-dmd-cd-sgfplus-extrap"


def _scale(nodes, gpus=8, sp=4, global_batch=48, sample_count=48, sharded=True):
    return scaled_overrides(
        stage="s", nodes=nodes, gpus_per_node=gpus, sequence_parallel=sp, micro_batch=1,
        global_batch=global_batch, sample_count=sample_count, frozen_base_sharded=sharded,
    )


@pytest.mark.parametrize(("nodes", "gpus", "accumulation"), [(1, 8, 24), (2, 8, 12), (3, 8, 8), (4, 8, 6), (6, 8, 4), (2, 4, 24)])
def test_scaled_overrides_keep_the_global_batch(nodes, gpus, accumulation):
    overrides = _scale(nodes, gpus)
    assert f"distributed.world_size={nodes * gpus}" in overrides
    assert f"train.gradient_accumulation_steps={accumulation}" in overrides
    assert f"train.fsdp.frozen_base_shard_size={gpus}" in overrides
    assert (nodes * gpus // 4) * accumulation == 48


def test_scaled_overrides_refuse_an_indivisible_count_and_list_valid_ones():
    with pytest.raises(ValueError, match=r"40 GPUs cannot keep the global batch 96.*\[8, 16, 24, 32, 48, 64, 96, 192\]"):
        _scale(5, sp=2, global_batch=96, sharded=False)
    with pytest.raises(ValueError, match="not divisible"):
        _scale(1, gpus=4, sp=8)


def test_scaled_overrides_round_validation_up_to_whole_waves_and_skip_unsharded_stages():
    overrides = _scale(3, sp=2, global_batch=48, sample_count=12, sharded=False)
    assert not any(o.startswith(("validation.", "train.fsdp.")) for o in overrides)
    assert "validation.sample_count=16" in _scale(4, sp=2, global_batch=48, sample_count=12, sharded=False)


def test_valid_world_sizes():
    assert valid_world_sizes(sequence_parallel=4, micro_batch=1, global_batch=48, gpus_per_node=8) == [8, 16, 24, 32, 48, 64, 96, 192]
    assert valid_world_sizes(sequence_parallel=2, micro_batch=1, global_batch=48, gpus_per_node=4)[:4] == [4, 8, 12, 16]
