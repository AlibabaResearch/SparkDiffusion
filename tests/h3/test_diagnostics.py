# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import copy
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")

from sparkstreamer.backends.minimax_h3.config import validate_h3_config
from sparkstreamer.backends.minimax_h3.diagnostics import (
    SparkARDiagnosticsConfig,
    SparkARStepDiagnostics,
    compare_fingerprints,
    frozen_checksum,
    gradient_group_stats,
    group_fingerprint,
    parameter_group,
    proc_status_kib,
    tensor_checksum,
)
from sparkstreamer.backends.minimax_h3.runtime import _checkpoint_contract
from sparkstreamer.errors import ConfigurationError

from .test_stage1_av import _example

CD_EXAMPLE = "causal-few-rola-d2-cd.yaml"
FM_EXAMPLE = "causal-multi-rola-d2-fm.yaml"

KEYS = {
    "base_model.model.transformer_blocks.0.attn.to_q.lora_A.weight": "lora_A",
    "base_model.model.transformer_blocks.0.attn.to_q.lora_B.weight": "lora_B",
    "base_model.model.transformer_blocks.3.attn.rola.proj_q.weight": "rola_proj_q",
    "base_model.model.transformer_blocks.3.attn.rola.proj_k.weight": "rola_proj_k",
    "base_model.model.transformer_blocks.3.attn.rola.gate_proj.weight": "rola_gate_proj",
    "base_model.model.transformer_blocks.3.attn.rola.gate_bias": "rola_gate_bias",
    "something.else": "other",
}


def _param(*values, grad=None, dtype=torch.float32):
    p = torch.nn.Parameter(torch.tensor(values, dtype=dtype))
    if grad is not None:
        p.grad = torch.tensor(grad, dtype=dtype)
    return p


def test_default_config_is_off_and_unknown_keys_are_rejected() -> None:
    assert not SparkARDiagnosticsConfig.from_mapping(None).enabled
    assert not SparkARDiagnosticsConfig.from_mapping({}).enabled
    config = SparkARDiagnosticsConfig.from_mapping({"param_groups": True, "param_check_steps": [1, 5]})
    assert config.enabled and config.param_check_steps == (1, 5)
    for bad in ({"grads": True}, {"memory": 1}, {"param_check_steps": []}, {"param_check_steps": [0]}, [1]):
        with pytest.raises(ValueError):
            SparkARDiagnosticsConfig.from_mapping(bad)


def test_parameter_groups() -> None:
    for key, group in KEYS.items():
        assert parameter_group(key) == group


def test_gradient_stats_count_zero_missing_and_nonfinite_tensors() -> None:
    named = {
        "a.lora_A.weight": _param(1.0, 2.0, grad=[3.0, 4.0]),
        "b.lora_A.weight": _param(1.0, grad=[0.0]),
        "c.lora_B.weight": _param(1.0),
        "x.attn.rola.gate_proj.weight": _param(1.0, grad=[float("nan")]),
    }
    stats = gradient_group_stats(named)
    assert stats["lora_A"]["norm"] == pytest.approx(5.0)
    assert stats["lora_A"]["tensors"] == 2 and stats["lora_A"]["zero_tensors"] == 1
    assert stats["lora_A"]["max_abs"] == 4.0
    assert stats["lora_B"]["missing_grad"] == 1 and stats["lora_B"]["norm"] == 0.0
    assert stats["rola_gate_proj"]["nonfinite_tensors"] == 1


def test_checksum_sees_any_bit_change_and_swaps() -> None:
    for dtype in (torch.bfloat16, torch.float32):
        base = torch.arange(1, 9, dtype=torch.float32).to(dtype)
        reference = tensor_checksum(base)
        assert tensor_checksum(base.clone()) == reference
        nudged = base.clone()
        nudged[3] = torch.nextafter(nudged[3], torch.tensor(100.0, dtype=dtype))
        assert tensor_checksum(nudged) != reference
        swapped = base.clone()
        swapped[[0, 1]] = swapped[[1, 0]]
        assert tensor_checksum(swapped) != reference


def test_fingerprint_comparison_and_frozen_checksum() -> None:
    a = _param(1.0, 2.0)
    b = _param(3.0)
    named = {"x.lora_A.weight": a, "y.lora_B.weight": b}
    before = group_fingerprint(named)
    with torch.no_grad():
        a.add_(0.5)
    update = compare_fingerprints(before, group_fingerprint(named))
    assert update["lora_A"]["changed"] is True and update["lora_A"]["rel_abs_sum_change"] > 0
    assert update["lora_B"]["changed"] is False and update["lora_B"]["rel_abs_sum_change"] == 0
    frozen = torch.nn.Parameter(torch.ones(4, dtype=torch.bfloat16), requires_grad=False)
    mixed = [frozen, a]
    reference = frozen_checksum(mixed)
    assert frozen_checksum([frozen, b]) == reference
    with torch.no_grad():
        frozen[2] = 2.0
    assert frozen_checksum(mixed) != reference


def test_proc_status_parser() -> None:
    text = "Name:\tpython\nVmHWM:\t  2048 kB\nVmRSS:\t  1024 kB\nThreads:\t4\n"
    assert proc_status_kib(text) == {"VmRSS": 1024, "VmHWM": 2048}
    assert proc_status_kib("") == {"VmRSS": 0, "VmHWM": 0}


class _NoDist:
    ReduceOp = types.SimpleNamespace(MAX=None, SUM=None)

    @staticmethod
    def is_initialized() -> bool:
        return False


def test_step_diagnostics_record_gradients_and_update() -> None:
    p = _param(1.0, 2.0, grad=[1.0, 0.0])
    frozen = torch.nn.Parameter(torch.ones(3), requires_grad=False)
    frozen.grad = torch.ones(3)
    trainable = {"x.lora_A.weight": p}
    config = SparkARDiagnosticsConfig.from_mapping({"param_groups": True, "cd_levels": True, "param_check_steps": [1]})
    diag = SparkARStepDiagnostics(config, torch=torch, dist=_NoDist, device="cpu", raw_world_size=2)
    diag.step_begin()
    diag.note_cd_level(7)
    diag.record_gradients(trainable, [p, frozen])
    diag.before_update(1, trainable, [p, frozen])
    with torch.no_grad():
        p.sub_(0.1 * p.grad)
    diag.after_update(trainable, [p, frozen])
    record = diag.collect()
    assert record["gradients"]["frozen_with_grad"] == 1
    assert record["gradients"]["groups"]["lora_A"]["norm"] == pytest.approx(1.0)
    assert record["update"]["groups"]["lora_A"]["changed"] is True
    assert record["update"]["frozen_base_changed"] is False
    assert record["cd_levels"] == [[7]]
    diag.step_begin()
    diag.record_gradients(trainable, [p, frozen])
    diag.before_update(2, trainable, [p, frozen])
    diag.after_update(trainable, [p, frozen])
    again = diag.collect()
    assert "gradients" in again and "update" not in again and again["cd_levels"] == [[]]


def test_master_copy_shows_updates_the_bf16_parameter_rounds_away() -> None:
    from sparkstreamer.backends.minimax_h3.optimizer import FP32MasterAdamW

    p = torch.nn.Parameter(torch.full((4,), -1.946, dtype=torch.bfloat16))
    optimizer = FP32MasterAdamW([p], lr=1e-5, betas=(0.0, 0.999), weight_decay=0.0)
    named = {"b.attn.rola.gate_bias": p}
    diag = SparkARStepDiagnostics(
        SparkARDiagnosticsConfig.from_mapping({"param_groups": True, "param_check_steps": [2]}),
        torch=torch, dist=_NoDist, device="cpu", raw_world_size=1,
    )
    for step in (1, 2):
        p.grad = torch.ones_like(p)
        diag.before_update(step, named, [p], optimizer)
        optimizer.step()
        diag.after_update(named, [p], optimizer)
    group = diag.collect()["update"]["groups"]["rola_gate_bias"]
    assert group["changed"] is False
    assert group["master_changed"] is True


def test_step_diagnostics_detect_a_changed_frozen_base() -> None:
    p = _param(1.0, grad=[1.0])
    frozen = torch.nn.Parameter(torch.ones(3, dtype=torch.bfloat16), requires_grad=False)
    config = SparkARDiagnosticsConfig.from_mapping({"param_groups": True})
    diag = SparkARStepDiagnostics(config, torch=torch, dist=_NoDist, device="cpu", raw_world_size=1)
    diag.before_update(1, {"x.lora_A.weight": p}, [p, frozen])
    with torch.no_grad():
        frozen[0] = 5.0
    diag.after_update({"x.lora_A.weight": p}, [p, frozen])
    assert diag.collect()["update"]["frozen_base_changed"] is True


def test_memory_record_reports_peaks_and_host_use(monkeypatch) -> None:
    stub = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            reset_peak_memory_stats=lambda device: None,
            max_memory_allocated=lambda device: 3 * 2**30,
            max_memory_reserved=lambda device: 5 * 2**30,
        ),
        tensor=torch.tensor,
        float64=torch.float64,
    )
    config = SparkARDiagnosticsConfig.from_mapping({"memory": True})
    diag = SparkARStepDiagnostics(config, torch=stub, dist=_NoDist, device="cpu", raw_world_size=1)
    diag.step_begin()
    diag.before_update(1, {}, [])
    memory = diag.collect()["memory"]
    assert memory["peak_allocated_gib_max"] == pytest.approx(3.0)
    assert memory["peak_reserved_gib_max"] == pytest.approx(5.0)
    assert memory["host_vmrss_gib_sum"] >= 0


def test_diagnostics_validate_and_stay_out_of_the_contract(monkeypatch) -> None:
    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", "/shared/run")
    monkeypatch.setenv("SPARKSTREAMER_VALIDATION_ROOT", "/local/validation")
    plain = _example(CD_EXAMPLE)
    on = copy.deepcopy(plain)
    on["train"]["diagnostics"] = {"param_groups": True, "memory": True, "cd_levels": True, "param_check_steps": [1, 20]}
    assert validate_h3_config(on).stage == "stage1"

    def contract(config):
        return _checkpoint_contract(
            encoder_profile={"format_version": "h3.158f.av1"},
            silence_profile={"s": 1},
            base_model={"a": 1},
            config=config,
            initialization={"student": "s", "cd_teacher": "t"},
        ).as_dict()

    assert contract(on) == contract(plain)

    wrong_objective = _example(FM_EXAMPLE)
    wrong_objective["train"]["diagnostics"] = {"cd_levels": True}
    with pytest.raises(ConfigurationError, match="cd_levels requires"):
        validate_h3_config(wrong_objective)
    unknown = copy.deepcopy(plain)
    unknown["train"]["diagnostics"] = {"gradients": True}
    with pytest.raises(ConfigurationError, match="unknown train.diagnostics"):
        validate_h3_config(unknown)
