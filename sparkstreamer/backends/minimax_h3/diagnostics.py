# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

PARAM_GROUPS = (
    "lora_A",
    "lora_B",
    "rola_proj_q",
    "rola_proj_k",
    "rola_gate_proj",
    "rola_gate_bias",
    "writer_lora_A",
    "writer_lora_B",
    "writer_rola_proj_q",
    "writer_rola_proj_k",
    "writer_rola_gate_proj",
    "writer_rola_gate_bias",
    "other",
)
_CHUNK_ELEMENTS = 1 << 24


@dataclass(frozen=True)
class SparkARDiagnosticsConfig:
    param_groups: bool = False
    memory: bool = False
    cd_levels: bool = False
    param_check_steps: tuple[int, ...] = (1,)

    @classmethod
    def from_mapping(cls, values: Any) -> SparkARDiagnosticsConfig:
        if values is None:
            return cls()
        if not isinstance(values, Mapping):
            raise ValueError("train.diagnostics must be a mapping")
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown train.diagnostics keys {sorted(unknown)}")
        for name in ("param_groups", "memory", "cd_levels"):
            if name in values and not isinstance(values[name], bool):
                raise ValueError(f"train.diagnostics.{name} must be a boolean")
        steps = values.get("param_check_steps", (1,))
        if (
            not isinstance(steps, (list, tuple))
            or not steps
            or any(isinstance(s, bool) or not isinstance(s, int) or s < 1 for s in steps)
        ):
            raise ValueError("train.diagnostics.param_check_steps must be a non-empty list of positive integers")
        return cls(
            param_groups=bool(values.get("param_groups", False)),
            memory=bool(values.get("memory", False)),
            cd_levels=bool(values.get("cd_levels", False)),
            param_check_steps=tuple(int(s) for s in steps),
        )

    @property
    def enabled(self) -> bool:
        return self.param_groups or self.memory or self.cd_levels


def parameter_group(key: str) -> str:
    writer = ".attn.rola_context." in key or ".lora_A.context." in key or ".lora_B.context." in key
    prefix = "writer_" if writer else ""
    if ".attn.rola." in key or ".attn.rola_context." in key:
        for leaf, group in (
            ("proj_q.weight", "rola_proj_q"),
            ("proj_k.weight", "rola_proj_k"),
            ("gate_proj.weight", "rola_gate_proj"),
            ("gate_bias", "rola_gate_bias"),
        ):
            if key.endswith(leaf):
                return prefix + group
        return "other"
    if "lora_A" in key:
        return prefix + "lora_A"
    if "lora_B" in key:
        return prefix + "lora_B"
    return "other"


def gradient_group_stats(named_parameters: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    import torch

    out: dict[str, dict[str, Any]] = {}
    squares: dict[str, Any] = {}
    for key, parameter in named_parameters.items():
        group = parameter_group(key)
        entry = out.setdefault(
            group, {"tensors": 0, "zero_tensors": 0, "nonfinite_tensors": 0, "missing_grad": 0, "max_abs": 0.0}
        )
        entry["tensors"] += 1
        grad = parameter.grad
        if grad is None:
            entry["missing_grad"] += 1
            continue
        detached = grad.detach()
        peak = detached.abs().amax().double()
        if not bool(torch.isfinite(peak)):
            entry["nonfinite_tensors"] += 1
            continue
        if float(peak) == 0.0:
            entry["zero_tensors"] += 1
            continue
        scale = peak.clamp_min(1e-30)
        squares[group] = squares.get(group, torch.zeros((), dtype=torch.float64, device=detached.device)) + (
            (torch.linalg.vector_norm((detached / scale.to(detached.dtype)).double()) * scale) ** 2
        )
        entry["max_abs"] = max(entry["max_abs"], float(peak))
    for group, entry in out.items():
        entry["norm"] = float(squares[group].sqrt()) if group in squares else 0.0
    return dict(sorted(out.items()))


def _int_view_dtype(torch: Any, dtype: Any) -> Any:
    return {
        torch.bfloat16: torch.int16,
        torch.float16: torch.int16,
        torch.float32: torch.int32,
        torch.float64: torch.int64,
    }.get(dtype)


def tensor_checksum(tensor: Any) -> int:
    import torch

    flat = tensor.detach().reshape(-1)
    view = _int_view_dtype(torch, flat.dtype)
    if view is None:
        if flat.dtype.is_floating_point:
            raise ValueError(f"no bit view for dtype {flat.dtype}")
        total = 0
        for start in range(0, flat.numel(), _CHUNK_ELEMENTS):
            total += int(flat[start : start + _CHUNK_ELEMENTS].sum(dtype=torch.int64))
        return total
    bits = flat.view(view)
    total = 0
    for start in range(0, bits.numel(), _CHUNK_ELEMENTS):
        chunk = bits[start : start + _CHUNK_ELEMENTS]
        weights = torch.arange(start, start + chunk.numel(), device=chunk.device, dtype=torch.int64) % 1000003 + 1
        total += int((chunk.to(torch.int64) * weights).sum())
    return total


def group_fingerprint(named_parameters: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    import torch

    out: dict[str, dict[str, Any]] = {}
    for key, parameter in named_parameters.items():
        entry = out.setdefault(parameter_group(key), {"checksum": 0, "abs_sum": 0.0})
        entry["checksum"] += tensor_checksum(parameter)
        entry["abs_sum"] += float(parameter.detach().abs().sum(dtype=torch.float64))
    return out


def frozen_checksum(parameters: Iterable[Any]) -> int:
    total = 0
    for parameter in parameters:
        if parameter.requires_grad or parameter.numel() == 0:
            continue
        try:
            total += tensor_checksum(parameter)
        except ValueError:
            continue
    return total


def compare_fingerprints(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    out = {}
    for group in sorted(set(before) | set(after)):
        a, b = before.get(group), after.get(group)
        if a is None or b is None:
            out[group] = {"changed": None}
            continue
        scale = max(abs(a["abs_sum"]), 1e-30)
        out[group] = {"changed": a["checksum"] != b["checksum"], "rel_abs_sum_change": abs(b["abs_sum"] - a["abs_sum"]) / scale}
    return out


def proc_status_kib(text: str | None = None) -> dict[str, int]:
    if text is None:
        try:
            with open("/proc/self/status", encoding="utf-8") as handle:
                text = handle.read()
        except OSError:
            text = ""
    out = {"VmRSS": 0, "VmHWM": 0}
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        if name in out:
            out[name] = int(rest.split()[0])
    return out


class SparkARStepDiagnostics:

    def __init__(self, config: SparkARDiagnosticsConfig, *, torch: Any, dist: Any, device: Any, raw_world_size: int) -> None:
        self.config = config
        self.torch, self.dist, self.device = torch, dist, device
        self.raw_world_size = int(raw_world_size)
        self._gradients: dict[str, Any] | None = None
        self._update: dict[str, Any] | None = None
        self._pre: tuple[dict[str, Any], int, dict[str, Any] | None] | None = None
        self._cd_levels: list[int] = []
        self._local_peaks: tuple[float, float] | None = None

    def step_begin(self) -> None:
        self._cd_levels = []
        self._local_peaks = None
        if self.config.memory:
            self.torch.cuda.reset_peak_memory_stats(self.device)

    def note_cd_level(self, level: int) -> None:
        if self.config.cd_levels:
            self._cd_levels.append(int(level))

    def record_gradients(self, trainable: Mapping[str, Any], model_parameters: Iterable[Any]) -> None:
        if not self.config.param_groups:
            return
        stats = gradient_group_stats(trainable)
        frozen_with_grad = sum(1 for p in model_parameters if not p.requires_grad and p.grad is not None)
        self._gradients = {"groups": stats, "frozen_with_grad": frozen_with_grad}

    @staticmethod
    def _masters(optimizer: Any, trainable: Mapping[str, Any]) -> dict[str, Any] | None:
        if optimizer is None:
            return None
        out = {}
        for key, parameter in trainable.items():
            slot = optimizer.state.get(parameter)
            if slot and "master_param" in slot:
                out[key] = slot["master_param"]
        return out or None

    def before_update(
        self, step: int, trainable: Mapping[str, Any], model_parameters: Iterable[Any], optimizer: Any = None
    ) -> None:
        self._pre = None
        if self.config.memory:
            self._local_peaks = (
                self.torch.cuda.max_memory_allocated(self.device) / 2**30,
                self.torch.cuda.max_memory_reserved(self.device) / 2**30,
            )
        if self.config.param_groups and step in self.config.param_check_steps:
            masters = self._masters(optimizer, trainable)
            self._pre = (
                group_fingerprint(trainable),
                frozen_checksum(model_parameters),
                None if masters is None else group_fingerprint(masters),
            )

    def after_update(self, trainable: Mapping[str, Any], model_parameters: Iterable[Any], optimizer: Any = None) -> None:
        if self._pre is None:
            return
        before, frozen_before, masters_before = self._pre
        self._pre = None
        changed = self._reduce_flag(frozen_checksum(model_parameters) != frozen_before)
        groups = compare_fingerprints(before, group_fingerprint(trainable))
        masters_after = self._masters(optimizer, trainable)
        if masters_before is not None and masters_after is not None:
            for group, record in compare_fingerprints(masters_before, group_fingerprint(masters_after)).items():
                if group in groups:
                    groups[group]["master_changed"] = record["changed"]
        self._update = {"groups": groups, "frozen_base_changed": changed}

    def _reduce_flag(self, flag: bool) -> bool:
        if not self.dist.is_initialized():
            return bool(flag)
        value = self.torch.tensor([1.0 if flag else 0.0], dtype=self.torch.float64, device=self.device)
        self.dist.all_reduce(value, op=self.dist.ReduceOp.MAX)
        return bool(value.item() > 0)

    def _memory(self) -> dict[str, Any]:
        torch = self.torch
        status = proc_status_kib()
        allocated, reserved = self._local_peaks or (
            torch.cuda.max_memory_allocated(self.device) / 2**30,
            torch.cuda.max_memory_reserved(self.device) / 2**30,
        )
        values = torch.tensor(
            [
                allocated,
                reserved,
                status["VmHWM"] / 2**20,
                status["VmRSS"] / 2**20,
            ],
            dtype=torch.float64,
            device=self.device,
        )
        peak, total = values.clone(), values[3:].clone()
        if self.dist.is_initialized():
            self.dist.all_reduce(peak, op=self.dist.ReduceOp.MAX)
            self.dist.all_reduce(total, op=self.dist.ReduceOp.SUM)
        peak, total = peak.tolist(), total.tolist()
        return {
            "peak_allocated_gib_max": peak[0],
            "peak_reserved_gib_max": peak[1],
            "host_vmhwm_gib_max": peak[2],
            "host_vmrss_gib_max": peak[3],
            "host_vmrss_gib_sum": total[0],
        }

    def collect(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.config.param_groups:
            if self._gradients is not None:
                out["gradients"] = self._gradients
            if self._update is not None:
                out["update"] = self._update
        self._gradients = self._update = None
        if self.config.memory:
            out["memory"] = self._memory()
        if self.config.cd_levels:
            gathered: list[Any] = [None] * self.raw_world_size
            if self.dist.is_initialized():
                self.dist.all_gather_object(gathered, list(self._cd_levels))
            else:
                gathered = [list(self._cd_levels)]
            out["cd_levels"] = gathered
        return _finite_json(out)


def _finite_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


__all__ = [
    "PARAM_GROUPS",
    "SparkARDiagnosticsConfig",
    "SparkARStepDiagnostics",
    "compare_fingerprints",
    "frozen_checksum",
    "gradient_group_stats",
    "group_fingerprint",
    "parameter_group",
    "proc_status_kib",
    "tensor_checksum",
]
