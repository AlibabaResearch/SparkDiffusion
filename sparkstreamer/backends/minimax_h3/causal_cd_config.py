# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

H3_CAUSAL_CD_VERSION = "h3-causal-cd.v1"
CD_TEACHER_SOLVERS = ("euler",)
CD_TEACHER_GUIDANCES = ("none",)
CD_TEACHER_PLACEMENTS = ("shared_base",)
CD_TARGETS = ("ema", "live")
CD_LOSS_SPACES = ("x0", "velocity_trigflow")


@dataclass(frozen=True)
class SparkARCausalCDConfig:
    num_intervals: int = 48
    include_boundary: bool = True
    teacher_solver: str = "euler"
    teacher_guidance: str = "none"
    teacher_placement: str = "shared_base"
    target: str = "ema"
    loss_space: str = "x0"

    def __post_init__(self) -> None:
        n = self.num_intervals
        if isinstance(n, bool) or not isinstance(n, int) or n < 4 or n % 4:
            raise ValueError("causal_cd.num_intervals must be an integer multiple of 4, at least 4")
        if not isinstance(self.include_boundary, bool):
            raise ValueError("causal_cd.include_boundary must be boolean")
        for name, allowed in (
            ("teacher_solver", CD_TEACHER_SOLVERS),
            ("teacher_guidance", CD_TEACHER_GUIDANCES),
            ("teacher_placement", CD_TEACHER_PLACEMENTS),
            ("target", CD_TARGETS),
            ("loss_space", CD_LOSS_SPACES),
        ):
            if getattr(self, name) not in allowed:
                raise ValueError(f"causal_cd.{name} must be one of {allowed}, got {getattr(self, name)!r}")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None) -> SparkARCausalCDConfig:
        if values is not None and not isinstance(values, Mapping):
            raise ValueError("train.causal_cd must be a mapping")
        values = dict(values or {})
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown causal_cd keys {sorted(unknown)}")
        return cls(**values)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def level_count(self) -> int:
        return self.num_intervals if self.include_boundary else self.num_intervals - 1


@dataclass(frozen=True)
class SparkARCDValidation:

    node_levels: tuple[int, ...]
    pair_levels: tuple[int, ...]
    reference_cases: int

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None, cd: SparkARCausalCDConfig, sample_count: int) -> SparkARCDValidation:
        if not isinstance(values, Mapping):
            raise ValueError("validation.cd must be a mapping")
        unknown = set(values) - {"node_levels", "pair_levels", "reference_cases"}
        if unknown:
            raise ValueError(f"unknown validation.cd keys {sorted(unknown)}")
        n = cd.num_intervals
        nodes_allowed = tuple(k * (n // 4) for k in range(4))
        default_nodes = list(nodes_allowed)

        def levels(name: str, default: list[int], allowed: tuple[int, ...] | range) -> tuple[int, ...]:
            value = values.get(name, default)
            if (
                not isinstance(value, (list, tuple))
                or not value
                or len(set(value)) != len(value)
                or any(isinstance(v, bool) or not isinstance(v, int) or v not in allowed for v in value)
            ):
                raise ValueError(f"validation.cd.{name} must be distinct integers from {list(allowed)}")
            return tuple(int(v) for v in value)

        nodes = levels("node_levels", default_nodes, nodes_allowed)
        pairs = levels("pair_levels", [0, n // 4, n // 2, 3 * n // 4, n - 1], range(n))
        cases = values.get("reference_cases", min(12, int(sample_count)))
        if isinstance(cases, bool) or not isinstance(cases, int) or not 1 <= cases <= int(sample_count):
            raise ValueError("validation.cd.reference_cases must be an integer in [1, validation.sample_count]")
        return cls(node_levels=nodes, pair_levels=pairs, reference_cases=cases)


__all__ = ["H3_CAUSAL_CD_VERSION", "SparkARCDValidation", "SparkARCausalCDConfig"]
