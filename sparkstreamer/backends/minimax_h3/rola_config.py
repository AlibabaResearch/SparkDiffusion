# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

from dataclasses import dataclass
from typing import Any

LEGACY_DENSE_CHUNKS = 1
SPARSE_KERNELS = ("flex", "reference", "dense_masked")
H3_ROLA_VERSION = "h3-rola.v2-rank128-full-rope"


@dataclass(frozen=True)
class SparkARRoLaConfig:

    topk_ratio: float = 0.1
    rank: int = 128
    block_size: int = 64
    force_current_block: bool = True
    sparse_kernel: str = "flex"
    gate_bias_init: float = -1.946
    dense_chunks: int = 1

    def __post_init__(self) -> None:
        if isinstance(self.dense_chunks, bool) or not isinstance(self.dense_chunks, int) or self.dense_chunks < 1:
            raise ValueError(f"RoLA dense_chunks must be an integer >= 1, got {self.dense_chunks!r}")
        if not 0.0 < self.topk_ratio <= 1.0:
            raise ValueError("RoLA topk_ratio must be in (0, 1]")
        if self.rank < 128 or self.block_size <= 0:
            raise ValueError("RoLA rank must be at least 128 and block_size positive")
        if self.sparse_kernel not in SPARSE_KERNELS:
            raise ValueError(f"RoLA sparse_kernel must be one of {SPARSE_KERNELS}")

    @classmethod
    def from_mapping(cls, values: Any) -> SparkARRoLaConfig:
        values = dict(values or {})
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown model.rola keys {sorted(unknown)}")
        return cls(**values)

    def as_dict(self) -> dict[str, Any]:
        values = {name: getattr(self, name) for name in self.__dataclass_fields__}
        if self.dense_chunks == LEGACY_DENSE_CHUNKS:
            del values["dense_chunks"]
        return values


def contract_dense_chunks(rola_contract: Any) -> int:
    config = (rola_contract or {}).get("config") or {}
    return config.get("dense_chunks", LEGACY_DENSE_CHUNKS)


__all__ = ["LEGACY_DENSE_CHUNKS", "contract_dense_chunks", "H3_ROLA_VERSION", "SPARSE_KERNELS", "SparkARRoLaConfig"]
