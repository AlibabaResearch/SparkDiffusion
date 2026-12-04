# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

from types import SimpleNamespace

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

transformer = pytest.importorskip("sparkstreamer.serving.transformer")
rola = pytest.importorskip("sparkstreamer.serving.rola")

TRAINED = {
    "version": "h3-rola.v2-rank128-full-rope",
    "config": {"topk_ratio": 0.1, "rank": 128, "block_size": 64, "force_current_block": True, "sparse_kernel": "flex"},
}


def _check(contract, **runtime):
    owner = SimpleNamespace(rola_config=rola.SparkARServingRoLaConfig(enabled=True, **runtime))
    transformer.SparkARTransformer.check_rola_contract(owner, contract)


def test_matching_routing_is_accepted_whatever_the_training_kernel():
    _check(TRAINED)


@pytest.mark.parametrize(
    "runtime, match",
    [({"topk_ratio": 0.2}, "topk_ratio"), ({"block_size": 32}, "block_size"), ({"force_current_block": False}, "force_current_block")],
)
def test_routing_mismatch_is_refused(runtime, match):
    with pytest.raises(ValueError, match=match):
        _check(TRAINED, **runtime)


@pytest.mark.parametrize("contract", [None, {"version": "h3-rola.v1"}, {**TRAINED, "version": "h3-rola.v1"}])
def test_unknown_or_missing_contract_is_refused(contract):
    with pytest.raises(ValueError):
        _check(contract)


def test_legacy_contract_without_dense_chunks_means_one():
    assert "dense_chunks" not in TRAINED["config"]
    _check(TRAINED, dense_chunks=1)
    _check({**TRAINED, "config": {**TRAINED["config"], "dense_chunks": 1}})


@pytest.mark.parametrize(
    "trained, runtime",
    [(None, 2), (2, 1), (3, 2)],
)
def test_dense_chunks_mismatch_is_refused(trained, runtime):
    config = TRAINED["config"] if trained is None else {**TRAINED["config"], "dense_chunks": trained}
    with pytest.raises(ValueError, match="dense_chunks"):
        _check({**TRAINED, "config": config}, dense_chunks=runtime)
    _check({**TRAINED, "config": {**TRAINED["config"], "dense_chunks": runtime}}, dense_chunks=runtime)


@pytest.mark.parametrize("value", [0, -1, 1.5, "2", True])
def test_dense_chunks_must_be_a_positive_integer(value):
    with pytest.raises(ValueError, match="dense_chunks"):
        rola.SparkARServingRoLaConfig(enabled=True, dense_chunks=value)


def test_trained_rola_refuses_a_runtime_without_its_low_rank_branch(monkeypatch):
    monkeypatch.setattr(rola, "_LOWRANK_ENABLED", False)
    with pytest.raises(ValueError, match="low-rank branch"):
        _check(TRAINED)
    monkeypatch.setattr(rola, "_LOWRANK_ENABLED", True)
    _check(TRAINED)
