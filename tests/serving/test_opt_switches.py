# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

attention = pytest.importorskip("sparkstreamer.serving.attention")
fastpath = pytest.importorskip("sparkstreamer.serving.attention")
prefix_cache = pytest.importorskip("sparkstreamer.serving.attention")
rola = pytest.importorskip("sparkstreamer.serving.rola")


def test_optimisations_default_off_and_rola_keeps_its_low_rank_branch():
    import os
    import subprocess
    import sys

    env = {key: value for key, value in os.environ.items() if not key.startswith(("SPARKSTREAMER_", "SPARKSTREAM_"))}
    code = (
        "from sparkstreamer.serving import attention, rola\n"
        "fastpath = prefix_cache = attention\n"
        "import torch\n"
        "flags = (attention._FUSE_ROPE_PROPE, prefix_cache._ENABLED, prefix_cache._SEGMENT_ENABLED,"
        " fastpath.ENABLED, rola._LOWRANK_ENABLED)\n"
        "built = []\n"
        "for _ in range(2):\n"
        "    prefix_cache.cached_segment(0, 0, lambda: built.append(1) or torch.ones(1))\n"
        "print(flags, len(built))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert "(False, False, False, False, True) 2" in result.stdout.splitlines()


def test_triton_kernel_runs_only_when_asked_for(monkeypatch):
    calls = []
    monkeypatch.setattr(rola, "triton_block_sparse_attention", lambda *a, **k: calls.append("triton") or "t")
    monkeypatch.setattr(rola, "sparse_attention", lambda *a, **k: calls.append("legacy") or "l")
    query = torch.zeros(1, 2, 64, 128, dtype=torch.bfloat16)
    for provider, expected in (("auto", "legacy"), ("triton", "triton"), ("torch", "legacy")):
        config = rola.SparkARServingRoLaConfig(enabled=True, provider=provider, fallback="error")
        rola.dispatch_sparse_attention(
            query, query, query, None, None, config=config, query_padded=query, key_padded=query,
            prefix_rows=0, current_key_start=0,
        )
        assert calls[-1] == expected


def _pipeline(**rola_kwargs):
    attn = SimpleNamespace(num_kv_heads=8, num_heads=8, head_dim=128)
    transformer = SimpleNamespace(
        rola_config=rola.SparkARServingRoLaConfig(**rola_kwargs),
        _activation_dtype=torch.bfloat16,
        blocks=[SimpleNamespace(attn=attn)],
    )
    return SimpleNamespace(transformer=transformer, _relay_steps=0, _offload_blocks=0, _adaln_offload=False)


def test_fast_path_refuses_what_it_cannot_reproduce(monkeypatch):
    monkeypatch.setattr(attention, "_FUSE_ROPE_PROPE", False)
    assert "FUSE_ROPE_PROPE" in fastpath.supported(_pipeline())
    monkeypatch.setattr(attention, "_FUSE_ROPE_PROPE", True)
    for lowrank in (True, False):
        monkeypatch.setattr(rola, "_LOWRANK_ENABLED", lowrank)
        assert fastpath.supported(_pipeline(enabled=True, provider="triton")) is None
    assert fastpath.supported(_pipeline()) is None
    assert "provider=auto" in fastpath.supported(_pipeline(enabled=True, provider="auto"))
    relay = _pipeline()
    relay._relay_steps = 2
    assert "relay" in fastpath.supported(relay)
    sgf_plus = _pipeline()
    sgf_plus._sgf_plus = True
    assert fastpath.supported(sgf_plus) is None
    with fastpath.writing(True):
        assert fastpath.is_writing() is True
    assert fastpath.is_writing() is False


def test_fast_path_keeps_the_first_dense_chunks_dense():
    source = fastpath.attention_fast.__code__.co_consts
    text = open(fastpath.__file__, encoding="utf-8").read()
    assert "tables.index < attn.rola.config.dense_chunks" in text
    assert "tables.index == 0" not in text
    assert source


def test_host_kv_history_is_only_allowed_where_the_reader_materialises_it():
    offloaded = {**vars(_pipeline()), "_kv_offload": True}
    assert "offloaded to the host" in fastpath.supported(SimpleNamespace(**offloaded))
    av = {**offloaded, "_av": True, "_offload_blocks": 0}
    assert fastpath.supported(SimpleNamespace(**av)) is None


def test_fused_rope_prope_reaches_rola_only_when_switched_on():
    text = open(attention.__file__, encoding="utf-8").read()
    assert "matrices=segment_matrices[2] if _FUSE_ROPE_PROPE else None" in text


def test_fast_path_low_rank_uses_the_unoptimised_window_layout(monkeypatch):
    prefix = torch.arange(2 * 3 * 4, dtype=torch.float32).view(1, 2, 3, 4)
    history = [(0, torch.full((1, 5, 3, 4), 7.0), None), (1, torch.full((1, 5, 3, 4), 8.0), None)]
    current = torch.full((5, 3, 4), 9.0)
    writer_prefix = prefix + 100.0
    fast = SimpleNamespace(prefix_kv={(False, 0): (prefix, None), (True, 0): (writer_prefix, None)}, sgf_plus=True)
    tables = SimpleNamespace(index=2, width=17)
    cache = SimpleNamespace(history=lambda layer, index: history)
    window = fastpath.raw_window_keys(fast, tables, 0, cache, current)
    assert window.shape == (1, 3, 17, 4)
    assert torch.equal(window.transpose(1, 2), torch.cat((prefix, history[0][1], history[1][1], current.unsqueeze(0)), 1))
    with fastpath.writing(True):
        writer_window = fastpath.raw_window_keys(fast, tables, 0, cache, current)
    assert torch.equal(writer_window.transpose(1, 2)[:, :2], writer_prefix)
    with pytest.raises(RuntimeError, match="raw key window"):
        fastpath.raw_window_keys(fast, SimpleNamespace(index=2, width=18), 0, cache, current)


def test_only_an_sgf_plus_commit_runs_as_the_writer():
    text = open(fastpath.__file__, encoding="utf-8").read()
    assert "writing(commit and fast.sgf_plus)" in text
    assert fastpath.FastState.__dataclass_fields__["sgf_plus"].default is False
