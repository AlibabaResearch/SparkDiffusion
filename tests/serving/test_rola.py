# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import logging
import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from ._attention_helpers import _control, _dense_reference, _transformer_module

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture
def solar():
    from sparkstreamer.serving import attention, cache, rola, transformer

    return SimpleNamespace(attention=attention, cache=cache, rola=rola, layout=transformer, camera=transformer)


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"topk_ratio": 0.0}, "topk_ratio"),
        ({"topk_ratio": 1.5}, "topk_ratio"),
        ({"rank": 64}, "rank"),
        ({"block_size": -4}, "block_size"),
        ({"provider": "cuda"}, "provider"),
        ({"provider": "flashinfer", "block_size": 32}, "64"),
        ({"fallback": "sparse"}, "fallback"),
    ],
)
def test_config_rejects_invalid_settings(solar, overrides, message):
    with pytest.raises(ValueError, match=message):
        solar.rola.SparkARServingRoLaConfig(**overrides)


def test_config_defaults_are_dense_safe(solar):
    config = solar.rola.SparkARServingRoLaConfig()
    assert not config.enabled
    assert (config.topk_ratio, config.rank, config.block_size) == (0.1, 128, 64)
    assert (config.provider, config.fallback, config.force_current_block) == ("auto", "dense", True)


def _routing_tensors(solar, *, seed=3):
    generator = torch.Generator().manual_seed(seed)
    query = torch.randn(1, 2, 40, 32, generator=generator)
    key = torch.randn(1, 2, 88, 32, generator=generator)
    return query, key, 16, 48


def test_block_map_keeps_every_prefix_block_and_routes_topk(solar):
    config = solar.rola.SparkARServingRoLaConfig(block_size=16, topk_ratio=0.4, force_current_block=False)
    query, key, prefix_rows, current_key_start = _routing_tensors(solar)
    block_map, query_padded, key_padded, key_sizes = solar.rola.build_rola_block_map(
        query, key, prefix_rows=prefix_rows, current_key_start=current_key_start, config=config
    )
    assert block_map.shape == (1, 2, 3, 6)
    assert block_map.dtype == torch.bool
    assert block_map[..., :1].all()
    video_selected = block_map[..., 1:].sum(-1)
    assert (video_selected == 2).all()
    assert query_padded.shape[2] == 48 and key_padded.shape[2] == 96
    assert key_sizes.tolist() == [16, 16, 16, 16, 16, 8]


def test_block_map_forces_current_diagonal_blocks(solar):
    config = solar.rola.SparkARServingRoLaConfig(block_size=16, topk_ratio=0.05, force_current_block=True)
    query, key, prefix_rows, current_key_start = _routing_tensors(solar)
    block_map, *_ = solar.rola.build_rola_block_map(
        query, key, prefix_rows=prefix_rows, current_key_start=current_key_start, config=config
    )
    for query_block in range(3):
        assert block_map[0, :, query_block, min(3 + query_block, 5)].all()


def test_unaligned_current_blocks_keep_all_corresponding_tokens(solar):
    query = torch.zeros(2, 3, 35, 8)
    key = torch.zeros(2, 3, 118, 8)
    config = solar.rola.SparkARServingRoLaConfig(block_size=16, topk_ratio=0.01)
    block_map, *_ = solar.rola.build_rola_block_map(
        query, key, prefix_rows=7, current_key_start=83, config=config
    )
    for query_block, start in enumerate(range(0, query.shape[2], 16)):
        for token in range(start, min(start + 16, query.shape[2])):
            assert block_map[:, :, query_block, (83 + token) // 16].all()
    assert block_map[..., 0].all()


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda q, k, p, c: (q, k[:, :1], p, c), "batch/head"),
        (lambda q, k, p, c: (q, k[..., :16], p, c), "head dimensions"),
        (lambda q, k, p, c: (q, k, 89, c), "boundaries"),
        (lambda q, k, p, c: (q, k, p, p - 1), "boundaries"),
    ],
)
def test_block_map_rejects_mismatched_inputs(solar, mutate, message):
    config = solar.rola.SparkARServingRoLaConfig(block_size=16)
    query, key, prefix_rows, current_key_start = _routing_tensors(solar)
    query, key, prefix_rows, current_key_start = mutate(query, key, prefix_rows, current_key_start)
    with pytest.raises(ValueError, match=message):
        solar.rola.build_rola_block_map(
            query, key, prefix_rows=prefix_rows, current_key_start=current_key_start, config=config
        )


def test_full_topk_torch_provider_matches_dense_rectangular_sdpa(solar):
    config = solar.rola.SparkARServingRoLaConfig(topk_ratio=1.0, provider="torch", block_size=16)
    generator = torch.Generator().manual_seed(7)
    query = torch.randn(1, 2, 40, 32, generator=generator)
    key = torch.randn(1, 2, 88, 32, generator=generator)
    value = torch.randn(1, 2, 88, 32, generator=generator)
    block_map, query_padded, key_padded, key_sizes = solar.rola.build_rola_block_map(
        query, key, prefix_rows=16, current_key_start=48, config=config
    )
    assert block_map.all()
    actual = solar.rola.sparse_attention(
        query, key, value, block_map, key_sizes, config=config, query_padded=query_padded, key_padded=key_padded
    )
    expected = F.scaled_dot_product_attention(query, key, value)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


def test_torch_sparse_matches_masked_dense_for_ragged_and_empty_heads(solar):
    generator = torch.Generator().manual_seed(431)
    query = torch.randn(2, 3, 19, 8, generator=generator)
    key = torch.randn(2, 3, 43, 8, generator=generator)
    value = torch.randn(2, 3, 43, 8, generator=generator)
    block_map = torch.rand(2, 3, 2, 3, generator=generator) > 0.5
    block_map[0, 0, 0] = False
    block_map[0, 1, 0] = True
    mask = block_map.repeat_interleave(16, 2).repeat_interleave(16, 3)[:, :, :19, :43]
    expected = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
    actual = solar.rola._torch_block_sparse(query, key, value, block_map, block_size=16)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


def test_auto_non_tile64_blocks_use_reference_without_provider_call(solar, monkeypatch):
    provider = ModuleType("vllm_omni.diffusion.attention.ops.block_sparse")

    def unexpected_provider(*args, **kwargs):
        pytest.fail("A 16-row map must never be dispatched to the tile64 provider")

    provider.block_sparse_attn_bshd = unexpected_provider
    monkeypatch.setitem(sys.modules, provider.__name__, provider)
    config = solar.rola.SparkARServingRoLaConfig(block_size=16, provider="auto")
    query = torch.randn(1, 2, 19, 128, dtype=torch.bfloat16)
    key = torch.randn(1, 2, 43, 128, dtype=torch.bfloat16)
    value = torch.randn_like(key)
    block_map, query_padded, key_padded, key_sizes = solar.rola.build_rola_block_map(
        query, key, prefix_rows=7, current_key_start=24, config=config
    )
    actual = solar.rola.sparse_attention(
        query, key, value, block_map, key_sizes,
        config=config, query_padded=query_padded, key_padded=key_padded,
    )
    expected = solar.rola._torch_block_sparse(query, key, value, block_map, block_size=16)
    torch.testing.assert_close(actual, expected)


def test_sparse_attention_warns_once_when_provider_fails(solar, monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "vllm_omni.diffusion.attention.ops.block_sparse", None)
    config = solar.rola.SparkARServingRoLaConfig(block_size=64, provider="flashinfer", fallback="torch")
    query = torch.randn(1, 1, 64, 32, dtype=torch.bfloat16)
    key = torch.randn(1, 1, 96, 32, dtype=torch.bfloat16)
    value = torch.randn(1, 1, 96, 32, dtype=torch.bfloat16)
    block_map, query_padded, key_padded, key_sizes = solar.rola.build_rola_block_map(
        query, key, prefix_rows=32, current_key_start=32, config=config
    )
    with caplog.at_level(logging.WARNING):
        first = solar.rola.sparse_attention(
            query, key, value, block_map, key_sizes, config=config, query_padded=query_padded, key_padded=key_padded
        )
        second = solar.rola.sparse_attention(
            query, key, value, block_map, key_sizes, config=config, query_padded=query_padded, key_padded=key_padded
        )
    warnings = [record for record in caplog.records if "falls back" in record.getMessage()]
    assert len(warnings) == 1
    assert first.shape == query.shape
    assert torch.isfinite(first.float()).all()
    torch.testing.assert_close(first, second)


def test_strict_mode_refuses_to_run_dense_when_the_provider_fails(solar, monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm_omni.diffusion.attention.ops.block_sparse", None)
    config = solar.rola.SparkARServingRoLaConfig(block_size=64, provider="flashinfer", fallback="error")
    query = torch.randn(1, 1, 64, 32, dtype=torch.bfloat16)
    key = torch.randn(1, 1, 96, 32, dtype=torch.bfloat16)
    value = torch.randn(1, 1, 96, 32, dtype=torch.bfloat16)
    block_map, query_padded, key_padded, key_sizes = solar.rola.build_rola_block_map(
        query, key, prefix_rows=32, current_key_start=32, config=config
    )
    before = solar.rola.rola_provider_calls()
    with pytest.raises(RuntimeError, match="sparse provider failed"):
        solar.rola.sparse_attention(
            query, key, value, block_map, key_sizes, config=config, query_padded=query_padded, key_padded=key_padded
        )
    calls = solar.rola.rola_provider_calls()
    assert {k: v - before.get(k, 0) for k, v in calls.items() if v > before.get(k, 0)} == {}


def test_provider_calls_record_which_attention_ran(solar, monkeypatch):
    before = solar.rola.rola_provider_calls()
    monkeypatch.setitem(sys.modules, "vllm_omni.diffusion.attention.ops.block_sparse", None)
    query = torch.randn(1, 1, 64, 32, dtype=torch.bfloat16)
    key = torch.randn(1, 1, 96, 32, dtype=torch.bfloat16)
    value = torch.randn(1, 1, 96, 32, dtype=torch.bfloat16)
    for config in (
        solar.rola.SparkARServingRoLaConfig(block_size=64, provider="torch"),
        solar.rola.SparkARServingRoLaConfig(block_size=64, provider="flashinfer", fallback="dense"),
    ):
        block_map, query_padded, key_padded, key_sizes = solar.rola.build_rola_block_map(
            query, key, prefix_rows=32, current_key_start=32, config=config
        )
        solar.rola.sparse_attention(
            query, key, value, block_map, key_sizes, config=config, query_padded=query_padded, key_padded=key_padded
        )
    calls = solar.rola.rola_provider_calls()
    assert {k: v - before.get(k, 0) for k, v in calls.items() if v > before.get(k, 0)} == {"torch": 1, "dense_fallback": 1}


def test_tile64_adapter_preserves_ragged_key_sizes_and_query_rows(solar, monkeypatch):
    provider = ModuleType("vllm_omni.diffusion.attention.ops.block_sparse")
    calls = []

    def emulate_tile64(query, key, value, block_map, key_sizes, scale, *, provider, precision):
        calls.append(True)
        assert provider == "flashinfer" and precision == "bf16"
        assert query.shape == (1, 128, 2, 128)
        assert key.shape == value.shape == (1, 192, 2, 128)
        assert key_sizes.dtype == torch.int32
        assert key_sizes.tolist() == [64, 64, 23]
        assert scale == 128**-0.5
        assert not value[:, 151:].any()
        mask = block_map.repeat_interleave(64, 2).repeat_interleave(64, 3)
        valid_keys = torch.arange(64).view(1, 64) < key_sizes.view(-1, 1)
        mask = mask & valid_keys.flatten().view(1, 1, 1, -1)
        result = F.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), attn_mask=mask, scale=scale
        )
        return result.transpose(1, 2)

    provider.block_sparse_attn_bshd = emulate_tile64
    monkeypatch.setitem(sys.modules, provider.__name__, provider)
    config = solar.rola.SparkARServingRoLaConfig(provider="flashinfer")
    query = torch.zeros(1, 2, 65, 128, dtype=torch.bfloat16)
    key = torch.zeros(1, 2, 151, 128, dtype=torch.bfloat16)
    value = torch.ones_like(key)
    block_map, query_padded, key_padded, key_sizes = solar.rola.build_rola_block_map(
        query, key, prefix_rows=7, current_key_start=86, config=config
    )
    actual = solar.rola.sparse_attention(
        query, key, value, block_map, key_sizes,
        config=config, query_padded=query_padded, key_padded=key_padded,
    )
    assert calls == [True]
    assert actual.shape == query.shape
    torch.testing.assert_close(actual, torch.ones_like(query), atol=0, rtol=0)


@pytest.mark.parametrize("error_type", [torch.AcceleratorError, torch.OutOfMemoryError])
def test_sparse_provider_device_failures_are_not_retried(solar, monkeypatch, error_type):
    provider = ModuleType("vllm_omni.diffusion.attention.ops.block_sparse")

    def fail(*args, **kwargs):
        raise error_type("simulated device failure")

    provider.block_sparse_attn_bshd = fail
    monkeypatch.setitem(sys.modules, provider.__name__, provider)
    query = torch.zeros(1, 1, 64, 128, dtype=torch.bfloat16)
    config = solar.rola.SparkARServingRoLaConfig()
    block_map, query_padded, key_padded, key_sizes = solar.rola.build_rola_block_map(
        query, query, prefix_rows=0, current_key_start=0, config=config
    )
    with pytest.raises(error_type, match="simulated device failure"):
        solar.rola.sparse_attention(
            query, query, query, block_map, key_sizes,
            config=config, query_padded=query_padded, key_padded=key_padded,
        )


def test_sparkar_rola_forward_matches_reference_math_with_head_offset(solar):
    config = solar.rola.SparkARServingRoLaConfig(
        block_size=16, topk_ratio=0.5, provider="torch", force_current_block=False
    )
    torch.manual_seed(5)
    module = solar.rola.SparkARServingRoLa(128, 4, config)
    query = torch.randn(1, 2, 24, 128)
    key = torch.randn(1, 2, 64, 128)
    value = torch.randn(1, 2, 64, 128)
    actual = module(query, key, value, prefix_rows=8, current_key_start=24, head_offset=2)

    block_map, query_padded, key_padded, key_sizes = solar.rola.build_rola_block_map(
        query, key, prefix_rows=8, current_key_start=24, config=config
    )
    sparse = solar.rola._torch_block_sparse(query, key, value, block_map, block_size=16)
    q_lr = F.silu(module.proj_q(query))
    k_lr = F.silu(module.proj_k(key))
    lowrank = F.rms_norm(torch.matmul(q_lr, torch.matmul(k_lr.transpose(-2, -1), value)), [128])
    bias = module.gate_bias[2:4].view(1, 2, 1, 1)
    gate = torch.sigmoid(module.gate_proj(query) + bias)
    scale = torch.sqrt(sparse.pow(2).mean(-1, keepdim=True) + 1e-5)
    expected = (sparse.float() / scale + gate.float() * lowrank.float()).mul(scale)
    assert actual.shape == query.shape and actual.dtype == query.dtype
    torch.testing.assert_close(actual, expected.to(actual.dtype), atol=1e-6, rtol=1e-6)


def test_sparkar_rola_applies_mm_rope_and_prope_after_silu(solar):
    config = solar.rola.SparkARServingRoLaConfig(block_size=16, topk_ratio=0.5, provider="torch")
    module = solar.rola.SparkARServingRoLa(128, 2, config)
    query = torch.randn(1, 2, 24, 128)
    key = torch.randn(1, 2, 64, 128)
    value = torch.randn(1, 2, 64, 128)
    q_views = torch.eye(4).view(1, 1, 4, 4).expand(1, 24, 4, 4).clone()
    k_views = torch.eye(4).view(1, 1, 4, 4).expand(1, 64, 4, 4).clone()
    q_intrinsics = torch.eye(3).view(1, 1, 3, 3).expand(1, 24, 3, 3).clone()
    k_intrinsics = torch.eye(3).view(1, 1, 3, 3).expand(1, 64, 3, 3).clone()
    q_angles = torch.linspace(0.0, 0.7, 96).view(1, 96).expand(24, 96)
    k_angles = torch.linspace(0.0, 1.1, 96).view(1, 96).expand(64, 96)
    identity_q = (torch.ones_like(q_angles), torch.zeros_like(q_angles))
    identity_k = (torch.ones_like(k_angles), torch.zeros_like(k_angles))
    rotated_q = (q_angles.cos(), q_angles.sin())
    rotated_k = (k_angles.cos(), k_angles.sin())
    identity = module(
        query,
        key,
        value,
        prefix_rows=8,
        current_key_start=24,
        query_rotary=identity_q,
        key_rotary=identity_k,
        query_viewmats=q_views,
        query_k=q_intrinsics,
        key_viewmats=k_views,
        key_k=k_intrinsics,
    )
    rotated = module(
        query,
        key,
        value,
        prefix_rows=8,
        current_key_start=24,
        query_rotary=rotated_q,
        key_rotary=rotated_k,
        query_viewmats=q_views,
        query_k=q_intrinsics,
        key_viewmats=k_views,
        key_k=k_intrinsics,
    )
    assert identity.shape == rotated.shape == query.shape
    assert torch.isfinite(rotated).all()
    assert not torch.allclose(identity, rotated)


def _closed_gate_rola(solar, **overrides):
    rola = solar.rola.SparkARServingRoLa(128, 2, solar.rola.SparkARServingRoLaConfig(enabled=True, **overrides))
    with torch.no_grad():
        rola.gate_bias.fill_(-200.0)
    return rola


@pytest.mark.parametrize("topk_ratio, block_size", [(1.0, 64), (0.3, 4)])
def test_rola_video_branch_keeps_prefix_exact_and_routes_video(solar, topk_ratio, block_size):
    generator = torch.Generator().manual_seed(21)
    cache = solar.cache.SparkARServingKVCache(num_layers=1)
    rola = _closed_gate_rola(solar, topk_ratio=topk_ratio, block_size=block_size, provider="torch")
    with torch.inference_mode():
        for index in range(8):
            control = _control(solar, cache, index=index, commit=True)
            shape = (1, control.layout.sequence_length, 2, 128)
            q, k, v = [torch.randn(shape, generator=generator) for _ in range(3)]
            k = F.rms_norm(k, (128,))
            before = [(i, key.clone(), value.clone()) for i, key, value in cache.history(0, index)]
            assert [i for i, _, _ in before] == list(range(max(0, index - 5), index))
            expected = _dense_reference(solar, q, k, v, control, before)
            actual = solar.attention.sparkar_rollout_attention(q, k, v, control=replace(control, rola=rola), layer=0)
            prefix = control.layout.condition_indices.numel() + control.layout.audio_indices.numel()
            torch.testing.assert_close(actual[:, :prefix], expected[:, :prefix], atol=4e-6, rtol=4e-6)
            if index == 0 or topk_ratio == 1.0:
                torch.testing.assert_close(actual[:, prefix:], expected[:, prefix:], atol=1e-5, rtol=1e-5)
            else:
                assert not torch.allclose(actual[:, prefix:], expected[:, prefix:], atol=1e-4)
            cache.commit_chunk(index)


def test_chunk_zero_bypasses_rola_with_an_open_gate(solar):
    generator = torch.Generator().manual_seed(22)
    cache = solar.cache.SparkARServingKVCache(num_layers=1)
    rola = solar.rola.SparkARServingRoLa(128, 2, solar.rola.SparkARServingRoLaConfig(enabled=True, provider="torch", block_size=4))
    calls = []
    hook = rola.register_forward_pre_hook(lambda module, args: calls.append(True))
    with torch.inference_mode():
        for index in (0, 1):
            control = _control(solar, cache, index=index, commit=True)
            shape = (1, control.layout.sequence_length, 2, 128)
            q, k, v = [torch.randn(shape, generator=generator) for _ in range(3)]
            dense = solar.attention.sparkar_rollout_attention(q, k, v, control=replace(control, commit_cache=False), layer=0)
            actual = solar.attention.sparkar_rollout_attention(q, k, v, control=replace(control, rola=rola), layer=0)
            if index == 0:
                assert calls == []
                torch.testing.assert_close(actual, dense, rtol=0, atol=0)
            else:
                assert calls == [True]
                assert not torch.allclose(actual, dense)
            cache.commit_chunk(index)
    hook.remove()


@pytest.mark.parametrize("dense_chunks", [1, 2])
def test_dense_chunks_bypass_rola_with_an_open_gate(solar, dense_chunks):
    generator = torch.Generator().manual_seed(23)
    cache = solar.cache.SparkARServingKVCache(num_layers=1)
    config = solar.rola.SparkARServingRoLaConfig(enabled=True, provider="torch", block_size=4, dense_chunks=dense_chunks)
    rola = solar.rola.SparkARServingRoLa(128, 2, config)
    calls = []
    hook = rola.register_forward_pre_hook(lambda module, args: calls.append(True))
    with torch.inference_mode():
        for index in (0, 1, 2):
            control = _control(solar, cache, index=index, commit=True)
            shape = (1, control.layout.sequence_length, 2, 128)
            q, k, v = [torch.randn(shape, generator=generator) for _ in range(3)]
            dense = solar.attention.sparkar_rollout_attention(q, k, v, control=replace(control, commit_cache=False), layer=0)
            before = len(calls)
            actual = solar.attention.sparkar_rollout_attention(q, k, v, control=replace(control, rola=rola), layer=0)
            if index < dense_chunks:
                assert len(calls) == before
                torch.testing.assert_close(actual, dense, rtol=0, atol=0)
            else:
                assert len(calls) == before + 1
                assert not torch.allclose(actual, dense)
            cache.commit_chunk(index)
    hook.remove()


def _rola_transformer(monkeypatch, *, enabled=True, path=None):
    module = _transformer_module(monkeypatch)

    class TupleLinear(nn.Linear):
        def forward(self, value):
            return super().forward(value), None

    class NoParallel(nn.Module):
        def _get_active_parallel_strategy(self):
            return SimpleNamespace(enabled=False)

    native = SimpleNamespace(
        qkv_proj=TupleLinear(8, 384, bias=False),
        out_proj=TupleLinear(128, 8, bias=False),
        q_norm=nn.RMSNorm(128, eps=1e-5),
        k_norm=nn.RMSNorm(128, eps=1e-5),
        rope=nn.Identity(),
        attention=NoParallel(),
        total_num_heads=1,
        num_heads=1,
        num_kv_heads=1,
        head_dim=128,
        rot_dim=96,
        _prefix="blocks.0.attn",
    )
    model = module.SparkARTransformer.__new__(module.SparkARTransformer)
    nn.Module.__init__(model)
    model.rola_config = module.SparkARServingRoLaConfig(enabled=enabled)
    model.rola_checkpoint_path = path

    class Block(nn.Module):
        def __init__(self, attn):
            super().__init__()
            self.attn = attn

    model.blocks = nn.ModuleList([Block(module.SparkARAttention(native, 0, model.rola_config))])
    return model


def _sidecar_payload(model):
    parameters = dict(model.named_parameters())
    return {name: torch.randn_like(parameter) for name, parameter in parameters.items() if ".attn.rola." in name}


@pytest.mark.parametrize("suffix", [".pt", ".safetensors"])
def test_rola_sidecar_loads_every_projection(monkeypatch, tmp_path, suffix):
    model = _rola_transformer(monkeypatch, enabled=True)
    expected = _sidecar_payload(model)
    assert sorted(expected) == [
        "blocks.0.attn.rola.gate_bias",
        "blocks.0.attn.rola.gate_proj.weight",
        "blocks.0.attn.rola.proj_k.weight",
        "blocks.0.attn.rola.proj_q.weight",
    ]
    payload = {f"transformer.{name}": value.contiguous() for name, value in expected.items()}
    path = tmp_path / f"rola{suffix}"
    if suffix == ".safetensors":
        from safetensors.torch import save_file

        save_file(payload, str(path))
    else:
        torch.save(payload, path)
    model.rola_checkpoint_path = str(path)
    assert model.load_rola_weights() == set(expected)
    for name, value in expected.items():
        torch.testing.assert_close(dict(model.named_parameters())[name], value, atol=0, rtol=0)


def test_rola_sidecar_rejects_incomplete_payload(monkeypatch, tmp_path):
    model = _rola_transformer(monkeypatch, enabled=True)
    payload = {f"transformer.{name}": value for name, value in _sidecar_payload(model).items()}
    dropped = sorted(payload)[0]
    path = tmp_path / "partial.pt"
    torch.save({name: value for name, value in payload.items() if name != dropped}, path)
    model.rola_checkpoint_path = str(path)
    with pytest.raises(ValueError, match="incomplete"):
        model.load_rola_weights()


def test_rola_sidecar_rejects_shape_mismatch(monkeypatch, tmp_path):
    model = _rola_transformer(monkeypatch, enabled=True)
    payload = {f"transformer.{name}": value for name, value in _sidecar_payload(model).items()}
    payload["transformer.blocks.0.attn.rola.proj_q.weight"] = torch.zeros(3, 3)
    path = tmp_path / "shape.pt"
    torch.save(payload, path)
    model.rola_checkpoint_path = str(path)
    with pytest.raises(ValueError, match="shape differs"):
        model.load_rola_weights()


def test_rola_sidecar_rejects_foreign_parameters(monkeypatch, tmp_path):
    model = _rola_transformer(monkeypatch, enabled=True)
    payload = {f"transformer.{name}": value for name, value in _sidecar_payload(model).items()}
    payload["transformer.blocks.0.attn.q_norm.weight"] = torch.zeros(128)
    path = tmp_path / "foreign.pt"
    torch.save(payload, path)
    model.rola_checkpoint_path = str(path)
    with pytest.raises(ValueError, match="unexpected"):
        model.load_rola_weights()


def test_rola_sidecar_requires_enabled_flag(monkeypatch, tmp_path):
    model = _rola_transformer(monkeypatch, enabled=False, path=str(tmp_path / "rola.pt"))
    with pytest.raises(ValueError, match="requires sparkstreamer_rola_enabled"):
        model.load_rola_weights()


def test_rola_sidecar_rejects_missing_file(monkeypatch, tmp_path):
    model = _rola_transformer(monkeypatch, enabled=True, path=str(tmp_path / "absent.pt"))
    with pytest.raises(FileNotFoundError):
        model.load_rola_weights()


def test_optional_rola_parameter_names_cover_only_sidecar_parameters(monkeypatch):
    dense = _rola_transformer(monkeypatch, enabled=False)
    assert dense.optional_rola_parameter_names() == set()
    enabled = _rola_transformer(monkeypatch, enabled=True)
    assert enabled.optional_rola_parameter_names() == set(_sidecar_payload(enabled))
