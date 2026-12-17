# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from ._attention_helpers import _control, _dense_reference, _rope, _transformer_module

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture
def solar():
    from sparkstreamer.serving import attention, cache, rola, transformer

    return SimpleNamespace(attention=attention, cache=cache, rola=rola, layout=transformer, camera=transformer)


@pytest.mark.parametrize("audio_latents", [0, 2])
def test_attention_matches_dense_reference_through_sliding_window(solar, audio_latents):
    generator = torch.Generator().manual_seed(37)
    cache = solar.cache.SparkARServingKVCache(num_layers=1)
    with torch.inference_mode():
        for index in range(9):
            control = _control(solar, cache, index=index, audio_latents=audio_latents, commit=True)
            shape = (1, control.layout.sequence_length, 2, 128)
            q, k, v = [torch.randn(shape, generator=generator) for _ in range(3)]
            k = F.rms_norm(k, (128,))
            before = [(i, key.clone(), value.clone()) for i, key, value in cache.history(0, index)]
            expected = _dense_reference(solar, q, k, v, control, before)
            actual = solar.attention.sparkar_rollout_attention(q, k, v, control=control, layer=0)
            torch.testing.assert_close(actual, expected, atol=4e-6, rtol=4e-6)
            assert [entry[0] for entry in cache.history(0, index)] == list(range(max(0, index - 5), index))
            for original, retained in zip(before, cache.history(0, index), strict=True):
                torch.testing.assert_close(original[1], retained[1], atol=0, rtol=0)
                torch.testing.assert_close(original[2], retained[2], atol=0, rtol=0)
            cache.commit_chunk(index)
            prefix = control.layout.condition_indices.numel() + control.layout.audio_indices.numel()
            torch.testing.assert_close(cache.layers[0][-1][1], k[:, prefix:], atol=0, rtol=0)
            torch.testing.assert_close(cache.layers[0][-1][2], v[:, prefix:], atol=0, rtol=0)
            assert len(cache.layers[0]) == min(index + 1, 5)


def test_probes_leave_history_unchanged_and_prefix_cannot_see_video(solar):
    cache = solar.cache.SparkARServingKVCache(num_layers=1)
    control = _control(solar, cache)
    shape = (1, control.layout.sequence_length, 1, 128)
    generator = torch.Generator().manual_seed(9)
    q, k, v = [torch.randn(shape, generator=generator) for _ in range(3)]
    prefix = control.layout.condition_indices.numel() + control.layout.audio_indices.numel()
    first = solar.attention.sparkar_rollout_attention(q, k, v, control=control, layer=0)
    changed_k, changed_v = k.clone(), v.clone()
    changed_k[:, prefix:] *= -20
    changed_v[:, prefix:] += 50
    second = solar.attention.sparkar_rollout_attention(q, changed_k, changed_v, control=control, layer=0)
    torch.testing.assert_close(first[:, :prefix], second[:, :prefix], atol=0, rtol=0)
    assert not torch.allclose(first[:, prefix:], second[:, prefix:])
    assert cache.layers == {} and cache.pending == {} and cache.chunk_index == 0


def test_attention_rejects_skipped_history_and_grad_enabled_commit(solar):
    cache = solar.cache.SparkARServingKVCache(num_layers=1)
    control = _control(solar, cache, commit=True)
    values = torch.randn(1, control.layout.sequence_length, 1, 128)
    with torch.enable_grad(), pytest.raises(RuntimeError, match="no-grad"):
        solar.attention.sparkar_rollout_attention(values, values, values, control=control, layer=0)
    control = _control(solar, cache, index=1)
    with pytest.raises(ValueError, match="chunk index"):
        solar.attention.sparkar_rollout_attention(values, values, values, control=control, layer=0)


def test_native_prediction_maps_rows_timesteps_and_clears_context(solar, monkeypatch):
    from vllm_omni.diffusion.data import DiffusionParallelConfig
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTArchConfig

    module = _transformer_module(monkeypatch)
    model = module.SparkARTransformer.__new__(module.SparkARTransformer)
    nn.Module.__init__(model)
    model.arch = MiniMaxH3DiTArchConfig(latents_dim=24, audio_latents_dim=32, text_dim=8)
    model.parallel_config = DiffusionParallelConfig(ulysses_degree=4)
    model.rope = _rope
    cache = solar.cache.SparkARServingKVCache(1)
    control = _control(solar, cache, audio_latents=2)
    layout = control.layout
    current = torch.randn(1, 24, 5, 2, 4)
    anchor = torch.randn(1, layout.condition_video_indices.numel(), 96)
    audio = torch.randn(1, layout.audio_indices.numel(), 32)
    prompt = torch.randn(1, layout.text_indices.numel(), 8)
    actual = model.predict_video(prompt, anchor, current, audio, layout, 0.25, 0.6, control)
    torch.testing.assert_close(actual, current, atol=0, rtol=0)
    packed = model.observed
    assert packed["x"].shape[1] % 4 == 0
    times = packed["unique_timesteps"][packed["inverse_indices"]]
    torch.testing.assert_close(times[layout.text_indices], torch.ones(layout.text_indices.numel()))
    torch.testing.assert_close(
        times[layout.condition_video_indices], torch.full_like(times[layout.condition_video_indices], 0.999)
    )
    torch.testing.assert_close(times[layout.audio_indices], torch.full_like(times[layout.audio_indices], 0.6))
    torch.testing.assert_close(
        times[layout.noisy_video_indices], torch.full_like(times[layout.noisy_video_indices], 0.25)
    )
    assert packed["token_tags"][1] == 0
    assert module._SPARKAR_ATTENTION.get() is None
    model.fail = True
    with pytest.raises(RuntimeError, match="forward failed"):
        model.predict_video(prompt, anchor, current, audio, layout, 0.25, 0.6, control)
    assert module._SPARKAR_ATTENTION.get() is None


def test_native_attention_stages_postnorm_key_and_untransformed_value(solar, monkeypatch):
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
    attention = module.SparkARAttention(native, 0)
    cache = solar.cache.SparkARServingKVCache(1)
    control = _control(solar, cache, commit=True)
    x = torch.randn(control.layout.sequence_length, 8)
    prefix = control.layout.condition_indices.numel() + control.layout.audio_indices.numel()
    with torch.inference_mode():
        _, projected_key, projected_value = native.qkv_proj(x)[0].chunk(3, -1)
        expected_key = native.k_norm(projected_key.reshape(1, x.shape[0], 1, 128))[:, prefix:]
        expected_value = projected_value.reshape(1, x.shape[0], 1, 128)[:, prefix:]
        token = module._SPARKAR_ATTENTION.set(control)
        try:
            result = attention(x, rope_table=torch.randn(x.shape[0], 96), cu_seqlens=None, max_seqlen=x.shape[0])
        finally:
            module._SPARKAR_ATTENTION.reset(token)
        assert result.shape == x.shape
        staged = cache.pending[0]
        torch.testing.assert_close(staged[1], expected_key, atol=0, rtol=0)
        torch.testing.assert_close(staged[2], expected_value, atol=0, rtol=0)
        assert cache.layers == {}
