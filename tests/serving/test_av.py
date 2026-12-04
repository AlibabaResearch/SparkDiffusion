# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import pytest
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

av = pytest.importorskip("sparkstreamer.serving.transformer")
cache_module = pytest.importorskip("sparkstreamer.serving.cache")


def test_plan_matches_native_chunk_assignment():
    plan = av.SparkARAVPlan.build(10, lag_latents=12)
    assert plan.num_latents == 271 == av.audio_latents_for_chunks(10, lag_latents=12)
    assert [int(c.numel()) for c in plan.chunk_latents] == [16, 28, 29, 28, 28, 29, 28, 28, 29, 28]
    assert int(plan.latents(0)[0]) == 0 and int(plan.latents(9)[-1]) == 270
    rows = plan.row_latents(plan.latents(1))
    assert rows.numel() == 56 and torch.equal(rows[:28], rows[28:])
    assert av.audio_window_start(1) == 29 and av.audio_window_start(3) == 85
    assert av.audio_time_shift(3) == 85.0
    with pytest.raises(ValueError, match="window rule"):
        av.SparkARAVPlan.build(10, lag_latents=12, window_rule="trim")
    with pytest.raises(ValueError, match="leaves no audio"):
        av.audio_latents_for_chunks(1, lag_latents=40)


def test_window_trims_only_the_oldest_chunk_of_a_shifted_window():
    plan = av.SparkARAVPlan.build(10, lag_latents=12)
    first, kept = plan.window(3, 5)
    assert first == 0 and [chunk for chunk, _ in kept] == [0, 1, 2] and all(rows is None for _, rows in kept)
    first, kept = plan.window(6, 5)
    assert first == 1 and [chunk for chunk, _ in kept] == [1, 2, 3, 4, 5]
    trimmed = plan.row_latents(plan.latents(1))[kept[0][1]]
    assert trimmed.numel() == 30 and int(trimmed.min()) == 29 and torch.equal(trimmed[:15], trimmed[15:])
    assert all(rows is None for _, rows in kept[1:])
    untrimmed = av.SparkARAVPlan.build(10, lag_latents=12, window_rule="none")
    assert all(rows is None for _, rows in untrimmed.window(6, 5)[1])
    first, latents = plan.window_row_latents(6, 5)
    assert latents.numel() == 30 + sum(2 * int(plan.latents(c).numel()) for c in range(2, 7))


def test_audio_positions_are_window_local_with_left_right_columns():
    latents = torch.tensor([29, 30, 29, 30])
    positions = av.audio_positions(
        latents, num_text=64, first_chunk=1, width_first=-3.0, width_last=7.0, channel_rows=(4,)
    )
    assert positions.dtype == torch.float64
    assert torch.allclose(positions[:, 0], torch.tensor([64 + 29 - 85 / 3, 64 + 30 - 85 / 3] * 2, dtype=torch.float64))
    assert positions[:, 1].eq(0).all()
    assert positions[:, 2].tolist() == [-3.0, -3.0, 7.0, 7.0]
    with pytest.raises(ValueError, match="right-channel"):
        av.audio_positions(latents[:3], num_text=1, first_chunk=0, width_first=0, width_last=1, channel_rows=(3,))


def test_audio_kv_stream_commits_with_the_video_and_keeps_five_chunks():
    cache = cache_module.SparkARServingKVCache(2)
    for chunk in range(7):
        for layer in range(2):
            cache.stage(layer, chunk, torch.zeros(1, 4, 1, 2), torch.zeros(1, 4, 1, 2))
            cache.stage_audio(layer, chunk, torch.full((1, 2 + chunk, 1, 2), float(chunk)), torch.zeros(1, 2 + chunk, 1, 2))
        cache.commit_chunk(chunk)
    history = cache.audio_history(0, 7)
    assert [entry[0] for entry in history] == [2, 3, 4, 5, 6]
    assert [entry[1].shape[1] for entry in history] == [4, 5, 6, 7, 8]
    cache.stage(0, 7, torch.zeros(1, 4, 1, 2), torch.zeros(1, 4, 1, 2))
    cache.stage(1, 7, torch.zeros(1, 4, 1, 2), torch.zeros(1, 4, 1, 2))
    cache.stage_audio(0, 7, torch.zeros(1, 2, 1, 2), torch.zeros(1, 2, 1, 2))
    with pytest.raises(RuntimeError, match="audio KV commit"):
        cache.commit_chunk(7)
    cache.abort()
    assert not cache.pending and not cache.audio_pending
    with pytest.raises(ValueError, match="duplicate"):
        cache.stage_audio(0, 7, torch.zeros(1, 2, 1, 2), torch.zeros(1, 2, 1, 2))
        cache.stage_audio(0, 7, torch.zeros(1, 2, 1, 2), torch.zeros(1, 2, 1, 2))


def test_video_only_rollouts_keep_an_empty_audio_stream():
    cache = cache_module.SparkARServingKVCache(1)
    cache.stage(0, 0, torch.zeros(1, 4, 1, 2), torch.zeros(1, 4, 1, 2))
    cache.commit_chunk(0)
    assert cache.audio_history(0, 1) == [] and len(cache.history(0, 1)) == 1


@torch.no_grad()
def test_fast_current_row_attention_equals_the_full_forward():
    attention = pytest.importorskip("sparkstreamer.serving.attention")
    layout_module = pytest.importorskip("sparkstreamer.serving.transformer")

    def rope(positions):
        inv_freq = 10000 ** -(torch.arange(16, dtype=torch.float32) / 16)
        half = (positions[0].float().unsqueeze(-1) * inv_freq).flatten(1)
        return torch.cat((half, half), dim=-1)

    plan = av.SparkARAVPlan.build(4, lag_latents=12)
    index, heads = 2, 2
    tags = torch.tensor([1, 0])
    views = torch.eye(4).repeat(1, 21, 1, 1)
    views[0, :, 0, 3] = torch.arange(21) * 0.13
    K = torch.eye(3).repeat(1, 21, 1, 1)
    generator = torch.Generator().manual_seed(4)
    outputs = []
    for fast in (False, True):
        cache = cache_module.SparkARServingKVCache(1)
        for chunk in range(index):
            count = int(plan.latents(chunk).numel())
            history = torch.Generator().manual_seed(10 + chunk)
            cache.stage(0, chunk, *(torch.randn(1, 10, heads, 128, generator=history) for _ in range(2)))
            cache.stage_audio(0, chunk, *(torch.randn(1, 2 * count, heads, 128, generator=history) for _ in range(2)))
            cache.commit_chunk(chunk)
        layout = layout_module.build_layout(tags, 5, 2, 4, int(plan.latents(index).numel()))
        control = attention.prepare_sparkar_rotaries(
            attention.SparkARAttentionContext(layout, views, K, index, cache, commit_cache=True, av_plan=plan), rope
        )
        rows = int(layout.sequence_length)
        condition = int(layout.condition_indices.numel())
        q, k, v = (torch.randn(1, rows, heads, 128, generator=torch.Generator().manual_seed(seed)) for seed in (1, 2, 3))
        if fast:
            out = attention.av_current_attention(
                q[:, condition:], k[:, condition:], v[:, condition:], control=control, layer=0,
                condition_key=k[:, :condition], condition_value=v[:, :condition],
            )
        else:
            out = attention.sparkar_rollout_attention(q, k, v, control=control, layer=0)[:, condition:]
        outputs.append((out, cache.pending, cache.audio_pending))
    (full, full_video, full_audio), (fast, fast_video, fast_audio) = outputs
    assert torch.equal(fast, full)
    for full_staged, fast_staged in ((full_video, fast_video), (full_audio, fast_audio)):
        assert full_staged.keys() == fast_staged.keys() == {0}
        assert full_staged[0][0] == fast_staged[0][0] == index
        assert torch.equal(full_staged[0][1], fast_staged[0][1]) and torch.equal(full_staged[0][2], fast_staged[0][2])
