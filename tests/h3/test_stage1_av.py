# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import sys
import types
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
h3 = pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")

from sparkstreamer.backends.minimax_h3.av_layout import (
    CLEAN_AUDIO_ROLE,
    NOISY_AUDIO_ROLE,
    audio_chunk_ids,
    audio_latents_for_chunks,
    audio_time_shift,
    audio_window_start,
    build_stage1_av_layout,
    pack_audio,
    unpack_audio,
)
from sparkstreamer.backends.minimax_h3.layout import (
    CLEAN_VIDEO_ROLE,
    CONDITION_ROLE,
    NOISY_VIDEO_ROLE,
)
from sparkstreamer.backends.minimax_h3.model import SparkARH3Transformer3DModel
from sparkstreamer.backends.minimax_h3.sgf_attention_av import (
    SparkARSGFAttentionAV,
    prepare_sgf_rotaries_av,
    sgf_attention_av,
)
from sparkstreamer.backends.minimax_h3.stage1_av import SparkARStage1SegmentedAVCore
from sparkstreamer.backends.minimax_h3.stage1_segmented import segment_cameras

LAG = 12
CHUNKS = 7
FRAMES = 5 * CHUNKS
HEADS = 2


@pytest.mark.parametrize(("chunks", "expected"), [(9, 243), (10, 271), (58, 1631)])
def test_tail_dropped_audio_counts(chunks, expected) -> None:
    assert audio_latents_for_chunks(chunks, lag_latents=LAG) == expected


def test_each_audio_latent_ends_lag_early_inside_its_chunk() -> None:
    layout = build_stage1_av_layout([1, 1, 2], 45, 48, 84, audio_lag_latents=LAG)
    sizes = np.diff(layout.audio_chunk_bounds) // 2
    assert sizes.tolist() == [16, 28, 29, 28, 28, 29, 28, 28, 29]
    j = np.arange(layout.num_audio_latents)
    chunk = audio_chunk_ids(layout.num_audio_latents, lag_latents=LAG)
    end = 3 * (j + 1 + LAG)
    assert (end <= 85 * (chunk + 1)).all()
    assert (end > 85 * chunk).all()
    assert [audio_window_start(f) for f in range(4)] == [0, 29, 57, 85]


def test_layout_rows_positions_and_packing() -> None:
    raw = build_stage1_av_layout([1, 1, 2], FRAMES, 4, 4, audio_lag_latents=LAG)
    region = raw.num_audio_region_rows
    assert region == 2 * audio_latents_for_chunks(CHUNKS, lag_latents=LAG)
    roles = raw.row_roles
    condition = len(raw.condition_indices)
    assert (roles[:condition] == CONDITION_ROLE).all()
    assert (roles[condition : condition + region] == CLEAN_AUDIO_ROLE).all()
    assert (roles[condition + region : condition + 2 * region] == NOISY_AUDIO_ROLE).all()
    assert raw.video_row_offset == condition + 2 * region == raw.clean_video_indices[0]
    assert (roles[raw.clean_video_indices] == CLEAN_VIDEO_ROLE).all()
    assert (roles[raw.noisy_video_indices] == NOISY_VIDEO_ROLE).all()
    positions = raw.position_ids[raw.clean_audio_indices]
    np.testing.assert_array_equal(positions, raw.position_ids[raw.noisy_audio_indices])
    np.testing.assert_array_equal(positions[:, 0], 3 + raw.audio_row_latent)
    stage1 = __import__(
        "sparkstreamer.backends.minimax_h3.layout", fromlist=["build_stage1_layout"]
    ).build_stage1_layout([1, 1, 2], FRAMES, 4, 4, 0)
    np.testing.assert_array_equal(
        raw.position_ids[raw.video_indices], stage1.position_ids[stage1.video_indices]
    )
    layout = raw.to("cpu")
    latents = torch.randn(1, 2, 32, raw.num_audio_latents, dtype=torch.float64)
    rows = pack_audio(latents, layout)
    assert torch.equal(unpack_audio(rows, layout), latents)
    channel, latent = np.divmod(raw.audio_row_order, raw.num_audio_latents)
    np.testing.assert_array_equal(latent, raw.audio_row_latent)
    assert torch.equal(rows[0, 5], latents[0, channel[5], :, latent[5]])


def _cameras(generator, dtype):
    rotation, _ = torch.linalg.qr(torch.randn(FRAMES, 3, 3, generator=generator, dtype=dtype))
    views = torch.eye(4, dtype=dtype).repeat(FRAMES, 1, 1)
    views[:, :3, :3] = rotation
    views[:, :3, 3] = 2.0 * torch.randn(FRAMES, 3, generator=generator, dtype=dtype)
    intrinsics = torch.eye(3, dtype=dtype).repeat(FRAMES, 1, 1)
    intrinsics[:, :2, :2] *= 1.0 + torch.rand(FRAMES, 1, 1, generator=generator, dtype=dtype)
    return views.unsqueeze(0), intrinsics.unsqueeze(0)


def _sdpa(query, key, value, mask=None):
    scores = torch.einsum("bqhd,bkhd->bhqk", query, key) * query.shape[-1] ** -0.5
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    return torch.einsum("bhqk,bkhd->bqhd", scores.softmax(dim=-1), value)


def _row_chunks(raw):
    chunks = raw.target_video_chunk_ids.copy()
    chunks[raw.clean_audio_indices] = raw.audio_row_chunk
    chunks[raw.noisy_audio_indices] = raw.audio_row_chunk
    latents = np.full(raw.sequence_length, -1, dtype=np.int64)
    latents[raw.clean_audio_indices] = raw.audio_row_latent
    latents[raw.noisy_audio_indices] = raw.audio_row_latent
    return chunks, latents


def _rule_mask(raw, *, unbounded_clean: bool, trim: bool) -> np.ndarray:
    roles = raw.row_roles
    chunks, latents = _row_chunks(raw)
    condition = roles == CONDITION_ROLE
    clean = (roles == CLEAN_VIDEO_ROLE) | (roles == CLEAN_AUDIO_ROLE)
    noisy = (roles == NOISY_VIDEO_ROLE) | (roles == NOISY_AUDIO_ROLE)
    delta = chunks[:, None] - chunks[None, :]
    clean_window = (delta >= 0) if unbounded_clean else ((delta >= 0) & (delta <= 5))
    mask = (
        condition[None, :]
        & np.ones_like(condition)[:, None]
        | (clean[:, None] & clean[None, :] & clean_window)
        | (noisy[:, None] & clean[None, :] & (delta >= 1) & (delta <= 5))
        | (noisy[:, None] & noisy[None, :] & (delta == 0))
    )
    mask[condition] = condition[None, :].repeat(condition.sum(), 0)
    if trim:
        first = np.maximum(0, chunks - 5)
        clean_audio_key = roles == CLEAN_AUDIO_ROLE
        start = np.array([audio_window_start(f) for f in first])
        early = (
            (~condition)[:, None]
            & clean_audio_key[None, :]
            & (chunks[None, :] == first[:, None])
            & (first[:, None] >= 1)
            & (latents[None, :] < start[:, None])
        )
        if unbounded_clean:
            early &= noisy[:, None]
        mask &= ~early
    return mask


@pytest.fixture
def single_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _layout():
    raw = build_stage1_av_layout([1, 1, 2], FRAMES, 4, 4, audio_lag_latents=LAG)
    return raw, raw.to("cpu")


def _inputs(dtype, sequence):
    generator = torch.Generator().manual_seed(0)
    shape = (1, sequence, HEADS, 128)
    q, k, v = (
        torch.randn(shape, generator=generator, dtype=dtype).requires_grad_() for _ in range(3)
    )
    views, intrinsics = _cameras(generator, torch.float32)
    weight = torch.randn(shape, generator=generator, dtype=dtype)
    return q, k, v, views, intrinsics, weight


def _dense(q, k, v, layout, rope, views, intrinsics, positions, mask):
    rotary = rope(positions)
    q = h3._apply_rotary_emb(q, *rotary)
    k = h3._apply_rotary_emb(k, *rotary)
    q, k, v, apply_output, _ = SparkARH3Transformer3DModel._prepare_prope(
        query=q,
        key=k,
        value=v,
        fused_prope=True,
        prope_token_indices=layout.camera_video_indices,
        prope_frame_ids=layout.camera_frame_ids,
        cam_viewmats=views,
        cam_K=intrinsics,
        prope_kwargs=None,
    )
    output = _sdpa(q, k, v, torch.from_numpy(mask))
    return apply_output(output.transpose(1, 2)).transpose(1, 2)


def _segmented(q, k, v, layout, rope, views, intrinsics, **modes):
    viewmats, camera_K = segment_cameras(layout, views, intrinsics, layout.camera_frame_ids)
    control = SparkARSGFAttentionAV(layout, viewmats, camera_K, "replay", num_chunks=CHUNKS, **modes)
    control = prepare_sgf_rotaries_av(control, rope)
    return sgf_attention_av(
        q, k, v, control=control, layer=0, apply_rotary=h3._apply_rotary_emb, attend=_sdpa
    )


@pytest.mark.parametrize(
    ("history", "rule"), [("unbounded", "none"), ("unbounded", "time_trim"), ("window", "time_trim")]
)
@pytest.mark.usefixtures("single_thread")
def test_absolute_segmentation_matches_the_dense_rule_mask(history, rule) -> None:
    raw, layout = _layout()
    rope = h3.MiniMaxH3RotaryPosEmbed()
    q, k, v, views, intrinsics, weight = _inputs(torch.float64, layout.sequence_length)
    mask = _rule_mask(raw, unbounded_clean=history == "unbounded", trim=rule == "time_trim")
    expected = _dense(q, k, v, layout, rope, views, intrinsics, layout.position_ids, mask)
    expected_grads = torch.autograd.grad((expected * weight).sum(), (q, k, v))
    actual = _segmented(
        q, k, v, layout, rope, views, intrinsics,
        position_mode="absolute", clean_history=history, audio_window_rule=rule,
    )
    actual_grads = torch.autograd.grad((actual * weight).sum(), (q, k, v))
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    for got, want in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-10, atol=1e-10)


@pytest.mark.usefixtures("single_thread")
def test_local_window_equals_dense_attention_at_window_shifted_positions() -> None:
    raw, layout = _layout()
    rope = h3.MiniMaxH3RotaryPosEmbed()
    q, k, v, views, intrinsics, _ = _inputs(torch.float64, layout.sequence_length)
    mask = _rule_mask(raw, unbounded_clean=False, trim=True)
    chunks, _ = _row_chunks(raw)
    with torch.no_grad():
        actual = _segmented(
            q, k, v, layout, rope, views, intrinsics,
            position_mode="local", clean_history="window", audio_window_rule="time_trim",
        )
        expected = torch.empty_like(actual)
        condition = len(raw.condition_indices)
        expected[:, :condition] = _dense(
            q, k, v, layout, rope, views, intrinsics, layout.position_ids, mask
        )[:, :condition]
        for first in sorted({max(0, c - 5) for c in range(CHUNKS)}):
            positions = layout.position_ids.clone()
            positions[condition:, 0] -= audio_time_shift(first)
            rows = np.flatnonzero((chunks >= 0) & (np.maximum(0, chunks - 5) == first))
            out = _dense(q, k, v, layout, rope, views, intrinsics, positions, mask)
            expected[:, rows] = out[:, rows]
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("checkpointed", [False, True])
@pytest.mark.parametrize(
    "modes",
    [dict(position_mode="absolute", clean_history="unbounded"), dict(position_mode="local", clean_history="window")],
)
def test_av_chunk_zero_is_dense_and_later_chunks_use_rola(modes, checkpointed) -> None:
    from sparkstreamer.backends.minimax_h3.rola import SparkARRoLa, SparkARRoLaConfig

    _, layout = _layout()
    q, k, v, views, intrinsics, _ = _inputs(torch.float64, layout.sequence_length)
    viewmats, camera_K = segment_cameras(layout, views, intrinsics, layout.camera_frame_ids)
    control = prepare_sgf_rotaries_av(
        SparkARSGFAttentionAV(layout, viewmats, camera_K, "replay", num_chunks=CHUNKS,
                         rola_checkpoint=checkpointed, **modes),
        h3.MiniMaxH3RotaryPosEmbed(),
    )
    rola = SparkARRoLa(128, HEADS, SparkARRoLaConfig(topk_ratio=0.2, block_size=16, sparse_kernel="reference"),
                  dtype=torch.float64)
    calls = []
    hook = rola.register_forward_pre_hook(
        lambda module, args, kwargs: calls.append(kwargs["current_key_start"] - kwargs["prefix_rows"]),
        with_kwargs=True,
    )
    dense = sgf_attention_av(q, k, v, control=control, layer=0, apply_rotary=h3._apply_rotary_emb, attend=_sdpa)
    actual = sgf_attention_av(
        q, k, v, control=control, layer=0, apply_rotary=h3._apply_rotary_emb, attend=_sdpa, rola=rola,
    )
    hook.remove()
    chunk_rows = 5 * layout.rows_per_video_frame
    history = [i if modes["clean_history"] == "unbounded" else min(i, 5) for i in range(1, CHUNKS)]
    assert calls == [i * chunk_rows for i in history] + [min(i, 5) * chunk_rows for i in range(1, CHUNKS)]
    audio_rows = layout.audio_chunk_bounds[1]
    first_rows = torch.cat((
        layout.clean_video_indices[:chunk_rows], layout.noisy_video_indices[:chunk_rows],
        layout.clean_audio_indices[:audio_rows], layout.noisy_audio_indices[:audio_rows],
    ))
    torch.testing.assert_close(actual[:, first_rows], dense[:, first_rows], rtol=0, atol=1e-12)  # dense vs sparse kernels differ only in float64 summation order
    torch.testing.assert_close(actual[:, layout.audio_indices], dense[:, layout.audio_indices], rtol=0, atol=1e-12)  # dense vs sparse kernels differ only in float64 summation order
    assert not torch.allclose(actual[:, layout.video_indices], dense[:, layout.video_indices])
    expected_grads = torch.autograd.grad(dense[:, first_rows].sum(), (q, k, v))
    actual_grads = torch.autograd.grad(actual[:, first_rows].sum(), (q, k, v))
    for got, want in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=1e-12)  # dense vs sparse kernels differ only in float64 summation order


def test_av_replay_dense_chunks_two_keeps_chunks_zero_and_one_dense() -> None:
    from sparkstreamer.backends.minimax_h3.rola import SparkARRoLa, SparkARRoLaConfig

    _, layout = _layout()
    q, k, v, views, intrinsics, _ = _inputs(torch.float64, layout.sequence_length)
    viewmats, camera_K = segment_cameras(layout, views, intrinsics, layout.camera_frame_ids)
    control = prepare_sgf_rotaries_av(
        SparkARSGFAttentionAV(layout, viewmats, camera_K, "replay", num_chunks=CHUNKS,
                         position_mode="local", clean_history="window"),
        h3.MiniMaxH3RotaryPosEmbed(),
    )
    config = SparkARRoLaConfig(topk_ratio=0.2, block_size=16, sparse_kernel="reference", dense_chunks=2)
    rola = SparkARRoLa(128, HEADS, config, dtype=torch.float64)
    dense = sgf_attention_av(q, k, v, control=control, layer=0, apply_rotary=h3._apply_rotary_emb, attend=_sdpa)
    actual = sgf_attention_av(
        q, k, v, control=control, layer=0, apply_rotary=h3._apply_rotary_emb, attend=_sdpa, rola=rola,
    )
    chunk_rows = 5 * layout.rows_per_video_frame
    first = torch.cat((layout.clean_video_indices[: 2 * chunk_rows], layout.noisy_video_indices[: 2 * chunk_rows]))
    third = torch.cat((
        layout.clean_video_indices[2 * chunk_rows : 3 * chunk_rows],
        layout.noisy_video_indices[2 * chunk_rows : 3 * chunk_rows],
    ))
    torch.testing.assert_close(actual[:, first], dense[:, first], rtol=0, atol=1e-12)  # dense vs sparse kernels differ only in float64 summation order
    torch.testing.assert_close(actual[:, layout.audio_indices], dense[:, layout.audio_indices], rtol=0, atol=1e-12)  # dense vs sparse kernels differ only in float64 summation order
    assert not torch.allclose(actual[:, third], dense[:, third])


def _flash_stub(monkeypatch):
    def flash_attn_func(q, k, v, dropout_p=0.0, causal=False, deterministic=False):
        assert dropout_p == 0.0 and not causal
        return _sdpa(q, k, v)

    monkeypatch.setitem(sys.modules, "flash_attn", types.SimpleNamespace(flash_attn_func=flash_attn_func))


def _tiny_model(*, rola: bool = False, dense_chunks: int = 1):
    torch.manual_seed(0)
    model = SparkARH3Transformer3DModel.from_config(
        {
            "num_attention_heads": HEADS,
            "attention_head_dim": 128,
            "hidden_size": 128 * HEADS,
            "num_layers": 2,
            "num_refiner_layers": 1,
            "ffn_dim": 512,
            "in_channels": 24,
            "audio_in_channels": 32,
            "patch_size": [1, 2, 2],
            "text_dim": 64,
            "freq_dim": 256,
            "time_embed_hidden_dim": 128 * HEADS,
            "time_embed_dim": 128,
            "rope_freq_dim": 16,
        }
    )
    with torch.no_grad():
        for parameter in model.parameters():
            if not parameter.any():
                parameter.normal_(0.0, 0.02)
    if rola:
        from sparkstreamer.backends.minimax_h3.rola import SparkARRoLaConfig, attach_h3_rola

        torch.manual_seed(1)
        for module in attach_h3_rola(model, SparkARRoLaConfig(topk_ratio=0.25, sparse_kernel="dense_masked", dense_chunks=dense_chunks),
        ):
            with torch.no_grad():
                module.gate_proj.weight.normal_(0.0, 0.05)
    model.set_attention_backend("native")
    return model


class _TinyAVCore(SparkARStage1SegmentedAVCore):
    latent_grid = (45, 8, 8)


def _core(model, **train):
    silence = torch.zeros(2, 32, 263)
    cfg = {
        "objective": "flow_matching",
        "flow_matching": {"time_sampling": "uniform"},
        "audio_lag_latents": LAG,
        "audio_loss_weight": 1.0,
        **train,
    }
    return _TinyAVCore(model, silence, torch.device("cpu"), cfg)


def _batch(seed: int = 0, *, present: bool = True):
    generator = torch.Generator().manual_seed(seed)
    rotation, _ = torch.linalg.qr(torch.randn(47, 3, 3, generator=generator))
    views = torch.eye(4).repeat(47, 1, 1)
    views[:, :3, :3] = rotation
    views[:, :3, 3] = torch.randn(47, 3, generator=generator)
    return SimpleNamespace(
        target_latents=torch.randn(24, 47, 8, 8, generator=generator),
        anchor_latents=torch.randn(24, 1, 8, 8, generator=generator),
        prompt_embeds=torch.randn(6, 64, generator=generator),
        text_token_tags=torch.tensor([1, 1, 1, 0, 0, 1]),
        camera_viewmats=views,
        camera_K=torch.eye(3).repeat(47, 1, 1),
        audio_latents=torch.randn(2, 32, 263, generator=generator),
        audio_present=present,
    )


def _model_rows(core, batch, seed=0):
    layout = core.layout(batch.text_token_tags)
    generator = torch.Generator().manual_seed(seed)
    video = torch.randn(1, layout.video_indices.numel(), 96, generator=generator)
    audio = torch.randn(1, 2 * layout.num_audio_region_rows, 32, generator=generator)
    return layout, video, audio


def _forward(core, batch, layout, video, audio):
    from sparkstreamer.backends.minimax_h3.av_layout import build_stage1_av_row_timesteps

    views, intrinsics, frame_ids = core._camera(batch, layout)
    times, indices = build_stage1_av_row_timesteps(
        layout, torch.tensor(0.4), torch.tensor(0.6), device="cpu"
    )
    with torch.no_grad():
        return core.model(
            hidden_states=video,
            audio_hidden_states=audio,
            encoder_hidden_states=batch.prompt_embeds.unsqueeze(0),
            timestep=times,
            timestep_indices=indices,
            fused_prope=True,
            packed_sequence_parallel=False,
            **core.attention_inputs(layout, views, intrinsics, frame_ids),
            return_dict=False,
            **layout.transformer_kwargs(),
        )


def _chunk_masks(layout):
    video_chunks = layout.target_video_chunk_ids.index_select(0, layout.video_indices)
    audio_chunks = torch.cat((layout.audio_row_chunk, layout.audio_row_chunk))
    video_noisy = torch.zeros_like(video_chunks, dtype=torch.bool)
    video_noisy[layout.noisy_video_output_slice] = True
    audio_noisy = torch.zeros_like(audio_chunks, dtype=torch.bool)
    audio_noisy[layout.noisy_audio_output_slice] = True
    return video_chunks, audio_chunks, video_noisy, audio_noisy


@pytest.mark.parametrize("rola", [False, True])
def test_future_chunks_never_reach_earlier_outputs(monkeypatch, rola) -> None:
    _flash_stub(monkeypatch)
    core = _core(_tiny_model(rola=rola).eval())
    batch = _batch()
    layout, video, audio = _model_rows(core, batch)
    base_video, base_audio = _forward(core, batch, layout, video, audio)
    video_chunks, audio_chunks, _, _ = _chunk_masks(layout)
    cut = 6
    for c in (2, cut):
        future_v = video_chunks > c
        future_a = audio_chunks > c
        v2, a2 = video.clone(), audio.clone()
        v2[:, future_v] += 100.0 * torch.randn_like(v2[:, future_v])
        a2[:, future_a] = 1e3
        out_v, out_a = _forward(core, batch, layout, v2, a2)
        past_v = (video_chunks <= c) & (video_chunks >= 0)
        assert torch.equal(out_v[:, past_v], base_video[:, past_v])
        assert torch.equal(out_v[:, video_chunks < 0], base_video[:, video_chunks < 0])
        assert torch.equal(out_a[:, audio_chunks <= c], base_audio[:, audio_chunks <= c])


def test_noisy_audio_and_video_of_a_chunk_denoise_jointly(monkeypatch) -> None:
    _flash_stub(monkeypatch)
    core = _core(_tiny_model().eval())
    batch = _batch()
    layout, video, audio = _model_rows(core, batch)
    base_video, base_audio = _forward(core, batch, layout, video, audio)
    video_chunks, audio_chunks, video_noisy, audio_noisy = _chunk_masks(layout)
    chunk = 3
    v2 = video.clone()
    v2[:, video_noisy & (video_chunks == chunk)] += 1.0
    _, out_a = _forward(core, batch, layout, v2, audio)
    assert not torch.equal(out_a[:, audio_noisy & (audio_chunks == chunk)], base_audio[:, audio_noisy & (audio_chunks == chunk)])
    assert torch.equal(out_a[:, ~audio_noisy], base_audio[:, ~audio_noisy])
    a2 = audio.clone()
    a2[:, audio_noisy & (audio_chunks == chunk)] += 1.0
    out_v, _ = _forward(core, batch, layout, video, a2)
    rows = video_noisy & (video_chunks == chunk)
    assert not torch.equal(out_v[:, rows], base_video[:, rows])
    assert torch.equal(out_v[:, ~video_noisy], base_video[:, ~video_noisy])


def test_forward_losses_train_audio_and_mask_absent_samples(monkeypatch) -> None:
    _flash_stub(monkeypatch)
    model = _tiny_model()
    core = _core(model)
    parts = core.forward_losses(_batch(), noise_seed=7)
    assert torch.isfinite(parts.total) and parts.audio_present
    assert parts.audio > 0
    torch.testing.assert_close(parts.total, parts.video + parts.audio)
    parts.total.backward()
    assert model.audio_proj_out.weight.grad.abs().sum() > 0
    again = core.forward_losses(_batch(), noise_seed=7)
    assert torch.equal(again.total, parts.total)

    model.zero_grad(set_to_none=True)
    absent = core.forward_losses(_batch(present=False), noise_seed=7)
    assert absent.audio_present is False and float(absent.audio) == 0.0
    absent.total.backward()
    grad = model.audio_proj_out.weight.grad
    assert grad is not None and grad.abs().sum() == 0
    torch.testing.assert_close(
        core.forward_loss(_batch(), noise_seed=7, noise_level=0.5),
        core.forward_losses(_batch(), noise_seed=7, noise_level=0.5).video,
    )


def test_rola_chunk_checkpoint_keeps_losses_and_gradients(monkeypatch) -> None:
    _flash_stub(monkeypatch)
    results = []
    for checkpointed in (False, True):
        model = _tiny_model(rola=True)
        core = _core(model, rola_chunk_checkpoint=checkpointed)
        parts = core.forward_losses(_batch(), noise_seed=3)
        parts.total.backward()
        grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        results.append((parts.total.detach(), grads))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    assert results[0][1].keys() == results[1][1].keys()
    for name, grad in results[0][1].items():
        torch.testing.assert_close(results[1][1][name], grad, rtol=1e-5, atol=1e-7)


ANYFLOW = {
    "objective": "anyflow_forward_map",
    "anyflow_gate": 0.25,
    "finite_difference_epsilon": 5.0,
    "diffusion_ratio": 0.5,
    "consistency_ratio": 0.25,
}
FROZEN = {**ANYFLOW, "anyflow_av": {"coupling": "frozen"}}
JOINT = {**ANYFLOW, "anyflow_av": {"coupling": "joint"}}


def _anyflow_model(model=None):
    model = _tiny_model() if model is None else model
    model.enable_anyflow(0.25)
    return model


def test_av_row_time_pairs_put_r_on_the_noisy_video_only() -> None:
    from sparkstreamer.backends.minimax_h3.av_layout import (
        build_stage1_av_row_time_pairs,
        build_stage1_av_row_timesteps,
    )

    _, layout = _layout()
    video_t, video_r, audio_t = torch.tensor(0.3), torch.tensor(0.7), torch.tensor(0.6)
    times, targets, indices = build_stage1_av_row_time_pairs(layout, video_t, video_r, audio_t, device="cpu")
    plain, plain_indices = build_stage1_av_row_timesteps(layout, video_t, audio_t, device="cpu")
    t_rows, r_rows = times[indices], targets[indices]
    assert torch.equal(t_rows, plain[plain_indices])
    noisy = torch.zeros(layout.sequence_length, dtype=torch.bool)
    noisy[layout.noisy_video_indices] = True
    assert bool((r_rows[noisy] == video_r).all())
    assert torch.equal(r_rows[~noisy], t_rows[~noisy])
    same_t, same_r, same_indices = build_stage1_av_row_time_pairs(layout, video_t, video_t, audio_t, device="cpu")
    assert torch.equal(same_t, same_r) and torch.equal(same_t[same_indices], plain[plain_indices])
    audio_r = torch.tensor(0.9)
    times, targets, indices = build_stage1_av_row_time_pairs(
        layout, video_t, video_r, audio_t, audio_r_timestep=audio_r, device="cpu"
    )
    t_rows, r_rows = times[indices], targets[indices]
    audio = torch.zeros(layout.sequence_length, dtype=torch.bool)
    audio[layout.noisy_audio_indices] = True
    assert torch.equal(t_rows, plain[plain_indices])
    assert bool((r_rows[audio] == audio_r).all()) and bool((r_rows[noisy] == video_r).all())
    assert torch.equal(r_rows[~(noisy | audio)], t_rows[~(noisy | audio)])


def test_frozen_anyflow_diffusion_branch_is_the_gaussian_weighted_validation_loss(monkeypatch) -> None:
    import sparkstreamer.backends.minimax_h3.anyflow_loss as anyflow_loss
    from sparkstreamer.training.anyflow import gaussian_timestep_weights

    _flash_stub(monkeypatch)
    core = _core(_anyflow_model(), **{**FROZEN, "diffusion_ratio": 1.0, "consistency_ratio": 0.0})
    seen = {}
    real = anyflow_loss.h3_anyflow_v15_loss

    def spy(velocity, clean, noise, sigma_t, sigma_r, is_diffusion, **options):
        seen.update(sigma_t=sigma_t, sigma_r=sigma_r, is_diffusion=is_diffusion, options=options)
        return real(velocity, clean, noise, sigma_t, sigma_r, is_diffusion, **options)

    monkeypatch.setattr(anyflow_loss, "h3_anyflow_v15_loss", spy)
    parts = core.forward_losses(_batch(), noise_seed=7)
    assert bool(seen["is_diffusion"].all()) and torch.equal(seen["sigma_t"], seen["sigma_r"])
    assert seen["options"]["epsilon"] == 5.0 and seen["options"]["shift"] == 12.0
    with torch.no_grad():
        plain = core.forward_losses(_batch(), noise_seed=7, noise_level=float(seen["sigma_t"]))
    weight = gaussian_timestep_weights(seen["sigma_t"] * 1000, shift=12.0).reshape(())
    torch.testing.assert_close(parts.video.detach(), weight * plain.video, rtol=1e-4, atol=1e-7)
    torch.testing.assert_close(parts.audio.detach(), plain.audio, rtol=1e-4, atol=1e-7)
    torch.testing.assert_close(parts.total, parts.video + parts.audio)


def test_frozen_anyflow_feeds_r_to_the_noisy_video_and_trains_audio(monkeypatch) -> None:
    _flash_stub(monkeypatch)
    model = _anyflow_model()
    core = _core(model, **FROZEN)
    calls = []

    def spy(**kwargs):
        calls.append((torch.is_grad_enabled(), kwargs["timestep"], kwargs["r_timestep"], kwargs["timestep_indices"]))
        return model(**kwargs)

    core.model = spy
    batch = _batch()
    layout = core.layout(batch.text_token_tags)
    parts = core.forward_losses(batch, noise_seed=7)
    assert [grad for grad, *_ in calls] == [False, False, False, True]
    noisy = torch.zeros(layout.sequence_length, dtype=torch.bool)
    noisy[layout.noisy_video_indices] = True
    for _, times, targets, indices in calls:
        t_rows, r_rows = times[indices], targets[indices]
        assert torch.equal(r_rows[~noisy], t_rows[~noisy])
        assert r_rows[noisy].unique().numel() == 1 and t_rows[noisy].unique().numel() == 1
    _, times, targets, indices = calls[-1]
    assert bool((targets[indices][noisy] > times[indices][noisy]).all())
    assert torch.isfinite(parts.total) and parts.audio > 0
    torch.testing.assert_close(parts.total, parts.video + parts.audio)
    parts.total.backward()
    assert model.audio_proj_out.weight.grad.abs().sum() > 0
    again = core.forward_losses(batch, noise_seed=7)
    assert torch.equal(again.total, parts.total)
    with pytest.raises(ValueError, match="video_r / audio_r require"):
        _core(_tiny_model()).replay_forward(*([None] * 12), video_r=torch.tensor(0.5))


def test_frozen_anyflow_validation_and_sampling_equal_the_plain_model_at_r_equals_t(monkeypatch) -> None:
    import copy

    _flash_stub(monkeypatch)
    plain_model = _tiny_model().eval()
    anyflow_model = _anyflow_model(copy.deepcopy(plain_model))
    silence = torch.zeros(2, 32, 263)
    plain = _TinyAVSampleCore(plain_model, silence, torch.device("cpu"), {
        "objective": "flow_matching", "flow_matching": {"time_sampling": "uniform", "weighting": "none"},
        "audio_lag_latents": LAG,
    })
    flow = _TinyAVSampleCore(anyflow_model, silence, torch.device("cpu"), {**FROZEN, "audio_lag_latents": LAG})
    batch = _batch()
    with torch.no_grad():
        for level in (0.5, 0.92):
            expected = plain.forward_losses(batch, noise_seed=5, noise_level=level, audio_loss_weight=1.0)
            actual = flow.forward_losses(batch, noise_seed=5, noise_level=level, audio_loss_weight=1.0)
            torch.testing.assert_close(actual.video, expected.video, rtol=1e-5, atol=1e-7)
            torch.testing.assert_close(actual.audio, expected.audio, rtol=1e-5, atol=1e-7)
        video, audio = flow.generate(batch, noise_seed=11, num_inference_steps=4)
        expected_video, expected_audio = plain.generate(batch, noise_seed=11, num_inference_steps=4)
    torch.testing.assert_close(video, expected_video, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(audio, expected_audio, rtol=1e-4, atol=1e-5)


def _shift(u, s):
    return s * u / (1 + (s - 1) * u)


def _unshift(sigma, s):
    return sigma / (s - (s - 1) * sigma)


class _GaussianFlow:

    def __init__(self, *, audio_shift=3.0):
        self.cov = torch.tensor([[1.0, 0.3, 0.7], [0.3, 0.8, 0.5], [0.7, 0.5, 1.2]], dtype=torch.float64)
        self.audio_shift = audio_shift

    def sigmas(self, u):
        sv, sa = _shift(u, 12.0), _shift(u, self.audio_shift)
        return torch.stack((sv, sv, sa), -1)

    def velocity(self, x, u):
        s = self.sigmas(u)
        c = 1 - s
        cov_x = c[:, :, None] * self.cov * c[:, None, :] + torch.diag_embed(s.square())
        gain = torch.diag_embed(s) - self.cov[None] * c[:, None, :]
        return (gain @ torch.linalg.solve(cov_x, x[..., None]))[..., 0]

    def flow(self, x, u, w, steps=200):
        def rate(x, u):
            ds = torch.stack(
                (12 / (1 + 11 * u) ** 2,) * 2 + (self.audio_shift / (1 + (self.audio_shift - 1) * u) ** 2,), -1
            )
            return ds * self.velocity(x, u)

        h = (w - u) / steps
        for k in range(steps):
            uk = u + k * h
            k1 = rate(x, uk)
            k2 = rate(x + 0.5 * h[:, None] * k1, uk + 0.5 * h)
            k3 = rate(x + 0.5 * h[:, None] * k2, uk + 0.5 * h)
            k4 = rate(x + h[:, None] * k3, uk + h)
            x = x + h[:, None] / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return x

    def average_velocity(self, x, u, w):
        same = (u - w).abs() < 1e-12
        end = self.flow(x, u, torch.where(same, u - 1e-3, w))
        span = self.sigmas(u) - self.sigmas(w)
        average = (x - end) / torch.where(same[:, None], torch.ones_like(span), span)
        return torch.where(same[:, None], self.velocity(x, u), average)

    def model(self, *, instantaneous=False):

        def call(video, audio, t_v, r_v, t_a, r_a):
            u = _unshift(1 - t_v.double(), 12.0)
            w = _unshift(1 - r_v.double(), 12.0)
            x = torch.cat((video.double(), audio.double()), -1)
            U = self.velocity(x, u) if instantaneous else self.average_velocity(x, u, w)
            return -U[:, :2].float(), -U[:, 2:].float()

        return call

    def samples(self, u, generator):
        n = u.numel()
        x0 = torch.randn(n, 3, generator=generator, dtype=torch.float64) @ torch.linalg.cholesky(self.cov).T
        eps = torch.randn(n, 3, generator=generator, dtype=torch.float64)
        s = self.sigmas(u)
        x = (1 - s) * x0 + s * eps
        v = self.velocity(x, u)
        clean, noise = x - s * v, x + (1 - s) * v
        return clean.float(), noise.float()


def _joint_loss(flow, model, t, r, generator, **options):
    from sparkstreamer.backends.minimax_h3.anyflow_loss import h3_anyflow_v15_av_loss

    clean, noise = flow.samples(t.double(), generator)
    return h3_anyflow_v15_av_loss(
        model,
        clean[:, :2],
        noise[:, :2],
        clean[:, 2:],
        noise[:, 2:],
        t,
        r,
        torch.zeros(t.numel(), dtype=torch.bool),
        torch.ones(t.numel(), dtype=torch.bool),
        epsilon=5.0,
        **options,
    )


def test_joint_av_anyflow_identity_holds_for_the_exact_joint_flow_map() -> None:
    generator = torch.Generator().manual_seed(0)
    t = 0.05 + 0.85 * torch.rand(48, generator=generator)
    r = torch.where(torch.arange(48) % 3 == 0, torch.zeros(48), t * torch.rand(48, generator=generator))
    flow = _GaussianFlow()
    exact = _joint_loss(flow, flow.model(), t, r, torch.Generator().manual_seed(1))
    scale = _joint_loss(flow, flow.model(instantaneous=True), t, r, torch.Generator().manual_seed(1))
    assert float(scale.video_residual.mean()) > 1e-2 and float(scale.audio_residual.mean()) > 1e-2
    assert float(exact.video_residual.max()) < 1e-3 * float(scale.video_residual.mean())
    assert float(exact.audio_residual.max()) < 1e-3 * float(scale.audio_residual.mean())
    wrong = _GaussianFlow(audio_shift=12.0)
    off_path = _joint_loss(flow, wrong.model(), t, r, torch.Generator().manual_seed(1))
    assert float(off_path.audio_residual.mean()) > 100 * float(exact.audio_residual.mean())


def test_joint_av_video_term_is_the_released_loss_when_video_ignores_audio() -> None:
    from sparkstreamer.backends.minimax_h3.anyflow_loss import h3_anyflow_v15_av_loss, h3_anyflow_v15_loss
    from sparkstreamer.training.anyflow import apply_timestep_shift

    generator = torch.Generator().manual_seed(3)
    weight_v = torch.randn(6, 6, generator=generator) * 0.3
    weight_a = torch.randn(4, 4, generator=generator) * 0.3

    def video_velocity(video, t, r):
        return video @ weight_v * (1 + 0.3 * t[:, None]) + 0.2 * r[:, None]

    def model(video, audio, t_v, r_v, t_a, r_a):
        audio_out = audio @ weight_a * (1 + t_a[:, None] - r_a[:, None]) + video[:, :4].mean(1, keepdim=True)
        return video_velocity(video, t_v, r_v), audio_out

    t = torch.rand(8, generator=generator)
    r = t * torch.rand(8, generator=generator)
    r[:3] = t[:3]
    is_diffusion = torch.arange(8) < 3
    clean_v, noise_v = torch.randn(8, 6, generator=generator), torch.randn(8, 6, generator=generator)
    clean_a, noise_a = torch.randn(8, 4, generator=generator), torch.randn(8, 4, generator=generator)
    joint = h3_anyflow_v15_av_loss(
        model, clean_v, noise_v, clean_a, noise_a, t, r, is_diffusion, torch.ones(8, dtype=torch.bool), epsilon=5.0
    )
    released = h3_anyflow_v15_loss(
        video_velocity,
        clean_v,
        noise_v,
        apply_timestep_shift(t, 12.0),
        apply_timestep_shift(r, 12.0),
        is_diffusion,
        epsilon=5.0,
        shift=12.0,
    )
    torch.testing.assert_close(joint.video, released, rtol=0, atol=0)
    assert torch.isfinite(joint.audio) and joint.audio > 0


def _record_calls(core, model):
    calls = []

    def spy(**kwargs):
        calls.append(
            {
                "grad": torch.is_grad_enabled(),
                "t": kwargs["timestep"][kwargs["timestep_indices"]],
                "r": kwargs["r_timestep"][kwargs["timestep_indices"]],
                "audio": kwargs["audio_hidden_states"].detach().clone(),
            }
        )
        return model(**kwargs)

    core.model = spy
    return calls


def test_joint_core_pairs_moves_and_targets_the_audio(monkeypatch) -> None:
    from sparkstreamer.backends.minimax_h3.anyflow_av_config import paired_audio_sigma
    from sparkstreamer.training.anyflow import bounded_difference_timesteps

    _flash_stub(monkeypatch)
    model = _anyflow_model()
    core = _core(model, **JOINT)
    calls = _record_calls(core, model)
    batch = _batch()
    layout = core.layout(batch.text_token_tags)
    parts = core.forward_losses(batch, noise_seed=7)
    assert [call["grad"] for call in calls] == [False, False, False, True]
    video, audio = layout.noisy_video_indices, layout.noisy_audio_indices
    diagonal, plus, minus, prediction = calls
    sigma_v, sigma_a = 1 - float(diagonal["t"][video][0]), 1 - float(diagonal["t"][audio][0])
    assert sigma_a == pytest.approx(paired_audio_sigma(sigma_v), rel=1e-5)
    for call in calls:
        assert call["t"][video].unique().numel() == 1 and call["t"][audio].unique().numel() == 1
    assert float(prediction["r"][video][0]) > float(prediction["t"][video][0])
    assert float(prediction["r"][audio][0]) > float(prediction["t"][audio][0])
    raw_r = (1 - float(prediction["r"][video][0])) * 1000
    expected_plus, expected_minus = bounded_difference_timesteps(
        torch.tensor([sigma_v * 1000]), torch.tensor([raw_r]), epsilon=5.0
    )
    for call, expected in ((plus, expected_plus), (minus, expected_minus)):
        sigma_v_window = 1 - float(call["t"][video][0])
        assert sigma_v_window * 1000 == pytest.approx(float(expected), abs=1e-3)
        assert 1 - float(call["t"][audio][0]) == pytest.approx(paired_audio_sigma(sigma_v_window), rel=1e-4)
    noisy_audio = layout.noisy_audio_output_slice
    assert not torch.equal(plus["audio"][:, noisy_audio], minus["audio"][:, noisy_audio])
    assert torch.equal(prediction["audio"][:, noisy_audio], diagonal["audio"][:, noisy_audio])
    assert parts.diagnostics["sample_type"] == 2 and parts.diagnostics["audio_present"]
    assert torch.isfinite(parts.total) and parts.audio > 0
    torch.testing.assert_close(parts.total, parts.video + parts.audio)
    parts.total.backward()
    assert model.audio_proj_out.weight.grad.abs().sum() > 0


def test_joint_core_keeps_silent_audio_fixed(monkeypatch) -> None:
    _flash_stub(monkeypatch)
    model = _anyflow_model()
    core = _core(model, **JOINT)
    calls = _record_calls(core, model)
    batch = _batch(present=False)
    layout = core.layout(batch.text_token_tags)
    parts = core.forward_losses(batch, noise_seed=7)
    audio = layout.noisy_audio_indices
    for call in calls:
        assert torch.equal(call["r"][audio], call["t"][audio])
        assert torch.equal(call["audio"], calls[0]["audio"])
    assert float(parts.audio) == 0.0 and parts.audio_present is False


def test_joint_run_trains_the_frozen_form_during_its_warm_up(monkeypatch) -> None:
    _flash_stub(monkeypatch)
    model = _anyflow_model()
    warm = _core(model, **{**ANYFLOW, "anyflow_av": {"coupling": "joint", "frozen_warmup_steps": 2}})
    frozen = _core(model, **FROZEN)
    with torch.no_grad():
        for step in (0, 1):
            warm.set_training_step(step)
            first = warm.forward_losses(_batch(), noise_seed=7)
            assert first.diagnostics is None
            assert torch.equal(first.total, frozen.forward_losses(_batch(), noise_seed=7).total)
        warm.set_training_step(2)
        joint = warm.forward_losses(_batch(), noise_seed=7)
    assert joint.diagnostics is not None and not torch.equal(joint.total, first.total)


def test_joint_validation_scores_audio_on_the_paired_path(monkeypatch) -> None:
    from sparkstreamer.backends.minimax_h3.anyflow_av_config import paired_audio_sigma

    _flash_stub(monkeypatch)
    model = _anyflow_model()
    for options, paired in ((JOINT, True), (FROZEN, False)):
        core = _core(model, **options)
        calls = _record_calls(core, model)
        layout = core.layout(_batch().text_token_tags)
        with torch.no_grad():
            core.forward_losses(_batch(), noise_seed=5, noise_level=0.8)
        (call,) = calls
        sigma_a = 1 - float(call["t"][layout.noisy_audio_indices][0])
        assert (sigma_a == pytest.approx(paired_audio_sigma(0.8), rel=1e-5)) is paired
        assert torch.equal(call["r"], call["t"])


def test_joint_core_samples_with_flow_map_jumps_on_the_path(monkeypatch) -> None:
    import sparkstreamer.backends.minimax_h3.sgf_rollout_av as rollout_module
    from sparkstreamer.backends.minimax_h3.anyflow_av_config import paired_audio_sigma

    _flash_stub(monkeypatch)
    model = _anyflow_model().eval()
    core = _TinyAVSampleCore(model, torch.zeros(2, 32, 263), torch.device("cpu"), {**JOINT, "audio_lag_latents": LAG})
    assert core.sample_solver == "chunk_flowmap"
    video, audio = core.generate(_batch(), noise_seed=11, num_inference_steps=4)
    assert video.shape == (1, 24, 47, 8, 8) and audio.shape == (2, 32, 263)
    assert torch.isfinite(video).all() and torch.isfinite(audio).all()
    again, _ = core.generate(_batch(), noise_seed=11, num_inference_steps=4)
    assert torch.equal(again, video)

    real = rollout_module.av_rollout_forward
    seen = []

    def spy(student, inputs, chunk, video, audio, video_t, audio_t, cache, **options):
        seen.append((chunk, float(video_t), float(audio_t), options))
        return real(student, inputs, chunk, video, audio, video_t, audio_t, cache, **options)

    monkeypatch.setattr(rollout_module, "av_rollout_forward", spy)
    core.generate(_batch(), noise_seed=11, num_inference_steps=4)
    first = [entry for entry in seen if entry[0] == 0]
    assert len(first) == 5 and first[-1][3]["commit"]
    video_sigmas = [1 - t for _, t, _, _ in first[:4]] + [1 - float(first[3][3]["video_r"])]
    assert video_sigmas == pytest.approx([1.0, 0.75, 0.5, 0.25, 0.0], abs=1e-6)
    for (_, t_v, t_a, options), next_sigma in zip(first[:4], video_sigmas[1:]):
        assert 1 - t_a == pytest.approx(paired_audio_sigma(1 - t_v), abs=1e-6)
        assert 1 - float(options["audio_r"]) == pytest.approx(paired_audio_sigma(next_sigma), abs=1e-6)
    assert float(first[-1][3]["video_r"]) == 1.0 and float(first[-1][3]["audio_r"]) == 1.0


def test_anyflow_diagnostics_are_reduced_per_sample_type() -> None:
    from sparkstreamer.backends.minimax_h3.runtime import SparkARTrainingRuntime

    runtime = SparkARTrainingRuntime.__new__(SparkARTrainingRuntime)
    runtime.torch, runtime.dist, runtime.device = torch, torch.distributed, torch.device("cpu")
    logged = runtime._reduce_anyflow_diagnostics(
        {"sample_type": 2, "video_residual": 0.5, "audio_residual": 0.25, "audio_present": True}
    )
    assert logged == {"anyflow_video_residual_flow_map": 0.5, "anyflow_audio_residual_flow_map": 0.25}
    silent = runtime._reduce_anyflow_diagnostics(
        {"sample_type": 0, "video_residual": 0.5, "audio_residual": 0.25, "audio_present": False}
    )
    assert silent == {"anyflow_video_residual_diffusion": 0.5}


from pathlib import Path

from sparkstreamer.backends.minimax_h3.config import validate_h3_config
from sparkstreamer.backends.minimax_h3.runtime import _checkpoint_contract, _stage1_core_class
from sparkstreamer.config import load_config
from sparkstreamer.errors import ConfigurationError

EXAMPLES = Path(__file__).resolve().parents[2] / "sparkstreamer" / "configs"
AV_EXAMPLE = "causal-multi-rola-d2-fm.yaml"


@pytest.fixture(autouse=True)
def _run_roots(monkeypatch) -> None:
    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", "/shared/run")
    monkeypatch.setenv("SPARKSTREAMER_VALIDATION_ROOT", "/local/validation")


def _example(name: str = AV_EXAMPLE) -> dict:
    return load_config(EXAMPLES / name).mutable_copy()


def _video_only_stage1r() -> dict:
    config = _example()
    config["train"]["audio_layout"] = "prefix"
    for key in ("audio_lag_latents", "audio_tail", "audio_window_rule", "audio_condition"):
        config["train"].pop(key, None)
    config["train"]["audio_loss_weight"] = 0.0
    config["data"]["preencode_version"] = "h3.158f.v1"
    config["data"]["silent_v1_rows"] = False
    config["validation"]["generate_audio"] = False
    config["validation"]["passes"] = ["live", "ema"]
    config["validation"]["num_inference_steps"] = 4
    for key in ("eval_sampler", "history", "loss_camera_conditions", "loss_camera_chunks"):
        config["validation"].pop(key, None)
    return config


def _infer_stage1_av(name: str = AV_EXAMPLE) -> dict:
    config = _example(name)
    config["action"] = "infer"
    config["distributed"]["world_size"] = 4
    config["distributed"]["sequence_parallel_size"] = 2
    config["checkpoint"] = {"resume_from": "/path/to/stage1-av-ckpt", "weight_source": "ema"}
    config["runtime"].pop("validation_output_dir", None)
    for key in ("eval_sampler", "history", "loss_camera_conditions", "loss_camera_chunks"):
        config["validation"].pop(key, None)
    config["validation"]["num_inference_steps"] = 4
    config["validation"]["passes"] = ["live", "ema"]
    return config


def _dense_anyflow_av() -> dict:
    config = _example("causal-multi-dense-fm.yaml")
    train = config["train"]
    train["objective"] = "anyflow_forward_map"
    train.pop("flow_matching", None)
    train.update(
        objective_variant="v1_5",
        anyflow_gate=0.25,
        deltatime_type="r",
        finite_difference_epsilon=5.0,
        diffusion_ratio=0.5,
        consistency_ratio=0.25,
        weight_type="gaussian",
        anyflow_av={"coupling": "joint", "frozen_warmup_steps": 40},
    )
    config["validation"].pop("eval_sampler", None)
    config["validation"]["num_inference_steps"] = 4
    return config


def test_av_example_validates_and_selects_the_av_core() -> None:
    config = _example()
    assert validate_h3_config(config).stage == "stage1"
    assert _stage1_core_class(config["train"]) is SparkARStage1SegmentedAVCore


def _set(path: str, value):
    def mutate(config):
        *parents, leaf = path.split(".")
        node = config
        for key in parents:
            node = node[key]
        if value is _DROP:
            node.pop(leaf)
        else:
            node[leaf] = value

    return mutate


_DROP = object()


def _v1_data(config):
    config["data"]["preencode_version"] = "h3.158f.v1"
    config["data"].pop("silent_v1_rows")


def _v1(mutate):

    def both(config):
        mutate(config)
        _v1_data(config)
        config["train"].pop("audio_condition")
        config["train"]["audio_loss_weight"] = 0.0

    return both


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (_v1_data, "chunk_causal requires data.preencode_version"),
        (_v1(_set("train.audio_layout", "prefix")), "audio_lag_latents requires train.audio_layout=chunk_causal"),
        (_v1(_set("train.audio_layout", "interleaved")), "train.audio_layout must be one of"),
        (_set("train.audio_lag_latents", _DROP), "audio_lag_latents must be an integer"),
        (_set("train.audio_lag_latents", 21), "audio_lag_latents must be an integer"),
        (_set("train.audio_tail", "merge"), "audio_tail supports only"),
        (_set("train.audio_window_rule", "shift"), "audio_window_rule must be one of"),
        (_set("train.stage1_attention", "mask"), "requires stage1 with train.stage1_attention=segmented"),
        (_set("train.audio_condition", "silence"), "requires train.audio_condition=data"),
        (
            lambda c: (c.__setitem__("action", "infer"), c["validation"].__setitem__("generate_audio", False)),
            "needs validation.generate_audio",
        ),
    ],
)
def test_av_config_rejects_inconsistent_settings(mutate, match) -> None:
    config = _example()
    mutate(config)
    with pytest.raises(ConfigurationError, match=match):
        validate_h3_config(config)


def test_av_inference_example_validates_and_generates_audio() -> None:
    config = _infer_stage1_av()
    assert validate_h3_config(config).stage == "stage1"
    assert config["validation"]["generate_audio"] is True
    assert _stage1_core_class(config["train"]) is SparkARStage1SegmentedAVCore
    trained = _example()
    for key in ("audio_layout", "audio_lag_latents", "audio_tail", "audio_window_rule", "audio_condition"):
        assert config["train"][key] == trained["train"][key]


def test_released_stage1r_on_av1_data_is_still_rejected() -> None:
    config = _video_only_stage1r()
    config["data"]["preencode_version"] = "h3.158f.av1"
    with pytest.raises(ConfigurationError, match="Stage1-R with train.audio_layout=chunk_causal"):
        validate_h3_config(config)


def test_silent_v1_rows_config_and_contract() -> None:
    from sparkstreamer.backends.minimax_h3.runtime import _inference_contract_view

    config = _example()
    config["data"]["silent_v1_rows"] = True
    validate_h3_config(config)
    profile = {"format_version": "h3.158f.av1"}
    with_rows = _checkpoint_contract(encoder_profile=profile, silence_profile={"s": 1}, base_model={"a": 1}, config=config)
    assert with_rows.extras["audio_profile"]["silent_v1_rows"] is True
    config["data"].pop("silent_v1_rows")
    without = _checkpoint_contract(encoder_profile=profile, silence_profile={"s": 1}, base_model={"a": 1}, config=config)
    assert "silent_v1_rows" not in without.extras["audio_profile"]
    assert _inference_contract_view(with_rows) == _inference_contract_view(without)
    v1 = _video_only_stage1r()
    v1["data"]["silent_v1_rows"] = True
    with pytest.raises(ConfigurationError, match="silent_v1_rows reads"):
        validate_h3_config(v1)


class _TinyAVRolloutCore(SparkARStage1SegmentedAVCore):
    latent_grid = (50, 8, 8)


@pytest.mark.parametrize("rola", [False, True])
def test_rollout_reproduces_replay_chunk_by_chunk(monkeypatch, rola) -> None:
    from sparkstreamer.backends.minimax_h3.layout import patchify_video, unpatchify_video
    from sparkstreamer.backends.minimax_h3.sgf_attention_av import SparkARRawAVKVCache

    _flash_stub(monkeypatch)
    model = _tiny_model(rola=rola).double().eval()
    calls = []
    hooks = [
        block.attn.rola.register_forward_pre_hook(lambda module, args: calls.append(True))
        for block in model.transformer_blocks
    ] if rola else []
    core = _TinyAVRolloutCore(model, torch.zeros(2, 32, 263), torch.device("cpu"), {
        "objective": "flow_matching", "flow_matching": {"time_sampling": "uniform"}, "audio_lag_latents": LAG,
    })
    tags = torch.tensor([1, 1, 1, 0, 0, 1])
    plan = core.layout(tags)
    g = torch.Generator().manual_seed(3)
    f64 = dict(generator=g, dtype=torch.float64)
    A = plan.num_audio_latents
    clean_v, noisy_v = torch.randn(1, 24, 50, 8, 8, **f64), torch.randn(1, 24, 50, 8, 8, **f64)
    clean_a, noisy_a = torch.randn(1, 2, 32, A, **f64), torch.randn(1, 2, 32, A, **f64)
    anchor_rows = torch.randn(1, 16, 96, **f64)
    prompt = torch.randn(1, 6, 64, **f64)
    views, intrinsics = _cameras(g, torch.float32)
    views = torch.cat((views, views[:, -1:].expand(-1, 50 - FRAMES, -1, -1)), 1)
    intrinsics = torch.cat((intrinsics, intrinsics[:, -1:].expand(-1, 50 - FRAMES, -1, -1)), 1)
    tv, ta = torch.tensor(0.3, dtype=torch.float64), torch.tensor(0.6, dtype=torch.float64)
    with torch.no_grad():
        video_rows, audio_formal = core.replay_forward(
            plan, anchor_rows, patchify_video(clean_v), patchify_video(noisy_v), clean_a, noisy_a,
            tv, ta, prompt, views, intrinsics, plan.camera_frame_ids,
        )
        replay_v = unpatchify_video(video_rows, 50, 8, 8)
        cams, cam_K = segment_cameras(plan, views, intrinsics, plan.camera_frame_ids)
        inputs = SimpleNamespace(prompt=prompt, tags=tags, anchor_rows=anchor_rows, views=cams, intrinsics=cam_K)
        cache = SparkARRawAVKVCache()
        bounds = plan.audio_chunk_bounds
        one = torch.ones((), dtype=torch.float64)
        for k in range(10):
            previous_calls = len(calls)
            js = plan.audio_row_latent[bounds[k] : (bounds[k] + bounds[k + 1]) // 2]
            v_vel, a_vel = core.rollout_forward(
                plan, inputs, k, noisy_v[:, :, 5 * k : 5 * k + 5], noisy_a[..., js], tv, ta, cache
            )
            torch.testing.assert_close(v_vel, replay_v[:, :, 5 * k : 5 * k + 5], rtol=1e-9, atol=1e-9)
            torch.testing.assert_close(a_vel, audio_formal[..., js], rtol=1e-9, atol=1e-9)
            core.rollout_forward(
                plan, inputs, k, clean_v[:, :, 5 * k : 5 * k + 5], clean_a[..., js], one, one, cache, commit=True
            )
            assert len(calls) - previous_calls == (2 * len(hooks) if k > 0 else 0)
        assert [entry[0] for entry in cache.layers[0]] == [5, 6, 7, 8, 9]
    for hook in hooks:
        hook.remove()


def test_av_rollout_dense_chunks_two_matches_the_dense_model_for_chunks_zero_and_one(monkeypatch) -> None:
    from sparkstreamer.backends.minimax_h3.sgf_attention_av import SparkARRawAVKVCache

    _flash_stub(monkeypatch)
    plain = _tiny_model().double().eval()
    sparse = _tiny_model(rola=True, dense_chunks=2).double().eval()
    calls = []
    hooks = [
        block.attn.rola.register_forward_pre_hook(lambda module, args: calls.append(True))
        for block in sparse.transformer_blocks
    ]
    cfg = {"objective": "flow_matching", "flow_matching": {"time_sampling": "uniform"}, "audio_lag_latents": LAG}
    cores = [_TinyAVRolloutCore(m, torch.zeros(2, 32, 263), torch.device("cpu"), cfg) for m in (plain, sparse)]
    tags = torch.tensor([1, 1, 1, 0, 0, 1])
    plan = cores[0].layout(tags)
    g = torch.Generator().manual_seed(3)
    f64 = dict(generator=g, dtype=torch.float64)
    A = plan.num_audio_latents
    clean_v, noisy_v = torch.randn(1, 24, 50, 8, 8, **f64), torch.randn(1, 24, 50, 8, 8, **f64)
    clean_a, noisy_a = torch.randn(1, 2, 32, A, **f64), torch.randn(1, 2, 32, A, **f64)
    anchor_rows = torch.randn(1, 16, 96, **f64)
    prompt = torch.randn(1, 6, 64, **f64)
    views, intrinsics = _cameras(g, torch.float32)
    views = torch.cat((views, views[:, -1:].expand(-1, 50 - FRAMES, -1, -1)), 1)
    intrinsics = torch.cat((intrinsics, intrinsics[:, -1:].expand(-1, 50 - FRAMES, -1, -1)), 1)
    cams, cam_K = segment_cameras(plan, views, intrinsics, plan.camera_frame_ids)
    inputs = SimpleNamespace(prompt=prompt, tags=tags, anchor_rows=anchor_rows, views=cams, intrinsics=cam_K)
    tv, ta = torch.tensor(0.3, dtype=torch.float64), torch.tensor(0.6, dtype=torch.float64)
    one = torch.ones((), dtype=torch.float64)
    caches = [SparkARRawAVKVCache(), SparkARRawAVKVCache()]
    bounds = plan.audio_row_latent, plan.audio_chunk_bounds
    with torch.no_grad():
        for k in range(3):
            js = bounds[0][bounds[1][k] : (bounds[1][k] + bounds[1][k + 1]) // 2]
            before = len(calls)
            outputs = []
            for core, cache in zip(cores, caches, strict=True):
                outputs.append(core.rollout_forward(
                    plan, inputs, k, noisy_v[:, :, 5 * k : 5 * k + 5], noisy_a[..., js], tv, ta, cache
                ))
                core.rollout_forward(
                    plan, inputs, k, clean_v[:, :, 5 * k : 5 * k + 5], clean_a[..., js], one, one, cache, commit=True
                )
            if k < 2:
                assert len(calls) == before
                for got, want in zip(outputs[1], outputs[0], strict=True):
                    torch.testing.assert_close(got, want, rtol=0, atol=0)
            else:
                assert len(calls) - before == 2 * len(hooks)
                assert not torch.allclose(outputs[1][0], outputs[0][0])
    for hook in hooks:
        hook.remove()


class _TinyAVSampleCore(SparkARStage1SegmentedAVCore):
    latent_grid = (45, 8, 8)


def test_generate_samples_video_and_audio_repeatably(monkeypatch) -> None:
    _flash_stub(monkeypatch)
    core = _TinyAVSampleCore(_tiny_model(rola=True).eval(), torch.zeros(2, 32, 263), torch.device("cpu"), {
        "objective": "flow_matching", "flow_matching": {"time_sampling": "uniform"}, "audio_lag_latents": LAG,
    })
    batch = _batch()
    video, audio = core.generate(batch, noise_seed=11, num_inference_steps=4)
    assert video.shape == (1, 24, 47, 8, 8) and audio.shape == (2, 32, 263)
    assert torch.isfinite(video).all() and torch.isfinite(audio).all()
    again_v, again_a = core.generate(batch, noise_seed=11, num_inference_steps=4)
    assert torch.equal(again_v, video) and torch.equal(again_a, audio)
    other_v, _ = core.generate(batch, noise_seed=12, num_inference_steps=4)
    assert not torch.equal(other_v, video)


def _stage2_av_core(model, **options):
    from sparkstreamer.backends.minimax_h3.stage2_av import SparkARSGFAVCore

    core = SparkARSGFAVCore(model, torch.zeros(2, 32, 263), torch.device("cpu"), lag_latents=LAG, audio_window_rule="time_trim")
    for key, value in options.items():
        setattr(core, key, value)
    return core


@pytest.mark.parametrize(
    ("rola", "relay_steps", "exit_index"), [(False, 0, 2), (True, 0, 0), (False, 1, 1), (True, 1, 3)]
)
def test_stage2_replay_reproduces_the_rollout_exit_estimates(monkeypatch, rola, relay_steps, exit_index) -> None:
    _flash_stub(monkeypatch)
    model = _tiny_model(rola=rola).double().eval()
    core = _stage2_av_core(model, relay_steps=relay_steps, min_exit_index=relay_steps)
    batch = _batch()
    generator = torch.Generator().manual_seed(9)
    with torch.no_grad():
        inputs = core.prepare_inputs(batch, generator=generator)
        inputs.prompt = inputs.prompt.double()
        inputs.anchor_rows = inputs.anchor_rows.double()
        rollout = core.rollout(inputs, generator=generator, exit_index=exit_index)
        video, audio = core.replay_av(model, inputs, rollout)
    assert video.shape == (1, 24, 50, 8, 8) and audio.shape == (1, 2, 32, inputs.plan.num_audio_latents)
    torch.testing.assert_close(video, rollout.cache_target.to(video.dtype), rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(audio, rollout.audio_target.to(audio.dtype), rtol=1e-9, atol=1e-9)
    assert (rollout.initial_noise is not None) == bool(relay_steps)


def test_stage2_av_pcm_trains_audio_through_the_student(monkeypatch) -> None:
    from sparkstreamer.backends.minimax_h3.crossdistill_config import crossdistill_config

    _flash_stub(monkeypatch)
    student, teacher = _tiny_model(), _tiny_model()
    core = _stage2_av_core(student, relay_steps=1, min_exit_index=1)
    config = crossdistill_config({"crossdistill": {"crossing_step": 1, "pcm_weight": 10.0, "dmd_weight": 1.0, "pcm_teacher_steps": 1}})
    generator = torch.Generator().manual_seed(4)
    with torch.no_grad():
        inputs = core.prepare_inputs(_batch(), generator=generator)
        rollout = core.rollout(inputs, generator=generator)
    from sparkstreamer.backends.minimax_h3.torch_flow import check_finite

    checks = []

    def guard(*values, label):
        checks.append((label, torch.is_grad_enabled(), len(values)))
        check_finite(*values, label=label)

    result = core.pcm_loss(
        student=student, teacher=teacher, inputs=inputs, rollout=rollout, config=config, finite_guard=guard
    )
    assert checks == [
        ("H3 AV PCM teacher Euler step=0", False, 2), ("H3 AV PCM student target", False, 2),
        ("H3 AV PCM prediction or target", True, 2), ("H3 AV PCM loss", True, 2),
    ]
    assert torch.isfinite(result.loss) and torch.isfinite(result.audio_loss)
    assert float(result.audio_loss) > 0 and len(result.per_chunk) == 10
    result.audio_loss.backward()
    assert student.audio_proj_out.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in teacher.parameters())


def test_stage2_av_core_samples_video_and_audio(monkeypatch) -> None:
    _flash_stub(monkeypatch)
    core = _stage2_av_core(_tiny_model(rola=True).eval(), relay_steps=1, min_exit_index=1)
    video, audio = core.generate(_batch(), noise_seed=5, num_inference_steps=4)
    assert video.shape == (1, 24, 47, 8, 8) and audio.shape == (2, 32, 263)
    again_v, again_a = core.generate(_batch(), noise_seed=5, num_inference_steps=4)
    assert torch.equal(video, again_v) and torch.equal(audio, again_a)


def _stage2_av_crossdistill() -> dict:
    config = _example("causal-few-rola-d2-dmd-cd.yaml")
    config["train"].pop("audio_dmd", None)
    config["train"].pop("qat", None)
    config["train"]["audio_condition_policy"] = "fixed_noised_silence_per_rollout"
    config["train"]["crossdistill"] = {}
    config["train"]["audio_pcm_weight"] = 1.0
    config["checkpoint"]["initialization"]["pcm_teacher"] = dict(config["checkpoint"]["initialization"]["student"])
    return config


def test_stage2_av_example_validates_and_selects_the_av_core() -> None:
    from sparkstreamer.backends.minimax_h3.stage2_av import SparkARSGFAVCore, make_sgf_core

    config = _example("causal-few-rola-d2-dmd-cd.yaml")
    assert validate_h3_config(config).stage == "stage2"
    assert isinstance(make_sgf_core(None, torch.zeros(2, 32, 263), "cpu", config["train"]), SparkARSGFAVCore)


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (_set("validation.generate_audio", False), "set validation.generate_audio: true"),
        (_set("train.audio_pcm_weight", -1.0), "audio_pcm_weight must be a finite non-negative"),
        (_set("train.crossdistill", _DROP), "audio_pcm_weight requires train.crossdistill"),
        (_set("train.audio_lag_latents", _DROP), "audio_lag_latents must be an integer"),
    ],
)
def test_stage2_av_config_rejects_inconsistent_settings(mutate, match) -> None:
    config = _stage2_av_crossdistill()
    mutate(config)
    with pytest.raises(ConfigurationError, match=match):
        validate_h3_config(config)


def test_stage2_av_relay_renoises_each_modality_on_its_own_grid(monkeypatch) -> None:
    from sparkstreamer.backends.minimax_h3.sgf_attention_av import SparkARRawAVKVCache
    from sparkstreamer.backends.minimax_h3.sgf_rollout_av import av_rollout_forward, h3_av_schedules
    from sparkstreamer.backends.minimax_h3.torch_flow import predict_clean_sample, scale_noise

    _flash_stub(monkeypatch)
    model = _tiny_model().double().eval()
    core = _stage2_av_core(model, relay_steps=1, min_exit_index=1)
    generator = torch.Generator().manual_seed(2)
    with torch.no_grad():
        inputs = core.prepare_inputs(_batch(), generator=generator)
        inputs.prompt, inputs.anchor_rows = inputs.prompt.double(), inputs.anchor_rows.double()
        rollout = core.rollout(inputs, generator=generator, exit_index=1)
        video_ts, audio_ts = h3_av_schedules(device="cpu")
        latents = inputs.chunk_latents(0)
        noise_v = rollout.initial_noise[:, :, :5]
        noise_a = rollout.audio_initial_noise.index_select(3, latents)
        v_vel, a_vel = av_rollout_forward(model, inputs, 0, noise_v, noise_a, video_ts[0], audio_ts[0], SparkARRawAVKVCache())
        x0_v = predict_clean_sample(noise_v, v_vel, video_ts[0])
        x0_a = predict_clean_sample(noise_a, a_vel, audio_ts[0])
    torch.testing.assert_close(rollout.noisy_at_exit[:, :, :5], scale_noise(x0_v, noise_v, video_ts[1]), rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(
        rollout.audio_noisy_at_exit[..., : latents.numel()], scale_noise(x0_a, noise_a, audio_ts[1]), rtol=1e-9, atol=1e-9
    )


def test_stage2_av_pcm_matches_the_written_out_formula(monkeypatch) -> None:
    from sparkstreamer.backends.minimax_h3.crossdistill_config import crossdistill_config
    from sparkstreamer.backends.minimax_h3.sgf_rollout_av import av_replay_forward, h3_av_schedules
    from sparkstreamer.backends.minimax_h3.torch_flow import shift_sigma

    _flash_stub(monkeypatch)
    student, teacher = _tiny_model().double(), _tiny_model().double()
    with torch.no_grad():
        for p in teacher.parameters():
            p.add_(0.01 * torch.randn_like(p))
    core = _stage2_av_core(student, relay_steps=1, min_exit_index=1)
    config = crossdistill_config({"crossdistill": {"crossing_step": 1, "pcm_weight": 10.0, "dmd_weight": 1.0, "pcm_teacher_steps": 1}})
    generator = torch.Generator().manual_seed(6)
    with torch.no_grad():
        inputs = core.prepare_inputs(_batch(), generator=generator)
        inputs.prompt, inputs.anchor_rows = inputs.prompt.double(), inputs.anchor_rows.double()
        rollout = core.rollout(inputs, generator=generator)
        result = core.pcm_loss(student=student, teacher=teacher, inputs=inputs, rollout=rollout, config=config)
        raw = torch.tensor(config.teacher_raw_sigmas(), dtype=torch.float64)
        tk_v, tk_a = 1 - shift_sigma(raw, 12.0), 1 - shift_sigma(raw, 3.0)
        video_ts, audio_ts = h3_av_schedules(device="cpu")
        cross_v, cross_a = video_ts[1].double(), audio_ts[1].double()
        eps_v, eps_a = rollout.initial_noise.double(), rollout.audio_initial_noise.double()
        hv, ha = rollout.cache_target.double(), rollout.audio_target.double()

        def u(model, v, a, tv, ta):
            return av_replay_forward(model, inputs, hv, v, ha, a, tv, ta)

        tv_vel, ta_vel = u(teacher, eps_v, eps_a, tk_v[0], tk_a[0])
        xk_v, xk_a = eps_v + (tk_v[1] - tk_v[0]) * tv_vel, eps_a + (tk_a[1] - tk_a[0]) * ta_vel
        sv, sa = u(student, xk_v, xk_a, tk_v[1], tk_a[1])
        target_v, target_a = xk_v + (cross_v - tk_v[1]) * sv, xk_a + (cross_a - tk_a[1]) * sa
        pv, pa = u(student, eps_v, eps_a, tk_v[0], tk_a[0])
        pred_v, pred_a = eps_v + (cross_v - tk_v[0]) * pv, eps_a + (cross_a - tk_a[0]) * pa
        want_v = 0.5 * (pred_v - target_v)[:, :, :47].square().mean()
        want_a = 0.5 * (pred_a - target_a)[..., :263].square().mean()
    torch.testing.assert_close(result.loss.double(), want_v, rtol=1e-3, atol=0)
    torch.testing.assert_close(result.audio_loss.double(), want_a, rtol=1e-3, atol=0)
    assert float(want_a) > 0


def _finite_av_inputs():
    from sparkstreamer.backends.minimax_h3.sgf_rollout_av import SparkARSGFInputsAV, av_plan

    zero = torch.zeros(1)
    tags = torch.tensor([1])
    return SparkARSGFInputsAV(
        zero, tags, zero, torch.zeros(1, 51, 4, 4), torch.zeros(1, 51, 3, 3), 2, 2,
        av_plan(tags, 2, 2, lag_latents=LAG, device="cpu"),
    )


def _finite_av_rollout(inputs):
    video = torch.ones(1, 2, 50, 2, 2)
    audio = torch.ones(1, 2, 32, inputs.plan.num_audio_latents)
    return SimpleNamespace(
        initial_noise=video, audio_initial_noise=audio,
        cache_target=torch.zeros_like(video), audio_target=torch.zeros_like(audio),
    )


def test_stage2_av_core_guard_is_per_call_and_keeps_forward_and_rng_order(monkeypatch) -> None:
    from sparkstreamer.backends.minimax_h3 import sgf_rollout_av as module
    from sparkstreamer.backends.minimax_h3.torch_flow import check_finite

    events, checks = [], []

    def forward(model, inputs, chunk, video, audio, vt, at, cache, *, commit=False, use_rola=True):
        events.append(("forward", chunk, commit))
        return 0.5 * video, 0.4 * audio

    def guard(*values, label):
        assert len(values) == 2 and not torch.is_grad_enabled()
        events.append(("check", label))
        checks.append(label)
        check_finite(*values, label=label)

    monkeypatch.setattr(module, "av_rollout_forward", forward)
    core = _stage2_av_core(None, relay_steps=1, min_exit_index=1)
    inputs = _finite_av_inputs()
    generator = torch.Generator().manual_seed(7)
    rollout = core.rollout(inputs, generator=generator, exit_index=1, finite_guard=guard)
    assert len(checks) == 80
    assert events[:10] == [
        ("forward", 0, False), ("check", "H3 AV rollout chunk=0, step=0"),
        ("check", "H3 AV rollout chunk=0, next input=1"),
        ("forward", 0, False), ("check", "H3 AV rollout chunk=0, step=1"),
        ("check", "H3 AV rollout chunk=0, next input=2"),
        ("forward", 0, False), ("check", "H3 AV rollout chunk=0, step=2"),
        ("check", "H3 AV rollout chunk=0, next input=3"), ("forward", 0, False),
    ]
    local_generator = torch.Generator().manual_seed(7)
    local = core.rollout(inputs, generator=local_generator, exit_index=1)
    assert len(checks) == 80
    for name in ("cache_target", "noisy_at_exit", "audio_target", "audio_noisy_at_exit"):
        assert torch.equal(getattr(local, name), getattr(rollout, name))
    assert torch.equal(generator.get_state(), local_generator.get_state())


@pytest.mark.parametrize("modality", ["video", "audio"])
@pytest.mark.parametrize("guarded", [False, True])
@pytest.mark.parametrize("failure", ["denoise", "next input", "commit"])
def test_stage2_av_nonfinite_aborts_before_next_forward(monkeypatch, modality, guarded, failure) -> None:
    from sparkstreamer.backends.minimax_h3 import sgf_rollout_av as module
    from sparkstreamer.backends.minimax_h3.torch_flow import check_finite

    calls, caches = [], []

    def forward(model, inputs, chunk, video, audio, vt, at, cache, *, commit=False, use_rola=True):
        calls.append(commit)
        caches.append(cache)
        v, a = torch.ones_like(video), torch.ones_like(audio)
        bad = commit if failure == "commit" else not commit and failure == "denoise"
        if bad:
            (v if modality == "video" else a).fill_(float("nan"))
        return v, a

    monkeypatch.setattr(module, "av_rollout_forward", forward)
    if failure == "next input":
        def relay(current, x0, t, nxt):
            return torch.full_like(current, float("inf")) if (current.ndim == 5) == (modality == "video") else current
        monkeypatch.setattr(module, "_relay", relay)

    def guard(*values, label):
        check_finite(*values, label=label)

    inputs = _finite_av_inputs()
    rollout = _finite_av_rollout(inputs)
    with pytest.raises(FloatingPointError, match="H3 AV rollout"):
        module.h3_sgf_rollout_av(
            student=None, inputs=inputs, video_noise=rollout.initial_noise, audio_noise=rollout.audio_initial_noise,
            exit_index=1, relay_steps=1, finite_guard=guard if guarded else None,
        )
    assert calls == ([False] * 4 + [True] if failure == "commit" else [False])
    assert all(not cache.layers for cache in caches)


def test_stage2_av_rollout_peer_guard_abort_before_next_forward(monkeypatch) -> None:
    from sparkstreamer.backends.minimax_h3 import sgf_rollout_av as module
    from sparkstreamer.backends.minimax_h3.torch_flow import check_finite

    calls = []

    def forward(model, inputs, chunk, video, audio, vt, at, cache, **options):
        calls.append(chunk)
        return torch.zeros_like(video), torch.zeros_like(audio)

    def guard(*values, label):
        check_finite(*values, label=label)
        raise RuntimeError("peer non-finite")

    monkeypatch.setattr(module, "av_rollout_forward", forward)
    inputs = _finite_av_inputs()
    rollout = _finite_av_rollout(inputs)
    with pytest.raises(RuntimeError, match="peer non-finite"):
        module.h3_sgf_rollout_av(
            student=None, inputs=inputs, video_noise=rollout.initial_noise, audio_noise=rollout.audio_initial_noise,
            exit_index=1, finite_guard=guard,
        )
    assert calls == [0]


@pytest.mark.parametrize(
    "boundary,expected",
    [
        ("teacher Euler step=0", [("teacher", False)]),
        ("teacher Euler step=1", [("teacher", False)] * 2),
        ("student target", [("teacher", False)] * 2 + [("student", False)]),
        ("prediction or target", [("teacher", False)] * 2 + [("student", False), ("student", True)]),
        ("loss", [("teacher", False)] * 2 + [("student", False), ("student", True)]),
    ],
)
def test_stage2_av_pcm_peer_guard_abort_precedes_next_forward_or_backward(monkeypatch, boundary, expected) -> None:
    from sparkstreamer.backends.minimax_h3 import sgf_rollout_av as module
    from sparkstreamer.backends.minimax_h3.crossdistill_config import SparkARCrossDistillConfig
    from sparkstreamer.backends.minimax_h3.torch_flow import check_finite

    calls = []
    parameter = torch.tensor(0.7, requires_grad=True)

    def forward(model, inputs, history_v, video, history_a, audio, vt, at, **options):
        calls.append((model, torch.is_grad_enabled()))
        return parameter * video, parameter * audio

    def guard(*values, label):
        assert len(values) == 2
        check_finite(*values, label=label)
        if label == f"H3 AV PCM {boundary}":
            raise RuntimeError("peer non-finite")

    monkeypatch.setattr(module, "av_replay_forward", forward)
    inputs = _finite_av_inputs()
    with pytest.raises(RuntimeError, match="peer non-finite"):
        _stage2_av_core(None).pcm_loss(
            student="student", teacher="teacher", inputs=inputs, rollout=_finite_av_rollout(inputs),
            config=SparkARCrossDistillConfig(pcm_teacher_steps=2), finite_guard=guard,
        )
    assert calls == expected
    assert parameter.grad is None


@pytest.mark.parametrize("modality", ["video", "audio"])
@pytest.mark.parametrize("failure", ["teacher", "target", "prediction", "loss"])
def test_stage2_av_pcm_local_nonfinite_aborts_before_next_forward_or_backward(monkeypatch, modality, failure) -> None:
    from sparkstreamer.backends.minimax_h3 import sgf_rollout_av as module
    from sparkstreamer.backends.minimax_h3.crossdistill_config import SparkARCrossDistillConfig

    calls = []

    def forward(model, inputs, history_v, video, history_a, audio, vt, at, **options):
        grad = torch.is_grad_enabled()
        calls.append((model, grad))
        v, a = torch.zeros_like(video), torch.zeros_like(audio)
        bad = model == "teacher" if failure == "teacher" else model == "student" and (grad == (failure != "target"))
        if bad:
            (v if modality == "video" else a).fill_(1e30 if failure == "loss" else float("nan"))
        return v, a

    monkeypatch.setattr(module, "av_replay_forward", forward)
    inputs = _finite_av_inputs()
    with pytest.raises(FloatingPointError, match="H3 AV PCM"):
        module.h3_pcm_loss_av(
            student="student", teacher="teacher", inputs=inputs,
            rollout=_finite_av_rollout(inputs), config=SparkARCrossDistillConfig(),
        )
    expected = [("teacher", False)]
    if failure != "teacher":
        expected.append(("student", False))
    if failure in ("prediction", "loss"):
        expected.append(("student", True))
    assert calls == expected


def test_dense_stage1_av_teacher_example_is_the_av_run_without_rola() -> None:
    dense = _example("causal-multi-dense-fm.yaml")
    assert validate_h3_config(dense).stage == "stage1"
    assert "rola" not in dense["model"] and "rola_chunk_checkpoint" not in dense["train"]
    assert "stage1_attention" not in dense["checkpoint"]["initialization"]["student"]
    student = _example()["checkpoint"]["initialization"]["student"]
    assert student["stage1_attention"] == "segmented" and "dense" in student["path"]


def test_dense_stage1_av_examples_train_the_released_anyflow_objective() -> None:
    dense = _dense_anyflow_av()
    assert validate_h3_config(dense).stage == "stage1"
    train = dense["train"]
    assert train["objective"] == "anyflow_forward_map" and "flow_matching" not in train
    assert _stage1_core_class(train) is SparkARStage1SegmentedAVCore
    assert train["anyflow_av"]["coupling"] == "joint"
    assert 0 < train["anyflow_av"]["frozen_warmup_steps"] <= train["max_steps"] // 10 + 1

    def invalid(mutate, match):
        config = _dense_anyflow_av()
        mutate(config["train"])
        with pytest.raises(ConfigurationError, match=match):
            validate_h3_config(config)

    invalid(lambda t: t.pop("anyflow_av"), "requires train.anyflow_av")
    invalid(lambda t: t["anyflow_av"].update(coupling="both"), "coupling must be one of")
    invalid(lambda t: t["anyflow_av"].update(extra=1), "unknown train.anyflow_av keys")
    invalid(lambda t: t["anyflow_av"].update(frozen_warmup_steps=t["max_steps"]), "below train.max_steps")
    invalid(lambda t: t["anyflow_av"].update(coupling="frozen"), "applies to coupling: joint")
    frozen = _dense_anyflow_av()
    frozen["train"]["anyflow_av"] = {"coupling": "frozen"}
    validate_h3_config(frozen)
    with_block = _example()
    with_block["train"]["anyflow_av"] = {"coupling": "joint"}
    with pytest.raises(ConfigurationError, match="applies only to chunk-causal Stage1 with anyflow_forward_map"):
        validate_h3_config(with_block)
    stage1r = _example()
    assert stage1r["train"]["objective"] == "flow_matching"

    with_flow_matching = _dense_anyflow_av()
    with_flow_matching["train"]["flow_matching"] = {"time_sampling": "uniform"}
    with pytest.raises(ConfigurationError, match="AnyFlow ignores it"):
        validate_h3_config(with_flow_matching)
    anyflow_rola = _example()
    anyflow_rola["validation"].pop("eval_sampler", None)
    anyflow_rola["train"].pop("flow_matching")
    anyflow_rola["train"].update({key: train[key] for key in train if key not in anyflow_rola["train"]})
    anyflow_rola["train"]["objective"] = "anyflow_forward_map"
    with pytest.raises(ConfigurationError, match="dense Stage1-AV objective"):
        validate_h3_config(anyflow_rola)


def _euler_inputs(core, dtype, seed=11):
    from sparkstreamer.backends.minimax_h3.layout import patchify_video
    from sparkstreamer.backends.minimax_h3.torch_flow import scale_noise

    batch = _batch()
    generator = torch.Generator().manual_seed(seed)
    views = batch.camera_viewmats.unsqueeze(0)
    intrinsics = batch.camera_K.unsqueeze(0)
    views = torch.cat((views[:, :1], views, views[:, -1:].expand(-1, 3, -1, -1)), 1)
    intrinsics = torch.cat((intrinsics[:, :1], intrinsics, intrinsics[:, -1:].expand(-1, 3, -1, -1)), 1)
    tags = batch.text_token_tags
    plan = core._rollout_plan(tags, 8, 8)

    def noise(shape):
        return torch.randn(shape, dtype=torch.float32, generator=generator).to(dtype)

    anchor = scale_noise(batch.anchor_latents.unsqueeze(0).to(dtype), noise((1, 24, 1, 8, 8)), 0.999)
    audio_noise = noise((1, 2, 32, plan.num_audio_latents))
    video_noise = noise((1, 24, 50, 8, 8))
    inputs = core._av_inputs(plan, SimpleNamespace(
        prompt=batch.prompt_embeds.unsqueeze(0).to(dtype), tags=tags, anchor_rows=patchify_video(anchor),
        views=views, intrinsics=intrinsics,
    ))
    return inputs, video_noise, audio_noise, generator


def _written_out_chunk_euler(model, inputs, video_noise, audio_noise, steps):
    from sparkstreamer.backends.minimax_h3.sgf_attention_av import SparkARRawAVKVCache
    from sparkstreamer.backends.minimax_h3.sgf_rollout_av import av_rollout_forward
    from sparkstreamer.backends.minimax_h3.torch_flow import make_shifted_schedule

    video_grid = make_shifted_schedule(steps + 1, shift=12.0)
    audio_grid = make_shifted_schedule(steps + 1, shift=3.0)
    cache, videos, audios = SparkARRawAVKVCache(), [], []
    one = torch.ones((), dtype=video_noise.dtype)
    bounds = inputs.plan.audio_chunk_bounds
    with torch.no_grad():
        for k in range(10):
            rows = inputs.plan.audio_row_latent[bounds[k] : (bounds[k] + bounds[k + 1]) // 2]
            video, audio = video_noise[:, :, 5 * k : 5 * k + 5], audio_noise[..., rows]
            for i in range(steps):
                v_vel, a_vel = av_rollout_forward(
                    model, inputs, k, video, audio, video_grid.timesteps[i], audio_grid.timesteps[i], cache
                )
                video = video + (video_grid.sigmas[i] - video_grid.sigmas[i + 1]).to(video.dtype) * v_vel
                audio = audio + (audio_grid.sigmas[i] - audio_grid.sigmas[i + 1]).to(audio.dtype) * a_vel
            videos.append(video)
            audios.append(audio)
            av_rollout_forward(model, inputs, k, video, audio, one, one, cache, commit=True)
    cache.clear()
    return torch.cat(videos, 2), torch.cat(audios, 3)


@pytest.mark.parametrize("rola", [False, True])
@pytest.mark.parametrize("steps", [4, 8, 29])
def test_chunk_euler_is_h3_euler_to_sigma_zero(monkeypatch, single_thread, rola, steps) -> None:
    from sparkstreamer.backends.minimax_h3.eval_sampler import SparkARChunkEuler, h3_chunk_euler_rollout_av

    _flash_stub(monkeypatch)
    model = _tiny_model(rola=rola).double().eval()
    core = _TinyAVSampleCore(model, torch.zeros(2, 32, 263), torch.device("cpu"), {
        "objective": "flow_matching", "flow_matching": {"time_sampling": "uniform"}, "audio_lag_latents": LAG,
    })
    inputs, video_noise, audio_noise, generator = _euler_inputs(core, torch.float64)
    state = generator.get_state()
    video, audio = h3_chunk_euler_rollout_av(
        student=model, inputs=inputs, video_noise=video_noise, audio_noise=audio_noise, sampler=SparkARChunkEuler(steps)
    )
    assert torch.equal(generator.get_state(), state)
    assert video.shape == (1, 24, 50, 8, 8) and audio.shape == (1, 2, 32, inputs.plan.num_audio_latents)
    want_video, want_audio = _written_out_chunk_euler(model, inputs, video_noise, audio_noise, steps)
    torch.testing.assert_close(video, want_video, rtol=0, atol=1e-6)
    torch.testing.assert_close(audio, want_audio, rtol=0, atol=1e-6)


def test_four_step_chunk_euler_is_the_deterministic_sgf_relay(monkeypatch, single_thread) -> None:
    from sparkstreamer.backends.minimax_h3.eval_sampler import SparkARChunkEuler, h3_chunk_euler_rollout_av
    from sparkstreamer.backends.minimax_h3.sgf_rollout_av import h3_sgf_rollout_av

    _flash_stub(monkeypatch)
    model = _tiny_model(rola=True).double().eval()
    core = _TinyAVSampleCore(model, torch.zeros(2, 32, 263), torch.device("cpu"), {
        "objective": "flow_matching", "flow_matching": {"time_sampling": "uniform"}, "audio_lag_latents": LAG,
    })
    inputs, video_noise, audio_noise, generator = _euler_inputs(core, torch.float64)
    video, audio = h3_chunk_euler_rollout_av(
        student=model, inputs=inputs, video_noise=video_noise, audio_noise=audio_noise, sampler=SparkARChunkEuler(4)
    )
    relay = h3_sgf_rollout_av(
        student=model, inputs=inputs, video_noise=video_noise, audio_noise=audio_noise,
        exit_index=3, generator=generator, relay_steps=3,
    )
    torch.testing.assert_close(video, relay.cache_target, rtol=0, atol=1e-12)
    torch.testing.assert_close(audio, relay.audio_target, rtol=0, atol=1e-12)


def test_generate_with_chunk_euler_keeps_the_draws(monkeypatch) -> None:
    from sparkstreamer.backends.minimax_h3 import eval_sampler, stage1_av
    from sparkstreamer.backends.minimax_h3.eval_sampler import SparkARChunkEuler

    _flash_stub(monkeypatch)
    core = _TinyAVSampleCore(_tiny_model(rola=True).eval(), torch.zeros(2, 32, 263), torch.device("cpu"), {
        "objective": "flow_matching", "flow_matching": {"time_sampling": "uniform"}, "audio_lag_latents": LAG,
    })
    assert core.supports_eval_sampler
    seen = {}

    def spy(name, function):
        def wrapped(**kwargs):
            seen[name] = (kwargs["video_noise"].clone(), kwargs["audio_noise"].clone(), kwargs["inputs"].anchor_rows.clone())
            return function(**kwargs)

        return wrapped

    monkeypatch.setattr(stage1_av, "h3_sgf_rollout_av", spy("sgf", stage1_av.h3_sgf_rollout_av))
    monkeypatch.setattr(eval_sampler, "h3_chunk_euler_rollout_av", spy("euler", eval_sampler.h3_chunk_euler_rollout_av))
    batch, sampler = _batch(), SparkARChunkEuler(6)
    video, audio = core.generate_joint(batch, noise_seed=11, num_inference_steps=6, sampler=sampler)
    assert video.shape == (1, 24, 47, 8, 8) and audio.shape == (2, 32, 263)
    assert torch.isfinite(video).all() and torch.isfinite(audio).all()
    again_v, again_a = core.generate(batch, noise_seed=11, num_inference_steps=6, sampler=sampler)
    assert torch.equal(again_v, video) and torch.equal(again_a, audio)
    sgf_v, _ = core.generate(batch, noise_seed=11, num_inference_steps=4)
    assert all(torch.equal(a, b) for a, b in zip(seen["sgf"], seen["euler"], strict=True))
    assert not torch.equal(sgf_v, video)
    other_v, _ = core.generate(batch, noise_seed=12, num_inference_steps=6, sampler=sampler)
    assert not torch.equal(other_v, video)
    with pytest.raises(ValueError, match="differs from the sampler"):
        core.generate(batch, noise_seed=11, num_inference_steps=4, sampler=sampler)
    with pytest.raises(ValueError, match="four denoiser evaluations"):
        core.generate(batch, noise_seed=11, num_inference_steps=6)


def test_flowmap_inference_example_samples_the_joint_anyflow_model() -> None:
    from sparkstreamer.backends.minimax_h3.eval_sampler import SparkARChunkFlowMap, h3_generation_settings, parse_eval_sampler

    def flowmap_infer() -> dict:
        config = _dense_anyflow_av()
        config["action"] = "infer"
        config["distributed"]["world_size"] = 4
        config["distributed"]["sequence_parallel_size"] = 2
        config["checkpoint"] = {"resume_from": "/path/to/stage1-av-ckpt", "weight_source": "ema"}
        config["runtime"].pop("validation_output_dir", None)
        for key in ("history", "loss_camera_conditions", "loss_camera_chunks"):
            config["validation"].pop(key, None)
        config["validation"]["passes"] = ["live", "ema"]
        config["inference"] = {"eval_sampler": {"name": "chunk_flowmap", "num_steps": 4, "grid": "video_uniform"}}
        return config

    config = flowmap_infer()
    assert validate_h3_config(config).stage == "stage1"
    sampler = parse_eval_sampler(config)
    assert sampler == SparkARChunkFlowMap(4, "video_uniform")
    video, audio = sampler.sigmas()
    assert video == [1.0, 0.75, 0.5, 0.25, 0.0]
    assert audio == pytest.approx([1.0, 0.4286, 0.2, 0.0769, 0.0], abs=1e-4)
    stage2_video, stage2_audio = SparkARChunkFlowMap(4, "progress_uniform").sigmas()
    assert stage2_video == pytest.approx([1.0, 0.973, 0.9231, 0.8, 0.0], abs=1e-3)
    assert stage2_audio == pytest.approx([1.0, 0.9, 0.75, 0.5, 0.0], abs=1e-6)
    settings = h3_generation_settings(config)
    assert settings.num_inference_steps == 4 and settings.case_metadata["sample_solver"] == "chunk_flowmap"
    plain = _infer_stage1_av("causal-multi-dense-fm.yaml")
    plain["inference"] = {"eval_sampler": {"name": "chunk_flowmap"}}
    with pytest.raises(ConfigurationError, match="chunk_flowmap requires anyflow_forward_map"):
        validate_h3_config(plain)
    bad_grid = flowmap_infer()
    bad_grid["inference"]["eval_sampler"]["grid"] = "shift3"
    with pytest.raises(ConfigurationError, match="grid must be one of"):
        validate_h3_config(bad_grid)


def _history_rollout(sampler_name):
    from sparkstreamer.backends.minimax_h3.eval_sampler import (
        SparkARChunkEuler,
        SparkARChunkFlowMap,
        h3_chunk_euler_rollout_av,
        h3_chunk_flowmap_rollout_av,
    )

    if sampler_name == "chunk_euler":
        model = _tiny_model().double().eval()
        cfg = {"objective": "flow_matching", "flow_matching": {"time_sampling": "uniform"}, "audio_lag_latents": LAG}
        sampler, rollout = SparkARChunkEuler(4), h3_chunk_euler_rollout_av
    else:
        model = _anyflow_model().double().eval()
        cfg = {**JOINT, "audio_lag_latents": LAG}
        sampler, rollout = SparkARChunkFlowMap(4), h3_chunk_flowmap_rollout_av
    core = _TinyAVSampleCore(model, torch.zeros(2, 32, 263), torch.device("cpu"), cfg)
    inputs, video_noise, audio_noise, _ = _euler_inputs(core, torch.float64)

    def run(**history):
        return rollout(
            student=model, inputs=inputs, video_noise=video_noise, audio_noise=audio_noise, sampler=sampler, **history
        )

    return run, inputs


@pytest.mark.parametrize("sampler_name", ["chunk_euler", "chunk_flowmap"])
def test_real_history_commits_the_given_chunks(monkeypatch, single_thread, sampler_name) -> None:
    _flash_stub(monkeypatch)
    run, inputs = _history_rollout(sampler_name)
    video, audio = run()
    again_v, again_a = run(history_video=video[:, :, :47].clone(), history_audio=audio[..., :263].clone())
    assert torch.equal(again_v, video) and torch.equal(again_a, audio)
    generator = torch.Generator().manual_seed(3)
    other_v = torch.randn(1, 24, 47, 8, 8, generator=generator, dtype=torch.float64)
    other_a = torch.randn(1, 2, 32, 263, generator=generator, dtype=torch.float64)
    real_v, real_a = run(history_video=other_v, history_audio=other_a)
    first = inputs.chunk_latents(0).numel()
    assert torch.equal(real_v[:, :, :5], video[:, :, :5]) and torch.equal(real_a[..., :first], audio[..., :first])
    assert not torch.allclose(real_v[:, :, 5:], video[:, :, 5:])
    assert not torch.allclose(real_a[..., first:], audio[..., first:])
    video_only_v, video_only_a = run(history_video=other_v)
    assert not torch.allclose(video_only_v[:, :, 5:], video[:, :, 5:]) and not torch.equal(video_only_a, real_a)
    audio_only_v, audio_only_a = run(history_audio=other_a)
    assert not torch.allclose(audio_only_a[..., first:], audio[..., first:]) and not torch.equal(audio_only_v, real_v)


def test_generate_commits_real_history_from_the_batch(monkeypatch) -> None:
    from sparkstreamer.backends.minimax_h3 import eval_sampler

    _flash_stub(monkeypatch)
    core = _TinyAVSampleCore(_anyflow_model().eval(), torch.zeros(2, 32, 263), torch.device("cpu"), {**JOINT, "audio_lag_latents": LAG})
    seen = {}
    real = eval_sampler.h3_chunk_flowmap_rollout_av

    def spy(**kwargs):
        seen.update(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(eval_sampler, "h3_chunk_flowmap_rollout_av", spy)
    batch = _batch()
    base_v, base_a = core.generate(batch, noise_seed=11, num_inference_steps=4)
    assert seen["history_video"] is None and seen["history_audio"] is None
    gt_v, gt_a = core.generate(batch, noise_seed=11, num_inference_steps=4, history="gt")
    assert torch.equal(seen["history_video"], batch.target_latents.unsqueeze(0).float())
    assert torch.equal(seen["history_audio"], batch.audio_latents.unsqueeze(0).float())
    assert torch.equal(gt_v[:, :, :5], base_v[:, :, :5]) and not torch.equal(gt_v, base_v)
    core.generate(batch, noise_seed=11, num_inference_steps=4, history="gt_audio")
    assert seen["history_video"] is None and seen["history_audio"] is not None
    silent = _batch(present=False)
    core.generate(silent, noise_seed=11, num_inference_steps=4, history="gt")
    assert seen["history_video"] is not None and seen["history_audio"] is None
    silent_v, silent_a = core.generate(silent, noise_seed=11, num_inference_steps=4, history="gt_audio")
    own_v, own_a = core.generate(silent, noise_seed=11, num_inference_steps=4)
    assert torch.equal(silent_v, own_v) and torch.equal(silent_a, own_a)
    with pytest.raises(ValueError, match="must be one of"):
        core.generate(batch, noise_seed=11, num_inference_steps=4, history="teacher")


def test_history_is_recorded_in_the_generation_settings() -> None:
    from sparkstreamer.backends.minimax_h3.eval_sampler import h3_generation_settings

    config = {
        "validation": {"num_inference_steps": 4, "history": "gt"},
        "inference": {"eval_sampler": {"name": "chunk_euler", "num_steps": 29}},
    }
    settings = h3_generation_settings(config)
    assert settings.case_metadata["diag_history"] == "gt" and settings.history == "gt"
    assert settings.case_metadata["eval_sampler"]["num_steps"] == 29
    sgf = h3_generation_settings({"validation": {"num_inference_steps": 4, "history": "gt_video"}})
    assert sgf.sampler is None and sgf.history == "gt_video" and sgf.num_inference_steps == 4
    assert sgf.case_metadata == {"diag_history": "gt_video"}
    config["validation"].pop("history")
    default = h3_generation_settings(config)
    assert "diag_history" not in default.case_metadata and default.history == "self"
    with pytest.raises(ValueError, match="validation.history must be one of"):
        h3_generation_settings({"validation": {"num_inference_steps": 4, "history": "teacher"}})
