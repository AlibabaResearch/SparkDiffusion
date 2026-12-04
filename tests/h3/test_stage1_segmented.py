# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")
h3 = pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")

from sparkstreamer.backends.minimax_h3.layout import build_stage1_layout
from sparkstreamer.backends.minimax_h3.mask import build_stage1_window_mask
from sparkstreamer.backends.minimax_h3.model import SparkARH3Transformer3DModel
from sparkstreamer.backends.minimax_h3.sgf_attention import (
    SparkARSGFAttention,
    prepare_sgf_rotaries,
    sgf_attention,
)
from sparkstreamer.backends.minimax_h3.stage1_segmented import segment_cameras

CHUNKS = 7
FRAMES = 5 * CHUNKS
HEADS = 2


def _layout():
    raw = build_stage1_layout([1, 1, 2], FRAMES, 4, 4, num_audio_latents=3)
    return raw, raw.to("cpu")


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


def _stage1_reference(q, k, v, raw, layout, rope, views, intrinsics):
    rotary = rope(layout.position_ids)
    q = h3._apply_rotary_emb(q, *rotary)
    k = h3._apply_rotary_emb(k, *rotary)
    q, k, v, apply_output, indices = SparkARH3Transformer3DModel._prepare_prope(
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
    assert indices is None
    mask = torch.from_numpy(build_stage1_window_mask(raw))
    output = _sdpa(q, k, v, mask)
    return apply_output(output.transpose(1, 2)).transpose(1, 2)


def _segmented(q, k, v, layout, rope, views, intrinsics, **modes):
    viewmats, camera_K = segment_cameras(layout, views, intrinsics, layout.camera_frame_ids)
    control = SparkARSGFAttention(
        layout, viewmats, camera_K, "replay", num_chunks=CHUNKS, **modes
    )
    control = prepare_sgf_rotaries(control, rope)
    return sgf_attention(
        q, k, v, control=control, layer=0, apply_rotary=h3._apply_rotary_emb, attend=_sdpa
    )


def _inputs(dtype, sequence):
    generator = torch.Generator().manual_seed(0)
    shape = (1, sequence, HEADS, 128)
    q, k, v = (
        torch.randn(shape, generator=generator, dtype=dtype).requires_grad_() for _ in range(3)
    )
    views, intrinsics = _cameras(generator, torch.float32)
    weight = torch.randn(shape, generator=generator, dtype=dtype)
    return q, k, v, views, intrinsics, weight


@pytest.mark.parametrize(
    ("dtype", "tolerance"), [(torch.float64, 1e-10), (torch.float32, 1e-5)]
)
def test_absolute_unbounded_segmentation_matches_stage1_mask(dtype, tolerance) -> None:
    raw, layout = _layout()
    rope = h3.MiniMaxH3RotaryPosEmbed()
    q, k, v, views, intrinsics, weight = _inputs(dtype, layout.sequence_length)

    expected = _stage1_reference(q, k, v, raw, layout, rope, views, intrinsics)
    expected_grads = torch.autograd.grad((expected * weight).sum(), (q, k, v))
    actual = _segmented(
        q, k, v, layout, rope, views, intrinsics,
        position_mode="absolute", clean_history="unbounded",
    )
    actual_grads = torch.autograd.grad((actual * weight).sum(), (q, k, v))

    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    for got, want in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(got, want, rtol=tolerance, atol=tolerance)


def test_windowed_clean_history_differs_from_stage1_only_on_late_clean_chunks() -> None:
    raw, layout = _layout()
    rope = h3.MiniMaxH3RotaryPosEmbed()
    q, k, v, views, intrinsics, _ = _inputs(torch.float64, layout.sequence_length)
    with torch.no_grad():
        expected = _stage1_reference(q, k, v, raw, layout, rope, views, intrinsics)
        actual = _segmented(
            q, k, v, layout, rope, views, intrinsics,
            position_mode="absolute", clean_history="window",
        )
    late_clean = torch.zeros(layout.sequence_length, dtype=torch.bool)
    chunk_ids = layout.target_video_chunk_ids
    late_clean[layout.clean_video_indices] = chunk_ids[layout.clean_video_indices] >= 6
    torch.testing.assert_close(actual[:, ~late_clean], expected[:, ~late_clean], rtol=1e-10, atol=1e-10)
    assert not torch.allclose(actual[:, late_clean], expected[:, late_clean])


def test_segment_cameras_accepts_frame_and_token_aligned_stage1_cameras() -> None:
    _, layout = _layout()
    views, intrinsics = _cameras(torch.Generator().manual_seed(1), torch.float32)
    framed = segment_cameras(layout, views, intrinsics, layout.camera_frame_ids)
    rows = layout.rows_per_video_frame
    anchor_rows = layout.num_condition_video_rows

    def tokens(value):
        per_row = value.repeat_interleave(rows, dim=1)
        return torch.cat((per_row[:, :1].expand(-1, anchor_rows, *value.shape[2:]), per_row, per_row), 1)

    tokened = segment_cameras(layout, tokens(views), tokens(intrinsics), None)
    assert framed[0].shape == (1, FRAMES + 1, 4, 4)
    for got, want in zip(tokened, framed, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_segmentation_modes_are_validated() -> None:
    _, layout = _layout()
    views = torch.eye(4).repeat(1, FRAMES + 1, 1, 1)
    intrinsics = torch.eye(3).repeat(1, FRAMES + 1, 1, 1)
    rope = h3.MiniMaxH3RotaryPosEmbed()
    control = SparkARSGFAttention(layout, views, intrinsics, "replay", num_chunks=CHUNKS)
    with pytest.raises(ValueError, match="requires absolute"):
        prepare_sgf_rotaries(replace(control, clean_history="unbounded"), rope)
    with pytest.raises(ValueError, match="rollout supports only"):
        prepare_sgf_rotaries(replace(control, mode="rollout", position_mode="absolute"), rope)
    with pytest.raises(ValueError, match="position_mode"):
        prepare_sgf_rotaries(replace(control, position_mode="global"), rope)
