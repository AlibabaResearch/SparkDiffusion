# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

from dataclasses import dataclass, fields, replace

import numpy as np

from .layout import (
    AUDIO_TAG,
    SparkARPackedLayout,
    _indices,
    build_stage1_layout,
)
from .geometry import frame_position_grid

CLEAN_AUDIO_ROLE = 4
NOISY_AUDIO_ROLE = 5

AUDIO_LAYOUTS = ("prefix", "chunk_causal")
AUDIO_WINDOW_RULES = ("time_trim", "none")
_CHUNK_AUDIO_NUMERATOR = 85
_CHUNK_AUDIO_DENOMINATOR = 3


def audio_chunk_ids(num_audio_latents: int, *, lag_latents: int) -> np.ndarray:

    if lag_latents < 0:
        raise ValueError("audio lag_latents must be non-negative")
    ends = np.arange(1, num_audio_latents + 1, dtype=np.int64) + int(lag_latents)
    return (
        _CHUNK_AUDIO_DENOMINATOR * ends + _CHUNK_AUDIO_NUMERATOR - 1
    ) // _CHUNK_AUDIO_NUMERATOR - 1


def audio_latents_for_chunks(num_chunks: int, *, lag_latents: int) -> int:

    if num_chunks <= 0:
        raise ValueError("num_chunks must be positive")
    count = (_CHUNK_AUDIO_NUMERATOR * num_chunks) // _CHUNK_AUDIO_DENOMINATOR - int(lag_latents)
    if count <= 0:
        raise ValueError(f"audio lag {lag_latents} leaves no audio for {num_chunks} chunks")
    return count


def audio_window_start(first_chunk: int) -> int:

    return -(-_CHUNK_AUDIO_NUMERATOR * int(first_chunk) // _CHUNK_AUDIO_DENOMINATOR)


def audio_time_shift(first_chunk: int) -> float:

    return _CHUNK_AUDIO_NUMERATOR * float(first_chunk) / _CHUNK_AUDIO_DENOMINATOR


@dataclass(frozen=True)
class SparkARAVPackedLayout(SparkARPackedLayout):

    clean_audio_indices: np.ndarray | None = None
    noisy_audio_indices: np.ndarray | None = None
    audio_row_chunk: np.ndarray | None = None
    audio_row_latent: np.ndarray | None = None
    audio_row_order: np.ndarray | None = None
    audio_chunk_bounds: tuple[int, ...] = ()
    num_audio_latents: int = 0
    audio_lag_latents: int = 0
    audio_region_indices: np.ndarray | None = None
    audio_trim_indices: np.ndarray | None = None
    audio_trim_chunk_bounds: tuple[int, ...] = ()

    @property
    def num_audio_region_rows(self) -> int:
        return int(self.audio_chunk_bounds[-1])

    @property
    def video_row_offset(self) -> int:

        return len(self.condition_indices) + 2 * self.num_audio_region_rows

    @property
    def noisy_audio_output_slice(self) -> slice:

        rows = self.num_audio_region_rows
        return slice(rows, 2 * rows)


def build_stage1_av_layout(
    text_token_tags: object,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    *,
    audio_lag_latents: int,
    patch_size: tuple[int, int, int] = (1, 2, 2),
    audio_channels: int = 2,
    keyframe_anchors: tuple[str, ...] = ("first",),
    chunk_latent_frames: int = 5,
    window_chunks: int = 6,
) -> SparkARAVPackedLayout:

    if audio_channels != 2:
        raise ValueError("H3 audio is stereo")
    base = build_stage1_layout(
        text_token_tags,
        num_latent_frames,
        latent_height,
        latent_width,
        0,
        patch_size=patch_size,
        audio_channels=audio_channels,
        keyframe_anchors=keyframe_anchors,
        chunk_latent_frames=chunk_latent_frames,
        window_chunks=window_chunks,
    )
    num_chunks = num_latent_frames // chunk_latent_frames
    audio = _audio_region(num_chunks, lag_latents=audio_lag_latents, audio_channels=audio_channels)
    order, row_chunk, row_latent = audio.order, audio.row_chunk, audio.row_latent
    bounds, latents, region_indices = audio.bounds, audio.latents, audio.region_indices
    region = int(order.size)

    num_text = int(base.text_indices.size)
    condition_rows = int(base.condition_indices.size)
    audio_positions = _audio_positions(audio, num_text, latent_height, latent_width, patch_size)

    insert = 2 * region

    def shifted(indices: np.ndarray) -> np.ndarray:
        return np.where(indices >= condition_rows, indices + insert, indices)

    position_ids = np.concatenate(
        (
            base.position_ids[:condition_rows],
            audio_positions,
            audio_positions,
            base.position_ids[condition_rows:],
        ),
        axis=0,
    )
    sequence_length = int(position_ids.shape[0])
    clean_audio = _indices(condition_rows, condition_rows + region)
    noisy_audio = _indices(condition_rows + region, condition_rows + insert)
    audio_indices = np.concatenate((clean_audio, noisy_audio))

    def spread(values: np.ndarray, audio_clean: int, audio_noisy: int) -> np.ndarray:
        return np.concatenate(
            (
                values[:condition_rows],
                np.full(region, audio_clean, dtype=values.dtype),
                np.full(region, audio_noisy, dtype=values.dtype),
                values[condition_rows:],
            )
        )

    token_tags = spread(base.token_tags, AUDIO_TAG, AUDIO_TAG)
    row_roles = spread(base.row_roles, CLEAN_AUDIO_ROLE, NOISY_AUDIO_ROLE)
    chunk_ids = spread(base.target_video_chunk_ids, -1, -1)
    noisy_video = shifted(base.noisy_video_indices)
    if sequence_length != base.sequence_length + insert:
        raise AssertionError("H3 AV layout length")

    return SparkARAVPackedLayout(
        position_ids=position_ids,
        token_tags=token_tags,
        video_indices=shifted(base.video_indices),
        audio_indices=audio_indices,
        text_indices=base.text_indices,
        condition_indices=base.condition_indices,
        target_indices=np.concatenate((noisy_audio, noisy_video)),
        condition_video_indices=base.condition_video_indices,
        audio_condition_indices=base.audio_condition_indices,
        clean_video_indices=shifted(base.clean_video_indices),
        noisy_video_indices=noisy_video,
        target_video_indices=noisy_video,
        target_audio_indices=noisy_audio,
        camera_video_indices=shifted(base.camera_video_indices),
        camera_frame_ids=base.camera_frame_ids,
        row_roles=row_roles,
        target_video_chunk_ids=chunk_ids,
        num_condition_video_rows=base.num_condition_video_rows,
        num_condition_audio_rows=0,
        num_clean_video_rows=base.num_clean_video_rows,
        num_noisy_video_rows=base.num_noisy_video_rows,
        rows_per_video_frame=base.rows_per_video_frame,
        latent_height=latent_height,
        latent_width=latent_width,
        patch_size=patch_size,
        stage="stage1",
        window_chunks=window_chunks,
        chunk_latent_frames=chunk_latent_frames,
        clean_audio_indices=clean_audio,
        noisy_audio_indices=noisy_audio,
        audio_row_chunk=row_chunk,
        audio_row_latent=row_latent,
        audio_row_order=order,
        audio_chunk_bounds=tuple(int(b) for b in bounds),
        num_audio_latents=latents,
        audio_lag_latents=int(audio_lag_latents),
        audio_region_indices=region_indices,
        audio_trim_indices=audio.trim_indices,
        audio_trim_chunk_bounds=audio.trim_bounds,
    )


@dataclass(frozen=True)
class _AudioRegion:

    order: np.ndarray
    row_chunk: np.ndarray
    row_latent: np.ndarray
    row_channel: np.ndarray
    bounds: tuple[int, ...]
    latents: int
    region_indices: np.ndarray
    trim_indices: np.ndarray
    trim_bounds: tuple[int, ...]


def _audio_region(num_chunks: int, *, lag_latents: int, audio_channels: int = 2) -> _AudioRegion:
    latents = audio_latents_for_chunks(num_chunks, lag_latents=lag_latents)
    chunk_of = audio_chunk_ids(latents, lag_latents=lag_latents)
    if chunk_of.max() != num_chunks - 1:
        raise ValueError("audio chunk assignment differs from the video chunks")
    starts = np.searchsorted(chunk_of, np.arange(num_chunks + 1), side="left")
    order, row_chunk, row_latent, row_channel, bounds = [], [], [], [], [0]
    for chunk in range(num_chunks):
        js = np.arange(starts[chunk], starts[chunk + 1], dtype=np.int64)
        for channel in range(audio_channels):
            order.append(channel * latents + js)
            row_chunk.append(np.full(js.size, chunk, dtype=np.int64))
            row_latent.append(js)
            row_channel.append(np.full(js.size, channel, dtype=np.int64))
        bounds.append(bounds[-1] + audio_channels * js.size)
    order, row_chunk, row_latent, row_channel = (
        np.concatenate(x).astype(np.int64) for x in (order, row_chunk, row_latent, row_channel)
    )
    region_indices = _indices(0, int(order.size))
    trimmed, trim_bounds = [], [0]
    for chunk in range(num_chunks):
        chunk_rows = region_indices[bounds[chunk] : bounds[chunk + 1]]
        kept = chunk_rows[row_latent[chunk_rows] >= audio_window_start(chunk)]
        trimmed.append(kept)
        trim_bounds.append(trim_bounds[-1] + int(kept.size))
    return _AudioRegion(
        order=order,
        row_chunk=row_chunk,
        row_latent=row_latent,
        row_channel=row_channel,
        bounds=tuple(int(b) for b in bounds),
        latents=int(latents),
        region_indices=region_indices,
        trim_indices=np.concatenate(trimmed),
        trim_bounds=tuple(trim_bounds),
    )


def _audio_positions(
    audio: _AudioRegion, num_text: int, latent_height: int, latent_width: int, patch_size: tuple[int, int, int]
) -> np.ndarray:
    _, patch_h, patch_w = patch_size
    _, width_grid = frame_position_grid(latent_height, latent_width, patch_h, patch_w)
    positions = np.zeros((int(audio.order.size), 3), dtype=np.float64)
    positions[:, 0] = num_text + audio.row_latent
    positions[:, 2] = np.where(audio.row_channel == 0, width_grid[0], width_grid[-1])
    return positions


@dataclass(frozen=True)
class SparkARAVRolloutPlan:

    position_ids: np.ndarray
    clean_audio_indices: np.ndarray
    audio_row_chunk: np.ndarray
    audio_row_latent: np.ndarray
    audio_row_order: np.ndarray
    audio_chunk_bounds: tuple[int, ...]
    num_audio_latents: int
    audio_lag_latents: int
    audio_region_indices: np.ndarray
    audio_trim_indices: np.ndarray
    audio_trim_chunk_bounds: tuple[int, ...]

    @property
    def num_audio_region_rows(self) -> int:
        return int(self.audio_chunk_bounds[-1])

    def to(self, device: object) -> SparkARAVRolloutPlan:
        import torch

        values = {
            item.name: torch.from_numpy(getattr(self, item.name)).to(device)
            for item in fields(self)
            if isinstance(getattr(self, item.name), np.ndarray)
        }
        return replace(self, **values)


def build_av_rollout_plan(
    text_token_tags: object,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    *,
    audio_lag_latents: int,
    patch_size: tuple[int, int, int] = (1, 2, 2),
    chunk_latent_frames: int = 5,
) -> SparkARAVRolloutPlan:

    if num_latent_frames <= 0 or num_latent_frames % chunk_latent_frames:
        raise ValueError("an AV rollout plan needs whole video chunks")
    audio = _audio_region(num_latent_frames // chunk_latent_frames, lag_latents=audio_lag_latents)
    num_text = int(np.asarray(text_token_tags, dtype=np.int64).size)
    return SparkARAVRolloutPlan(
        position_ids=_audio_positions(audio, num_text, latent_height, latent_width, patch_size),
        clean_audio_indices=audio.region_indices,
        audio_row_chunk=audio.row_chunk,
        audio_row_latent=audio.row_latent,
        audio_row_order=audio.order,
        audio_chunk_bounds=audio.bounds,
        num_audio_latents=audio.latents,
        audio_lag_latents=int(audio_lag_latents),
        audio_region_indices=audio.region_indices,
        audio_trim_indices=audio.trim_indices,
        audio_trim_chunk_bounds=audio.trim_bounds,
    )


def pack_audio(latents, layout: SparkARAVPackedLayout):

    batch, channels, width, frames = latents.shape
    if frames != layout.num_audio_latents:
        raise ValueError(f"expected {layout.num_audio_latents} audio latents, got {frames}")
    rows = latents.permute(0, 1, 3, 2).reshape(batch, channels * frames, width)
    return rows.index_select(1, layout.audio_row_order)


def unpack_audio(rows, layout: SparkARAVPackedLayout, channels: int = 2):

    import torch

    batch, count, width = rows.shape
    if count != layout.num_audio_region_rows:
        raise ValueError("audio rows differ from the layout's audio region")
    channel_major = torch.empty_like(rows).index_copy(1, layout.audio_row_order, rows)
    return channel_major.reshape(batch, channels, count // channels, width).permute(0, 1, 3, 2)


def build_stage1_av_row_timesteps(
    layout: SparkARAVPackedLayout,
    video_timestep,
    audio_timestep,
    *,
    keyframe_timestep: float = 0.999,
    device,
):

    import torch

    rows = torch.ones(layout.sequence_length, dtype=torch.float32, device=device)
    rows[layout.condition_video_indices] = float(keyframe_timestep)
    rows[layout.noisy_audio_indices] = audio_timestep.reshape(()).float()
    rows[layout.noisy_video_indices] = video_timestep.reshape(()).float()
    return torch.unique(rows, sorted=True, return_inverse=True)


def build_stage1_av_row_time_pairs(
    layout: SparkARAVPackedLayout,
    video_timestep,
    video_r_timestep,
    audio_timestep,
    *,
    audio_r_timestep=None,
    keyframe_timestep: float = 0.999,
    device,
):

    import torch

    rows = torch.ones(layout.sequence_length, dtype=torch.float32, device=device)
    rows[layout.condition_video_indices] = float(keyframe_timestep)
    rows[layout.noisy_audio_indices] = audio_timestep.reshape(()).float()
    rows[layout.noisy_video_indices] = video_timestep.reshape(()).float()
    targets = rows.clone()
    targets[layout.noisy_video_indices] = video_r_timestep.reshape(()).float()
    if audio_r_timestep is not None:
        targets[layout.noisy_audio_indices] = audio_r_timestep.reshape(()).float()
    pairs, indices = torch.unique(
        torch.stack((rows, targets), dim=1), sorted=True, dim=0, return_inverse=True
    )
    return pairs[:, 0], pairs[:, 1], indices


__all__ = [
    "AUDIO_LAYOUTS",
    "AUDIO_WINDOW_RULES",
    "CLEAN_AUDIO_ROLE",
    "NOISY_AUDIO_ROLE",
    "SparkARAVPackedLayout",
    "SparkARAVRolloutPlan",
    "audio_chunk_ids",
    "audio_latents_for_chunks",
    "audio_time_shift",
    "audio_window_start",
    "build_av_rollout_plan",
    "build_stage1_av_layout",
    "build_stage1_av_row_time_pairs",
    "build_stage1_av_row_timesteps",
    "pack_audio",
    "unpack_audio",
]
