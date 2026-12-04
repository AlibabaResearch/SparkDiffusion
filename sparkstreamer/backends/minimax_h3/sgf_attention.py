# Copyright 2026 SolarWM Contributors.
# Copyright (c) 2026 Alibaba Group Holding Limited. (modifications)
# SPDX-License-Identifier: Apache-2.0
# Modified from SolarWM: https://github.com/Junchao-cs/SolarWM (ce1da4e7705391eda8eeda6016c0fd3f614b975e).


from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from .sgf_plus import writer_chunk
from .torch_geometry import native_video_position_grid
from .torch_prope import prope_qkv_separate


@dataclass
class SparkARRawKVCache:

    layers: dict[int, list[tuple[int, torch.Tensor, torch.Tensor]]] = field(default_factory=dict)

    def history(self, layer: int, chunk_index: int):
        entries = self.layers.get(layer, [])
        expected = list(range(max(0, chunk_index - 5), chunk_index))
        if [entry[0] for entry in entries] != expected:
            raise RuntimeError(f"H3 KV history differs at layer={layer}, chunk={chunk_index}")
        return entries

    def commit(self, layer: int, chunk_index: int, key, value):
        if torch.is_grad_enabled():
            raise RuntimeError("H3 raw KV commits must be detached no-grad forwards")
        entries = self.history(layer, chunk_index)
        self.layers[layer] = [
            *entries,
            (chunk_index, key.detach().clone(), value.detach().clone()),
        ][-5:]

    def clear(self):
        self.layers.clear()


@dataclass(frozen=True)
class SparkARSGFAttention:
    layout: Any
    viewmats: torch.Tensor
    intrinsics: torch.Tensor
    mode: str
    chunk_index: int = 0
    cache: SparkARRawKVCache | None = None
    commit_cache: bool = False
    num_chunks: int = 10
    position_mode: str = "local"
    clean_history: str = "window"
    prefix_rotary: Any = None
    window_rotaries: Any = None
    absolute_rotary: Any = None
    rola_checkpoint: bool = False
    deterministic_attention: bool = False
    use_rola: bool = True
    condition_copy: int = 0


def _validate_segmentation(control: SparkARSGFAttention) -> None:
    if control.num_chunks <= 0:
        raise ValueError("H3 SGF num_chunks must be positive")
    if control.position_mode not in {"local", "absolute"}:
        raise ValueError("H3 SGF position_mode must be local or absolute")
    if control.clean_history not in {"window", "unbounded"}:
        raise ValueError("H3 SGF clean_history must be window or unbounded")
    if control.mode == "rollout" and (
        control.position_mode != "local" or control.clean_history != "window"
    ):
        raise ValueError("H3 SGF rollout supports only local positions and windowed history")
    if control.clean_history == "unbounded" and control.position_mode != "absolute":
        raise ValueError("H3 SGF unbounded clean history requires absolute positions")


def prepare_sgf_rotaries(control: SparkARSGFAttention, rope):
    from dataclasses import replace

    _validate_segmentation(control)
    layout = control.layout
    prefix = int(layout.condition_indices.numel()) + int(layout.audio_indices.numel())
    if control.position_mode == "absolute":
        absolute = rope(layout.position_ids)
        return replace(
            control,
            prefix_rotary=_slice_rotary(absolute, 0, prefix),
            absolute_rotary=absolute,
        )
    rotations = {}
    for frames in (5, 10, 15, 20, 25, 30):
        positions = native_video_position_grid(
            frames,
            layout.latent_height,
            layout.latent_width,
            patch_size=layout.patch_size,
            origin=float(layout.text_indices.numel()),
        ).to(layout.position_ids.device)
        rotations[frames] = rope(positions)
    return replace(
        control, prefix_rotary=rope(layout.position_ids[:prefix]), window_rotaries=rotations
    )


def _slice_rotary(rotary, start, stop):
    return tuple(value[start:stop] for value in rotary)


def _cat_rotary(*rotaries):
    return tuple(torch.cat(parts, dim=0) for parts in zip(*rotaries, strict=True))


def sgf_attention(
    q,
    k,
    v,
    *,
    control: SparkARSGFAttention,
    layer: int,
    apply_rotary,
    attend,
    rola=None,
    rola_head_offset=0,
    rola_context=None,
):
    if not control.use_rola:
        rola = rola_context = None
    layout = control.layout
    condition_rows = int(layout.condition_indices.numel())
    prefix = condition_rows + int(layout.audio_indices.numel())
    rows = int(layout.rows_per_video_frame)
    chunk_rows = 5 * rows
    target_rows = control.num_chunks * chunk_rows
    expected_video = 2 * control.num_chunks * 5 if control.mode == "replay" else 5
    copy = int(control.condition_copy)
    if copy and (control.mode != "replay" or copy != prefix):
        raise ValueError("H3 SGF condition copy must be a replay copy of the whole prefix")
    copy_start = prefix + expected_video * rows
    if q.shape[1] != copy_start + copy:
        raise ValueError("H3 SGF packed query shape differs from its rollout/replay layout")
    if control.prefix_rotary is None:
        raise ValueError("H3 SGF rotaries must be prepared before attention")
    if control.mode not in {"rollout", "replay"}:
        raise ValueError("H3 SGF attention mode must be rollout or replay")
    _validate_segmentation(control)
    batch = q.shape[0]

    prefix_view = torch.eye(4, device=q.device, dtype=torch.float32).repeat(batch, prefix, 1, 1)
    prefix_K = torch.eye(3, device=q.device, dtype=torch.float32).repeat(batch, prefix, 1, 1)
    anchor_indices = layout.condition_video_indices
    prefix_view[:, anchor_indices] = control.viewmats[:, :1]
    prefix_K[:, anchor_indices] = control.intrinsics[:, :1]

    def camera_for_frames(start, stop):
        return (
            control.viewmats[:, 1 + start : 1 + stop].repeat_interleave(rows, dim=1),
            control.intrinsics[:, 1 + start : 1 + stop].repeat_interleave(rows, dim=1),
        )

    def calculate(query, key, value, qr, kr, qcam, kcam):
        query = apply_rotary(query, *qr)
        key = apply_rotary(key, *kr)
        query, key, value, output_basis = prope_qkv_separate(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            query_viewmats=qcam[0],
            query_K=qcam[1],
            key_viewmats=kcam[0],
            key_K=kcam[1],
        )
        output = attend(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2))
        return output_basis(output.transpose(1, 2)).transpose(1, 2)

    prefix_cam = (prefix_view, prefix_K)

    def prefix_outputs(base):
        result = [
            calculate(
                q[:, base : base + condition_rows],
                k[:, base : base + condition_rows],
                v[:, base : base + condition_rows],
                _slice_rotary(control.prefix_rotary, 0, condition_rows),
                _slice_rotary(control.prefix_rotary, 0, condition_rows),
                (prefix_view[:, :condition_rows], prefix_K[:, :condition_rows]),
                (prefix_view[:, :condition_rows], prefix_K[:, :condition_rows]),
            )
        ]
        if prefix > condition_rows:
            result.append(
                calculate(
                    q[:, base + condition_rows : base + prefix],
                    k[:, base : base + prefix],
                    v[:, base : base + prefix],
                    _slice_rotary(control.prefix_rotary, condition_rows, prefix),
                    control.prefix_rotary,
                    (prefix_view[:, condition_rows:prefix], prefix_K[:, condition_rows:prefix]),
                    prefix_cam,
                )
            )
        return result

    outputs = prefix_outputs(0)

    chunk_specs = (
        [(False, i) for i in range(control.num_chunks)]
        + [(True, i) for i in range(control.num_chunks)]
        if control.mode == "replay"
        else [(True, control.chunk_index)]
    )
    for noisy, index in chunk_specs:
        unbounded = control.clean_history == "unbounded" and not noisy
        first = 0 if unbounded else max(0, index - 5)
        local_frames = (index - first + 1) * 5
        pstart = copy_start if copy and noisy else 0
        if control.mode == "replay":
            qstart = prefix + (target_rows if noisy else 0) + index * chunk_rows
            clean_start = prefix + first * chunk_rows
            clean_stop = prefix + index * chunk_rows
            history_keys, history_values = (
                k[:, clean_start:clean_stop],
                v[:, clean_start:clean_stop],
            )
        else:
            if control.cache is None:
                raise ValueError("H3 rollout requires an explicit raw KV cache")
            qstart = prefix
            clean_start = clean_stop = None
            history = control.cache.history(layer, index)
            history_keys = (
                torch.cat([entry[1] for entry in history], dim=1) if history else k[:, :0]
            )
            history_values = (
                torch.cat([entry[2] for entry in history], dim=1) if history else v[:, :0]
            )
        qstop = qstart + chunk_rows
        key = torch.cat((k[:, pstart : pstart + prefix], history_keys, k[:, qstart:qstop]), dim=1)
        value = torch.cat((v[:, pstart : pstart + prefix], history_values, v[:, qstart:qstop]), dim=1)

        def geometry(index=index, first=first, local_frames=local_frames, qspan=(qstart, qstop),
                     clean=(clean_start, clean_stop)):
            if control.position_mode == "absolute":
                qrotary = _slice_rotary(control.absolute_rotary, *qspan)
                krotary = _cat_rotary(
                    control.prefix_rotary,
                    _slice_rotary(control.absolute_rotary, *clean),
                    qrotary,
                )
            else:
                rotary = control.window_rotaries[local_frames]
                qrotary = _slice_rotary(rotary, (local_frames - 5) * rows, local_frames * rows)
                krotary = _cat_rotary(control.prefix_rotary, rotary)
            current_camera = camera_for_frames(index * 5, (index + 1) * 5)
            window_camera = camera_for_frames(first * 5, (index + 1) * 5)
            key_camera = tuple(
                torch.cat((p, w), dim=1) for p, w in zip(prefix_cam, window_camera, strict=True)
            )
            return qrotary, krotary, current_camera, key_camera

        chunk_rola = rola_context if rola_context is not None and writer_chunk(control, noisy) else rola
        if chunk_rola is None or index < chunk_rola.config.dense_chunks:
            outputs.append(calculate(q[:, qstart:qstop], key, value, *geometry()))
        else:

            def rola_chunk(query, key, value, chunk_geometry, *, history_rows=history_keys.shape[1], module=chunk_rola):
                qr, kr, qcam, kcam = chunk_geometry
                return module(
                    query.transpose(1, 2),
                    key.transpose(1, 2),
                    value.transpose(1, 2),
                    prefix_rows=prefix,
                    current_key_start=prefix + history_rows,
                    head_offset=rola_head_offset,
                    query_rotary=qr,
                    key_rotary=kr,
                    query_viewmats=qcam[0],
                    query_K=qcam[1],
                    key_viewmats=kcam[0],
                    key_K=kcam[1],
                ).transpose(1, 2)

            if control.rola_checkpoint and control.mode == "replay" and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint

                spans = ((pstart, pstart + prefix), (clean_start, clean_stop), (qstart, qstop))

                def windowed(q_all, k_all, v_all, spans=spans, qspan=(qstart, qstop), chunk=rola_chunk,
                             chunk_geometry=geometry):
                    def window(x):
                        return torch.cat([x[:, a:b] for a, b in spans], dim=1)

                    return chunk(q_all[:, qspan[0] : qspan[1]], window(k_all), window(v_all), chunk_geometry())

                del key, value
                outputs.append(checkpoint(windowed, q, k, v, use_reentrant=False))
            else:
                outputs.append(rola_chunk(q[:, qstart:qstop], key, value, geometry()))
        if control.mode == "rollout" and control.commit_cache:
            control.cache.commit(layer, index, k[:, qstart:qstop], v[:, qstart:qstop])
    if copy:
        outputs.extend(prefix_outputs(copy_start))
    return torch.cat(outputs, dim=1)
