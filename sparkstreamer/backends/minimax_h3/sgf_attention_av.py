# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import torch

from .av_layout import AUDIO_WINDOW_RULES, audio_time_shift
from .sgf_attention import (
    SparkARSGFAttention,
    _cat_rotary,
    _validate_segmentation,
    prepare_sgf_rotaries,
)
from .sgf_plus import writer_chunk
from .torch_prope import prepare_prope_qkv_separate, prope_qkv_separate


@dataclass
class SparkARRawAVKVCache:

    layers: dict[int, list[tuple[int, Any, Any, Any, Any]]] = field(default_factory=dict)

    def history(self, layer: int, chunk_index: int):
        entries = self.layers.get(layer, [])
        expected = list(range(max(0, chunk_index - 5), chunk_index))
        if [entry[0] for entry in entries] != expected:
            raise RuntimeError(f"H3 AV KV history differs at layer={layer}, chunk={chunk_index}")
        return entries

    def commit(self, layer: int, chunk_index: int, audio_key, audio_value, video_key, video_value):
        if torch.is_grad_enabled():
            raise RuntimeError("H3 raw KV commits must be detached no-grad forwards")
        entries = self.history(layer, chunk_index)
        values = tuple(x.detach().clone() for x in (audio_key, audio_value, video_key, video_value))
        self.layers[layer] = [*entries, (chunk_index, *values)][-5:]

    def clear(self):
        self.layers.clear()


@dataclass(frozen=True)
class SparkARSGFAttentionAV(SparkARSGFAttention):
    audio_window_rule: str = "time_trim"
    audio_rotaries: Any = None
    audio_plan: Any = None
    audio_windows: Any = None
    camera_cache: dict = field(default_factory=dict, compare=False, repr=False)
    geometry_cache: dict = field(default_factory=dict, compare=False, repr=False)
    prope_cache: dict = field(default_factory=dict, compare=False, repr=False)


def _index_rotary(rotary, index):
    return tuple(value.index_select(0, index) for value in rotary)


def _window_firsts(control: SparkARSGFAttentionAV) -> set[int]:
    if control.mode == "replay":
        firsts = {max(0, k - 5) for k in range(control.num_chunks)}
        if control.clean_history == "unbounded":
            firsts.add(0)
        return firsts
    return {max(0, control.chunk_index - 5)}


def _plan(control: SparkARSGFAttentionAV) -> Any:
    return control.audio_plan if control.mode == "rollout" else control.layout


def _validate_av(control: SparkARSGFAttentionAV) -> None:
    _validate_segmentation(control)
    if control.mode not in {"replay", "rollout"}:
        raise ValueError("H3 AV attention mode must be rollout or replay")
    if control.audio_window_rule not in AUDIO_WINDOW_RULES:
        raise ValueError(f"audio_window_rule must be one of {AUDIO_WINDOW_RULES}")
    if control.mode == "rollout" and (control.audio_plan is None or control.cache is None):
        raise ValueError("H3 AV rollout needs its audio_plan and a raw AV KV cache")
    if len(_plan(control).audio_chunk_bounds) != control.num_chunks + 1:
        raise ValueError("H3 AV layout audio chunks differ from num_chunks")


def prepare_sgf_rotaries_av(control: SparkARSGFAttentionAV, rope) -> SparkARSGFAttentionAV:
    _validate_av(control)
    layout = control.layout
    condition_rows = len(layout.condition_indices)
    plan = _plan(control)
    audio_windows = {}
    chunks = range(control.num_chunks) if control.mode == "replay" else (control.chunk_index,)
    for index in chunks:
        firsts = {max(0, index - 5)}
        if control.mode == "replay" and control.clean_history == "unbounded":
            firsts.add(0)
        own = plan.audio_region_indices[plan.audio_chunk_bounds[index] : plan.audio_chunk_bounds[index + 1]]
        for first in firsts:
            history = window_audio_rows(
                plan, first, index, trim=control.audio_window_rule == "time_trim",
                device=layout.position_ids.device,
            )
            audio_windows[first, index] = (own, history, torch.cat((history, own)))
    control = replace(control, audio_windows=audio_windows, camera_cache={}, geometry_cache={}, prope_cache={})
    region = plan.position_ids.index_select(0, plan.clean_audio_indices)
    if control.position_mode == "absolute":
        absolute = rope(layout.position_ids)
        audio = {None: _index_rotary(absolute, layout.clean_audio_indices)}
        return replace(
            control,
            prefix_rotary=tuple(value[:condition_rows] for value in absolute),
            absolute_rotary=absolute,
            audio_rotaries=audio,
        )
    video = prepare_sgf_rotaries(
        replace(control, layout=replace(layout, audio_indices=layout.audio_indices[:0])), rope
    )
    audio = {}
    for first in sorted(_window_firsts(control)):
        positions = region.clone()
        positions[:, 0] -= audio_time_shift(first)
        audio[first] = rope(positions)
    return replace(
        control,
        prefix_rotary=video.prefix_rotary,
        window_rotaries=video.window_rotaries,
        audio_rotaries=audio,
    )


def window_audio_rows(layout: Any, first: int, chunk: int, *, trim: bool, device) -> torch.Tensor:

    bounds = layout.audio_chunk_bounds
    if trim and first >= 1 and chunk > first:
        trim_bounds = layout.audio_trim_chunk_bounds
        return torch.cat((
            layout.audio_trim_indices[trim_bounds[first] : trim_bounds[first + 1]],
            layout.audio_region_indices[bounds[first + 1] : bounds[chunk]],
        )).to(device)
    return layout.audio_region_indices[bounds[first] : bounds[chunk]].to(device)


def sgf_attention_av(
    q,
    k,
    v,
    *,
    control: SparkARSGFAttentionAV,
    layer: int,
    apply_rotary,
    attend,
    rola=None,
    rola_head_offset=0,
    rola_context=None,
):

    if not control.use_rola:
        rola = rola_context = None
    _validate_av(control)
    layout = control.layout
    plan = _plan(control)
    device = q.device
    condition_rows = len(layout.condition_indices)
    region = plan.num_audio_region_rows
    clean_audio0 = condition_rows
    noisy_audio0 = condition_rows + region
    video0 = condition_rows + 2 * region
    rows = int(layout.rows_per_video_frame)
    chunk_rows = 5 * rows
    num_chunks = control.num_chunks
    target_rows = num_chunks * chunk_rows
    bounds = plan.audio_chunk_bounds
    copy = int(control.condition_copy)
    copy_start = video0 + 2 * target_rows
    if copy and (control.mode != "replay" or copy != condition_rows):
        raise ValueError("H3 AV condition copy must be a replay copy of the condition rows")
    if control.mode == "replay" and q.shape[1] != copy_start + copy:
        raise ValueError("H3 AV packed query shape differs from its replay layout")
    if control.mode == "rollout" and q.shape[1] != (
        condition_rows + bounds[control.chunk_index + 1] - bounds[control.chunk_index] + chunk_rows
    ):
        raise ValueError("H3 AV rollout query shape differs from its chunk document")
    if control.audio_rotaries is None:
        raise ValueError("H3 AV rotaries must be prepared before attention")
    batch = q.shape[0]
    absolute = control.position_mode == "absolute"

    constant_geometry = not (control.viewmats.requires_grad or control.intrinsics.requires_grad)
    cameras = control.camera_cache if constant_geometry else {}
    geometries = control.geometry_cache if constant_geometry else {}
    condition_key = ("condition", batch, device)
    if condition_key not in cameras:
        condition_view = torch.eye(4, device=device, dtype=torch.float32).repeat(batch, condition_rows, 1, 1)
        condition_K = torch.eye(3, device=device, dtype=torch.float32).repeat(batch, condition_rows, 1, 1)
        condition_view[:, layout.condition_video_indices] = control.viewmats[:, :1]
        condition_K[:, layout.condition_video_indices] = control.intrinsics[:, :1]
        cameras[condition_key] = condition_view, condition_K
    condition_camera = cameras[condition_key]

    def identity_camera(count):
        cache_key = ("identity", batch, device, count)
        if constant_geometry and cache_key in cameras:
            return cameras[cache_key]
        result = (
            torch.eye(4, device=device, dtype=torch.float32).repeat(batch, count, 1, 1),
            torch.eye(3, device=device, dtype=torch.float32).repeat(batch, count, 1, 1),
        )
        if constant_geometry:
            cameras[cache_key] = result
        return result

    def camera_for_frames(start, stop):
        cache_key = ("frames", batch, device, start, stop)
        if constant_geometry and cache_key in cameras:
            return cameras[cache_key]
        result = (
            control.viewmats[:, 1 + start : 1 + stop].repeat_interleave(rows, dim=1),
            control.intrinsics[:, 1 + start : 1 + stop].repeat_interleave(rows, dim=1),
        )
        if constant_geometry:
            cameras[cache_key] = result
        return result

    def cat_camera(*parts):
        cache_key = ("cat", *(id(value) for camera in parts for value in camera))
        if constant_geometry and cache_key in cameras:
            return cameras[cache_key]
        result = tuple(torch.cat(values, dim=1) for values in zip(*parts, strict=True))
        if constant_geometry:
            cameras[cache_key] = result
        return result

    def calculate(query, key, value, qr, kr, qcam, kcam):
        query = apply_rotary(query, *qr)
        key = apply_rotary(key, *kr)
        prepared = None
        if constant_geometry:
            cache_key = (*(id(value) for value in (*qcam, *kcam)), query.dtype, key.dtype)
            if cache_key not in control.prope_cache:
                control.prope_cache[cache_key] = prepare_prope_qkv_separate(
                    query_viewmats=qcam[0], query_K=qcam[1],
                    key_viewmats=kcam[0], key_K=kcam[1],
                    query_dtype=query.dtype, key_dtype=key.dtype,
                )
            prepared = control.prope_cache[cache_key]
        query, key, value, output_basis = prope_qkv_separate(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            query_viewmats=qcam[0],
            query_K=qcam[1],
            key_viewmats=kcam[0],
            key_K=kcam[1],
            prepared_transforms=prepared,
        )
        output = attend(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2))
        return output_basis(output.transpose(1, 2)).transpose(1, 2)

    condition_rotary = control.prefix_rotary
    condition_output = calculate(
        q[:, :condition_rows],
        k[:, :condition_rows],
        v[:, :condition_rows],
        condition_rotary,
        condition_rotary,
        condition_camera,
        condition_camera,
    )

    if control.mode == "rollout":
        index = control.chunk_index
        first = max(0, index - 5)
        local_frames = (index - first + 1) * 5
        own, history_audio, window_audio = control.audio_windows[first, index]
        audio_start, video_start = condition_rows, condition_rows + int(own.numel())
        entries = control.cache.history(layer, index)
        if entries:
            stored = [torch.cat([entry[i] for entry in entries], dim=1) for i in range(1, 5)]
            select = history_audio - bounds[first]
            audio_k, audio_v = (x.index_select(1, select) for x in stored[:2])
            video_k, video_v = stored[2], stored[3]
        else:
            audio_k = audio_v = video_k = video_v = k[:, :0]
        key = torch.cat(
            (k[:, :condition_rows], audio_k, k[:, audio_start:video_start], video_k, k[:, video_start:]), dim=1
        )
        value = torch.cat(
            (v[:, :condition_rows], audio_v, v[:, audio_start:video_start], video_v, v[:, video_start:]), dim=1
        )
        audio_rotary = control.audio_rotaries[first]
        window = control.window_rotaries[local_frames]
        q_audio_rotary = _index_rotary(audio_rotary, own)
        q_video_rotary = tuple(value_[(local_frames - 5) * rows : local_frames * rows] for value_ in window)
        key_rotary = _cat_rotary(
            condition_rotary, _index_rotary(audio_rotary, window_audio), window
        )
        audio_key_count = int(history_audio.numel() + own.numel())
        key_camera = cat_camera(
            condition_camera, identity_camera(audio_key_count), camera_for_frames(first * 5, (index + 1) * 5)
        )
        q_video_camera = camera_for_frames(index * 5, (index + 1) * 5)
        q_audio_camera = identity_camera(int(own.numel()))
        chunk_rola = rola_context if rola_context is not None and writer_chunk(control, True) else rola
        if chunk_rola is None or index < chunk_rola.config.dense_chunks:
            output = calculate(
                torch.cat((q[:, audio_start:video_start], q[:, video_start:]), dim=1),
                key,
                value,
                _cat_rotary(q_audio_rotary, q_video_rotary),
                key_rotary,
                cat_camera(q_audio_camera, q_video_camera),
                key_camera,
            )
            audio_output, video_output = output[:, : int(own.numel())], output[:, int(own.numel()) :]
        else:
            prefix_rows = condition_rows + audio_key_count
            video_output = chunk_rola(
                q[:, video_start:].transpose(1, 2),
                key.transpose(1, 2),
                value.transpose(1, 2),
                prefix_rows=prefix_rows,
                current_key_start=prefix_rows + video_k.shape[1],
                head_offset=rola_head_offset,
                query_rotary=q_video_rotary,
                key_rotary=key_rotary,
                query_viewmats=q_video_camera[0],
                query_K=q_video_camera[1],
                key_viewmats=key_camera[0],
                key_K=key_camera[1],
            ).transpose(1, 2)
            audio_output = calculate(
                q[:, audio_start:video_start], key, value, q_audio_rotary, key_rotary, q_audio_camera, key_camera
            )
        if control.commit_cache:
            control.cache.commit(
                layer,
                index,
                k[:, audio_start:video_start],
                v[:, audio_start:video_start],
                k[:, video_start:],
                v[:, video_start:],
            )
        return torch.cat((condition_output, audio_output, video_output), dim=1)

    audio_outputs = {False: [], True: []}
    video_outputs = {False: [], True: []}
    for noisy in (False, True):
        for index in range(num_chunks):
            unbounded = control.clean_history == "unbounded" and not noisy
            first = 0 if unbounded else max(0, index - 5)
            local_frames = (index - first + 1) * 5
            own_audio, history_audio, window_audio = control.audio_windows[first, index]
            audio_base = noisy_audio0 if noisy else clean_audio0
            audio_keys = torch.cat((clean_audio0 + history_audio, audio_base + own_audio))
            own_audio_rows = audio_base + own_audio
            vstart = video0 + (target_rows if noisy else 0) + index * chunk_rows
            vstop = vstart + chunk_rows
            hstart, hstop = video0 + first * chunk_rows, video0 + index * chunk_rows
            audio_key_count = int(audio_keys.numel())
            audio_count = int(own_audio.numel())
            history_rows = hstop - hstart

            def geometry(
                index=index,
                first=first,
                local_frames=local_frames,
                own_audio=own_audio,
                history_audio=history_audio,
                window_audio=window_audio,
                vspan=(vstart, vstop),
                hspan=(hstart, hstop),
                audio_key_count=audio_key_count,
                cache_key=("replay", batch, device, noisy, first, index),
            ):
                if constant_geometry and cache_key in geometries:
                    return geometries[cache_key]
                if absolute:
                    audio_rotary = control.audio_rotaries[None]
                    q_video_rotary = tuple(value[vspan[0] : vspan[1]] for value in control.absolute_rotary)
                    video_key_rotary = _cat_rotary(
                        tuple(value[hspan[0] : hspan[1]] for value in control.absolute_rotary), q_video_rotary
                    )
                else:
                    audio_rotary = control.audio_rotaries[first]
                    window = control.window_rotaries[local_frames]
                    q_video_rotary = tuple(
                        value[(local_frames - 5) * rows : local_frames * rows] for value in window
                    )
                    video_key_rotary = window
                q_audio_rotary = _index_rotary(audio_rotary, own_audio)
                key_rotary = _cat_rotary(
                    condition_rotary,
                    _index_rotary(audio_rotary, window_audio),
                    video_key_rotary,
                )
                key_camera = cat_camera(
                    condition_camera,
                    identity_camera(audio_key_count),
                    camera_for_frames(first * 5, (index + 1) * 5),
                )
                q_video_camera = camera_for_frames(index * 5, (index + 1) * 5)
                q_audio_camera = identity_camera(int(own_audio.numel()))
                result = q_audio_rotary, q_video_rotary, key_rotary, q_audio_camera, q_video_camera, key_camera
                if constant_geometry:
                    geometries[cache_key] = result
                return result

            cstart = copy_start if copy and noisy else 0

            def window_kv(
                x, audio_keys=audio_keys, hstart=hstart, hstop=hstop, vstart=vstart, vstop=vstop, cstart=cstart
            ):
                return torch.cat(
                    (
                        x[:, cstart : cstart + condition_rows],
                        x.index_select(1, audio_keys),
                        x[:, hstart:hstop],
                        x[:, vstart:vstop],
                    ),
                    dim=1,
                )

            chunk_rola = rola_context if rola_context is not None and writer_chunk(control, noisy) else rola
            if chunk_rola is None or index < chunk_rola.config.dense_chunks:
                query = torch.cat((q.index_select(1, own_audio_rows), q[:, vstart:vstop]), dim=1)
                q_audio_rotary, q_video_rotary, key_rotary, q_audio_camera, q_video_camera, key_camera = geometry()
                output = calculate(
                    query,
                    window_kv(k),
                    window_kv(v),
                    _cat_rotary(q_audio_rotary, q_video_rotary),
                    key_rotary,
                    cat_camera(q_audio_camera, q_video_camera),
                    key_camera,
                )
                audio_outputs[noisy].append(output[:, :audio_count])
                video_outputs[noisy].append(output[:, audio_count:])
                continue

            def segment(
                q_all,
                k_all,
                v_all,
                *,
                window_kv=window_kv,
                own_audio_rows=own_audio_rows,
                vstart=vstart,
                vstop=vstop,
                prefix_rows=condition_rows + audio_key_count,
                history_rows=history_rows,
                segment_geometry=geometry,
                module=chunk_rola,
            ):
                key, value = window_kv(k_all), window_kv(v_all)
                q_audio_rotary, q_video_rotary, key_rotary, q_audio_camera, q_video_camera, key_camera = (
                    segment_geometry()
                )
                video = module(
                    q_all[:, vstart:vstop].transpose(1, 2),
                    key.transpose(1, 2),
                    value.transpose(1, 2),
                    prefix_rows=prefix_rows,
                    current_key_start=prefix_rows + history_rows,
                    head_offset=rola_head_offset,
                    query_rotary=q_video_rotary,
                    key_rotary=key_rotary,
                    query_viewmats=q_video_camera[0],
                    query_K=q_video_camera[1],
                    key_viewmats=key_camera[0],
                    key_K=key_camera[1],
                ).transpose(1, 2)
                audio = calculate(
                    q_all.index_select(1, own_audio_rows),
                    key,
                    value,
                    q_audio_rotary,
                    key_rotary,
                    q_audio_camera,
                    key_camera,
                )
                return audio, video

            if control.rola_checkpoint and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint

                audio, video = checkpoint(segment, q, k, v, use_reentrant=False)
            else:
                audio, video = segment(q, k, v)
            audio_outputs[noisy].append(audio)
            video_outputs[noisy].append(video)
    copy_output = ()
    if copy:
        copy_output = (
            calculate(
                q[:, copy_start : copy_start + condition_rows],
                k[:, copy_start : copy_start + condition_rows],
                v[:, copy_start : copy_start + condition_rows],
                condition_rotary,
                condition_rotary,
                condition_camera,
                condition_camera,
            ),
        )
    return torch.cat(
        (
            condition_output,
            *audio_outputs[False],
            *audio_outputs[True],
            *video_outputs[False],
            *video_outputs[True],
            *copy_output,
        ),
        dim=1,
    )


__all__ = [
    "SparkARRawAVKVCache",
    "SparkARSGFAttentionAV",
    "prepare_sgf_rotaries_av",
    "sgf_attention_av",
    "window_audio_rows",
]
