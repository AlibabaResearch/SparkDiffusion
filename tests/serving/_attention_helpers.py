# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import torch
import torch.nn.functional as F
from torch import nn

_SERVING_SRC = Path(__file__).resolve().parents[2] / "sparkstreamer/serving"


def _rope(positions):
    inv_freq = 10000 ** -(torch.arange(16, dtype=torch.float32) / 16)
    half = (positions[0].float().unsqueeze(-1) * inv_freq).flatten(1)
    return torch.cat((half, half), dim=-1)


def _control(solar, cache, *, index=0, audio_latents=1, commit=False):
    layout = solar.layout.build_layout(torch.tensor([1, 0]), 5, 2, 4, audio_latents)
    views = torch.eye(4).repeat(1, 51, 1, 1)
    views[0, :, 0, 3] = torch.arange(51) * 0.13
    angle = torch.arange(51) * 0.025
    views[0, :, 0, 0] = angle.cos()
    views[0, :, 0, 1] = -angle.sin()
    views[0, :, 1, 0] = angle.sin()
    views[0, :, 1, 1] = angle.cos()
    K = torch.eye(3).repeat(1, 51, 1, 1)
    context = solar.attention.SparkARAttentionContext(layout, views, K, index, cache, commit_cache=commit)
    return solar.attention.prepare_sparkar_rotaries(context, _rope)


def _dense_reference(solar, q, k, v, control, entries):
    layout = control.layout
    conditions = layout.condition_indices.numel()
    prefix = conditions + layout.audio_indices.numel()
    rows = layout.rows_per_video_frame
    start = max(0, control.chunk_index - 5)
    local_frames = 5 * (control.chunk_index - start + 1)
    history_k = torch.cat([entry[1] for entry in entries], 1) if entries else k[:, :0]
    history_v = torch.cat([entry[2] for entry in entries], 1) if entries else v[:, :0]
    full_k = torch.cat((k[:, :prefix], history_k, k[:, prefix:]), 1)
    full_v = torch.cat((v[:, :prefix], history_v, v[:, prefix:]), 1)
    views = torch.eye(4).repeat(1, full_k.shape[1], 1, 1)
    intrinsics = torch.eye(3).repeat(1, full_k.shape[1], 1, 1)
    views[:, layout.condition_video_indices] = control.viewmats[:, :1]
    intrinsics[:, layout.condition_video_indices] = control.intrinsics[:, :1]
    views[:, prefix:] = control.viewmats[:, 1 + 5 * start : 1 + 5 * (control.chunk_index + 1)].repeat_interleave(
        rows, 1
    )
    intrinsics[:, prefix:] = control.intrinsics[:, 1 + 5 * start : 1 + 5 * (control.chunk_index + 1)].repeat_interleave(
        rows, 1
    )
    key_positions = torch.cat(
        (
            layout.position_ids[:prefix],
            solar.layout.native_video_position_grid(
                local_frames, layout.latent_height, layout.latent_width, origin=float(layout.text_indices.numel())
            ),
        )
    )
    key_freq = _rope(key_positions.unsqueeze(0))
    key_rotary = (key_freq.cos(), key_freq.sin())
    current_start = prefix + history_k.shape[1]
    query_positions = torch.cat((key_positions[:prefix], key_positions[current_start:]))
    query_freq = _rope(query_positions.unsqueeze(0))
    query_rotary = query_freq.cos(), query_freq.sin()

    def rotate(values, rotary):
        pair = values[..., :96].reshape(*values.shape[:-1], 2, 48)
        cos, sin = (part[:, :48].to(values)[None, :, None] for part in rotary)
        first = pair[..., 0, :] * cos - pair[..., 1, :] * sin
        second = pair[..., 1, :] * cos + pair[..., 0, :] * sin
        return torch.cat((first, second, values[..., 96:]), -1)

    q = rotate(q, query_rotary)
    full_k = rotate(full_k, key_rotary)
    query_views = torch.cat((views[:, :prefix], views[:, current_start:]), 1)
    query_K = torch.cat((intrinsics[:, :prefix], intrinsics[:, current_start:]), 1)
    q, full_k, full_v, inverse = solar.camera.prope_qkv_separate(
        q.transpose(1, 2),
        full_k.transpose(1, 2),
        full_v.transpose(1, 2),
        query_viewmats=query_views,
        query_K=query_K,
        key_viewmats=views,
        key_K=intrinsics,
    )
    mask = torch.zeros(q.shape[2], full_k.shape[2], dtype=torch.bool)
    mask[:conditions, :conditions] = True
    mask[conditions:prefix, :prefix] = True
    mask[prefix:] = True
    return inverse(F.scaled_dot_product_attention(q, full_k, full_v, attn_mask=mask)).transpose(1, 2)


def _transformer_module(monkeypatch):
    import sparkstreamer.serving.attention as real_attention
    import sparkstreamer.serving.rola as real_rola

    native = ModuleType("_sparkstreamer_h3_native_stub")

    class NativeAttention(nn.Module):
        pass

    class NativeModel(nn.Module):
        def forward(self, **kwargs):
            self.observed = kwargs
            if getattr(self, "fail", False):
                raise RuntimeError("forward failed")
            selected = kwargs["img_pos_for_infer_output_info"]["position_ids"]
            return kwargs["x"][0, selected], kwargs["audio_x"][0, :0]

    native.__dict__.update(MiniMaxH3Attention=NativeAttention, MiniMaxH3DiTModel=NativeModel)
    monkeypatch.setitem(sys.modules, "vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer", native)
    name = "_sparkstreamer_h3_attention_transformer_tests"
    package = ModuleType(name)
    package.__path__ = [str(_SERVING_SRC)]
    monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.setitem(sys.modules, f"{name}.attention", real_attention)
    monkeypatch.setitem(sys.modules, f"{name}.rola", real_rola)
    spec = importlib.util.spec_from_file_location(f"{name}.transformer", _SERVING_SRC / "transformer.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module