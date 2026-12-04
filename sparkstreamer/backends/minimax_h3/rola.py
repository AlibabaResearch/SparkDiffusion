# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

from math import ceil
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .rola_config import H3_ROLA_VERSION, SPARSE_KERNELS, SparkARRoLaConfig
from .torch_prope import _prepare_suffix_transforms, logd4_relative_viewmats, prope_qkv_separate


def _pad_rows(value: torch.Tensor, rows: int) -> torch.Tensor:
    if value.shape[2] == rows:
        return value.contiguous()
    return F.pad(value, (0, 0, 0, rows - value.shape[2])).contiguous()


def _tile_sizes(length: int, block_size: int, *, device: torch.device) -> torch.Tensor:
    blocks = ceil(length / block_size)
    sizes = torch.full((blocks,), block_size, dtype=torch.int32, device=device)
    sizes[-1] = length - (blocks - 1) * block_size
    return sizes


def _rotate_half_bhsd(hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rotary_dim: int) -> torch.Tensor:
    selected, passthrough = hidden[..., :rotary_dim], hidden[..., rotary_dim:]
    first, second = selected.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    cos = cos[..., :rotary_dim].to(device=hidden.device, dtype=hidden.dtype)[None, None]
    sin = sin[..., :rotary_dim].to(device=hidden.device, dtype=hidden.dtype)[None, None]
    return torch.cat((selected * cos + rotated * sin, passthrough), dim=-1).contiguous()


def apply_mm_rope_bhsd(hidden: torch.Tensor, rotary: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    cos, sin = rotary
    if cos.shape != sin.shape or cos.shape[0] != hidden.shape[2] or cos.shape[-1] > hidden.shape[-1]:
        raise ValueError("RoLA MM-RoPE shape does not match its BHSD tensor")
    return _rotate_half_bhsd(hidden, cos, sin, cos.shape[-1])


def apply_rank_mm_rope(hidden: torch.Tensor, rotary: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    cos, sin = rotary
    rotary_dim = cos.shape[-1]
    if rotary_dim % 2 or rotary_dim > hidden.shape[-1] or cos.shape[0] != hidden.shape[2]:
        raise ValueError("RoLA rank tensor is too narrow for the complete H3 MM-RoPE")
    return _rotate_half_bhsd(hidden, cos, sin, rotary_dim)


def prope_rank_qk(q, k, *, query_viewmats, query_K, key_viewmats, key_K):
    if q.ndim != 4 or k.ndim != 4 or q.shape[-1] != k.shape[-1] or q.shape[-1] < 128:
        raise ValueError("rank PRoPE requires BHSD Q/K with matching rank >= 128")
    apply_q, _, _ = _prepare_suffix_transforms(
        viewmats=logd4_relative_viewmats(query_viewmats.to(q.dtype)), Ks=query_K.to(q.dtype)
    )
    _, apply_k, _ = _prepare_suffix_transforms(
        viewmats=logd4_relative_viewmats(key_viewmats.to(k.dtype)), Ks=key_K.to(k.dtype)
    )
    return (
        torch.cat((q[..., :-32], apply_q(q[..., -32:])), dim=-1),
        torch.cat((k[..., :-32], apply_k(k[..., -32:])), dim=-1),
    )


def build_rola_block_map(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    prefix_rows: int,
    current_key_start: int,
    config: SparkARRoLaConfig,
) -> torch.Tensor:
    if query.ndim != 4 or key.ndim != 4 or query.shape[:2] != key.shape[:2]:
        raise ValueError("RoLA routing requires matching [B,H,*,D] batch/head dimensions")
    if min(query.shape) <= 0 or min(key.shape) <= 0:
        raise ValueError("RoLA routing requires nonempty queries and keys")
    if not 0 <= prefix_rows <= key.shape[2] or not prefix_rows <= current_key_start <= key.shape[2]:
        raise ValueError("RoLA prefix/current key boundaries are invalid")
    block = config.block_size
    with torch.no_grad():
        q_blocks, k_blocks = ceil(query.shape[2] / block), ceil(key.shape[2] / block)
        q_pad, k_pad = _pad_rows(query, q_blocks * block), _pad_rows(key, k_blocks * block)
        q_sizes = _tile_sizes(query.shape[2], block, device=query.device)
        k_sizes = _tile_sizes(key.shape[2], block, device=key.device)
        batch, heads, dim = query.shape[0], query.shape[1], query.shape[-1]
        q_pool = q_pad.view(batch, heads, q_blocks, block, dim).sum(3, dtype=torch.float32)
        q_pool = q_pool / q_sizes.view(1, 1, q_blocks, 1).clamp_min(1)
        k_pool = k_pad.view(batch, heads, k_blocks, block, dim).sum(3, dtype=torch.float32)
        k_pool = k_pool / k_sizes.view(1, 1, k_blocks, 1).clamp_min(1)
        scores = torch.einsum("bhqd,bhkd->bhqk", q_pool, k_pool)

        prefix_blocks = ceil(prefix_rows / block)
        video_blocks = max(0, k_blocks - prefix_blocks)
        keep = min(video_blocks, max(1, int(config.topk_ratio * video_blocks))) if video_blocks else 0
        block_map = torch.zeros((batch, heads, q_blocks, k_blocks), dtype=torch.bool, device=query.device)
        if prefix_blocks:
            block_map[..., :prefix_blocks] = True
        if keep:
            selected = scores[..., prefix_blocks:].topk(keep, dim=-1, sorted=False).indices + prefix_blocks
            block_map.scatter_(-1, selected, True)
        if config.force_current_block and current_key_start < key.shape[2]:
            tiles = torch.arange(q_blocks, device=query.device)
            starts = current_key_start + tiles * block
            ends = (current_key_start + (tiles + 1) * block).clamp_max(current_key_start + query.shape[2]) - 1
            offsets = torch.stack((starts // block, ends // block), dim=-1).clamp_max(k_blocks - 1)
            block_map.scatter_(-1, offsets.view(1, 1, q_blocks, 2).expand(batch, heads, q_blocks, 2), True)
    return block_map.contiguous()


def _reference_block_sparse(query, key, value, block_map, *, block_size):
    outputs = []
    for query_block in range(block_map.shape[2]):
        q_start, q_stop = query_block * block_size, min(query.shape[2], (query_block + 1) * block_size)
        per_batch = []
        for batch in range(query.shape[0]):
            per_head = []
            for head in range(query.shape[1]):
                blocks = block_map[batch, head, query_block].nonzero(as_tuple=False).flatten().tolist()
                q_head = query[batch : batch + 1, head : head + 1, q_start:q_stop]
                if not blocks:
                    per_head.append(torch.zeros_like(q_head))
                    continue
                rows = [
                    torch.arange(b * block_size, min(key.shape[2], (b + 1) * block_size), device=key.device)
                    for b in blocks
                ]
                index = torch.cat(rows)
                per_head.append(
                    F.scaled_dot_product_attention(
                        q_head,
                        key[batch : batch + 1, head : head + 1].index_select(2, index),
                        value[batch : batch + 1, head : head + 1].index_select(2, index),
                    )
                )
            per_batch.append(torch.cat(per_head, 1))
        outputs.append(torch.cat(per_batch, 0))
    return torch.cat(outputs, 2)


def _dense_mask(block_map: torch.Tensor, block_size: int, rows: int, cols: int) -> torch.Tensor:
    return (
        block_map.repeat_interleave(block_size, dim=2)[:, :, :rows]
        .repeat_interleave(block_size, dim=3)[..., :cols]
    )


def _dense_masked_block_sparse(query, key, value, block_map, *, block_size):
    mask = _dense_mask(block_map, block_size, query.shape[2], key.shape[2])
    scores = torch.einsum("bhqd,bhkd->bhqk", query, key) * query.shape[-1] ** -0.5
    scores = scores.masked_fill(~mask, float("-inf"))
    return torch.einsum("bhqk,bhkd->bhqd", scores.softmax(dim=-1), value)


_COMPILED_FLEX: Any = None
FLEX_KEY_BUCKET = 8192


def _inductor_flex_entry(query, key, value, block_mask):
    if not torch.compiler.is_dynamo_compiling():
        raise RuntimeError("RoLA FlexAttention escaped its Inductor graph; refusing the dense eager fallback")
    from torch.nn.attention.flex_attention import flex_attention

    return flex_attention(query, key, value, block_mask=block_mask)


def _flex_block_sparse(query, key, value, block_map, *, block_size):
    global _COMPILED_FLEX
    from torch.nn.attention.flex_attention import BlockMask

    if _COMPILED_FLEX is None:
        import torch._dynamo as dynamo

        dynamo.config.cache_size_limit = max(dynamo.config.cache_size_limit, 32)
        _COMPILED_FLEX = torch.compile(
            _inductor_flex_entry,
            backend="inductor",
            fullgraph=True,
            dynamic=False,
            mode="max-autotune-no-cudagraphs",
        )
    batch, heads, q_blocks, k_blocks = block_map.shape
    rows, cols = query.shape[2], key.shape[2]
    bucket = FLEX_KEY_BUCKET - FLEX_KEY_BUCKET % block_size
    k_blocks = max(k_blocks, ceil(cols / bucket) * bucket // block_size)
    block_map = F.pad(block_map, (0, k_blocks - block_map.shape[-1]), value=False)
    kv_num_blocks = block_map.sum(-1, dtype=torch.int32)
    kv_indices = torch.argsort(block_map.to(torch.int8), dim=-1, descending=True, stable=True).to(torch.int32)

    key_rows = torch.full((), cols, dtype=torch.int32, device=query.device)

    def inside(b, h, q_idx, kv_idx):
        return kv_idx < key_rows

    mask = BlockMask.from_kv_blocks(
        kv_num_blocks,
        kv_indices,
        BLOCK_SIZE=block_size,
        mask_mod=inside,
        seq_lengths=(q_blocks * block_size, k_blocks * block_size),
    )
    attended = _COMPILED_FLEX(
        _pad_rows(query, q_blocks * block_size),
        _pad_rows(key, k_blocks * block_size),
        _pad_rows(value, k_blocks * block_size),
        block_mask=mask,
    )
    return attended[:, :, :rows]


def block_sparse_attention(query, key, value, block_map, *, config: SparkARRoLaConfig):
    if config.sparse_kernel == "flex":
        if query.device.type != "cuda":
            raise RuntimeError("RoLA flex kernel requires CUDA tensors; use reference on CPU")
        return _flex_block_sparse(query, key, value, block_map, block_size=config.block_size)
    if config.sparse_kernel == "dense_masked":
        return _dense_masked_block_sparse(query, key, value, block_map, block_size=config.block_size)
    return _reference_block_sparse(query, key, value, block_map, block_size=config.block_size)


class SparkARRoLa(nn.Module):

    def __init__(self, head_dim: int, num_heads: int, config: SparkARRoLaConfig, *, device=None, dtype=None) -> None:
        super().__init__()
        self.config = config
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.proj_q = nn.Linear(head_dim, config.rank, bias=False, device=device, dtype=dtype)
        self.proj_k = nn.Linear(head_dim, config.rank, bias=False, device=device, dtype=dtype)
        self.gate_proj = nn.Linear(head_dim, 1, bias=False, device=device, dtype=dtype)
        self.gate_bias = nn.Parameter(torch.full((num_heads,), config.gate_bias_init, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.proj_q.weight, a=5**0.5)
        nn.init.kaiming_uniform_(self.proj_k.weight, a=5**0.5)
        nn.init.zeros_(self.gate_proj.weight)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        prefix_rows: int,
        current_key_start: int,
        head_offset: int,
        query_rotary,
        key_rotary,
        query_viewmats: torch.Tensor,
        query_K: torch.Tensor,
        key_viewmats: torch.Tensor,
        key_K: torch.Tensor,
    ) -> torch.Tensor:
        sparse_query = apply_mm_rope_bhsd(query, query_rotary)
        sparse_key = apply_mm_rope_bhsd(key, key_rotary)
        sparse_query, sparse_key, sparse_value, output_basis = prope_qkv_separate(
            sparse_query,
            sparse_key,
            value,
            query_viewmats=query_viewmats,
            query_K=query_K,
            key_viewmats=key_viewmats,
            key_K=key_K,
        )
        block_map = build_rola_block_map(
            sparse_query,
            sparse_key,
            prefix_rows=prefix_rows,
            current_key_start=current_key_start,
            config=self.config,
        )
        sparse = block_sparse_attention(sparse_query, sparse_key, sparse_value, block_map, config=self.config)

        q_lr = apply_rank_mm_rope(F.silu(self.proj_q(query)), query_rotary)
        k_lr = apply_rank_mm_rope(F.silu(self.proj_k(key)), key_rotary)
        q_lr, k_lr = prope_rank_qk(
            q_lr, k_lr, query_viewmats=query_viewmats, query_K=query_K, key_viewmats=key_viewmats, key_K=key_K
        )
        lowrank = F.rms_norm(torch.matmul(q_lr, torch.matmul(k_lr.transpose(-2, -1), sparse_value)), [self.head_dim])
        local_heads = sparse_query.shape[1]
        bias = self.gate_bias[head_offset : head_offset + local_heads].view(1, local_heads, 1, 1)
        gate = torch.sigmoid(self.gate_proj(query) + bias)
        scale = torch.sqrt(sparse.pow(2).mean(-1, keepdim=True) + 1e-5)
        compute = torch.promote_types(sparse.dtype, torch.float32)
        fused = (
            (sparse.to(compute) / scale.to(compute)) + gate.to(compute) * lowrank.to(compute)
        ).mul(scale.to(compute)).to(query.dtype)
        return output_basis(fused)


def attach_h3_rola(transformer: Any, config: SparkARRoLaConfig) -> list[SparkARRoLa]:
    modules = []
    for block in transformer.transformer_blocks:
        attn = block.attn
        if getattr(attn, "rola", None) is not None:
            raise ValueError("H3 RoLA is already attached")
        weight = attn.to_q.weight
        head_dim = weight.shape[0] // attn.heads
        attn.rola = SparkARRoLa(head_dim, attn.heads, config, device=weight.device, dtype=weight.dtype)
        modules.append(attn.rola)
    return modules


__all__ = [
    "H3_ROLA_VERSION",
    "SparkARRoLa",
    "SparkARRoLaConfig",
    "SPARSE_KERNELS",
    "attach_h3_rola",
    "block_sparse_attention",
    "build_rola_block_map",
]
