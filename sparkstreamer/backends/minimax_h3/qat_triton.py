# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _floor_log2(v):
    bits = v.to(tl.int32, bitcast=True)
    return ((bits >> 23) & 0xFF) - 127


@triton.jit
def _pow2(e):
    normal = ((e + 127) << 23).to(tl.float32, bitcast=True)
    return tl.where(e >= -126, normal, tl.full(e.shape, 1 << 22, tl.int32).to(tl.float32, bitcast=True))


@triton.jit
def _round_e4m3(s):
    magnitude = tl.abs(s)
    exponent = tl.maximum(_floor_log2(tl.maximum(magnitude, 2.0**-6)), -6)
    return libdevice.rint(s * _pow2(3 - exponent)) * _pow2(exponent - 3)


@triton.jit
def _mxfp8_kernel(x_ptr, out_ptr, K, BLOCKS: tl.constexpr):
    row = tl.program_id(0)
    first = tl.program_id(1) * BLOCKS
    blocks = first + tl.arange(0, BLOCKS)[:, None]
    lanes = tl.arange(0, 32)[None, :]
    mask = blocks < K // 32
    offsets = row.to(tl.int64) * K + blocks * 32 + lanes
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)[:, None]
    ratio = libdevice.div_rn(tl.where(amax > 0, amax, 1.0), 448.0)
    bits = ratio.to(tl.int32, bitcast=True)
    field = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    exponent = tl.where(field > 0, field - 127 + (mantissa != 0).to(tl.int32), tl.where(mantissa > (1 << 22), -126, -127))
    exponent = tl.minimum(tl.maximum(exponent, -127), 127)
    scale = _pow2(exponent)
    scaled = tl.minimum(tl.maximum(libdevice.div_rn(x, scale), -448.0), 448.0)
    quantized = _round_e4m3(scaled) * scale
    out = tl.where(amax > 0, quantized, 0.0)
    tl.store(out_ptr + offsets, out.to(tl.bfloat16), mask=mask)


_BLOCKS_PER_PROGRAM = 16


def mxfp8_rows(x):
    import torch

    rows = x.reshape(-1, x.shape[-1])
    out = torch.empty_like(rows)
    k = rows.shape[1]
    grid = (rows.shape[0], triton.cdiv(k // 32, _BLOCKS_PER_PROGRAM))
    _mxfp8_kernel[grid](rows, out, k, BLOCKS=_BLOCKS_PER_PROGRAM)
    return out.reshape(x.shape)

