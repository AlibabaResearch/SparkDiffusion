# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import pytest
import torch

from sparkstreamer.serving.attention import fused_gate


def _reference(sparse, lowrank, logits, bias, head_offset):
    heads = sparse.shape[1]
    gate = torch.sigmoid(logits.float() + bias[head_offset : head_offset + heads].float().view(1, heads, 1))
    scale = torch.sqrt(sparse.float().pow(2).mean(-1, keepdim=True) + 1e-5)
    return ((sparse.float() / scale) + gate.unsqueeze(-1) * lowrank.float()) * scale


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA Triton")
@pytest.mark.parametrize("layout", ["contiguous", "transposed_sparse", "transposed_all"])
def test_fused_gate_layouts(layout):
    torch.manual_seed(0)
    b, h, n, d = 1, 4, 8, 128
    kwargs = dict(device="cuda", dtype=torch.bfloat16)
    if layout == "contiguous":
        sparse = torch.randn(b, h, n, d, **kwargs)
    else:  # [B, N, H, D].transpose(1, 2): the layout PyTorch SDPA returns on CUDA
        sparse = torch.randn(b, n, h, d, **kwargs).transpose(1, 2)
    if layout == "transposed_all":
        lowrank = torch.randn(b, n, h, d, **kwargs).transpose(1, 2)
        logits = torch.randn(b, n, h, **kwargs).transpose(1, 2)
    else:
        lowrank = torch.randn(b, h, n, d, **kwargs)
        logits = torch.randn(b, h, n, **kwargs)
    bias = torch.randn(2 * h, **kwargs)

    out = fused_gate(sparse, lowrank, logits, bias, head_offset=h)
    contiguous = fused_gate(sparse.contiguous(), lowrank.contiguous(), logits.contiguous(), bias, head_offset=h)

    assert out.is_contiguous()
    torch.testing.assert_close(out, contiguous, rtol=0, atol=0)
    torch.testing.assert_close(out.float(), _reference(sparse, lowrank, logits, bias, h), rtol=2e-2, atol=5e-2)


def test_fused_gate_rejects_other_head_dims():
    sparse = torch.zeros(1, 2, 3, 64)
    with pytest.raises(ValueError, match="head_dim 128"):
        fused_gate(sparse, sparse, torch.zeros(1, 2, 3), torch.zeros(2), 0)
