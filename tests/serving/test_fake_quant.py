# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import pytest
import torch

from sparkstreamer.serving import pipeline as fake_quant
pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_resolve_follows_the_checkpoint():
    trained = {"weight_format": "nvfp4", "activation_format": "nvfp4"}
    assert fake_quant.resolve_quant("auto", None) is None
    assert fake_quant.resolve_quant("auto", trained).weight_format == "nvfp4"
    assert fake_quant.resolve_quant("off", trained) is None
    assert fake_quant.resolve_quant("on", trained).weight_format == "nvfp4"
    with pytest.raises(ValueError, match="needs a QAT-trained checkpoint"):
        fake_quant.resolve_quant("on", None)
    for choice in ("ptq", "mxfp8_attn_nvfp4_ffn", '{"weight_format": "int8"}', trained):
        with pytest.raises(ValueError, match="sparkstreamer_quant must be"):
            fake_quant.resolve_quant(choice, None)
    with pytest.raises(ValueError, match="sparkstreamer_quant must be"):
        fake_quant.resolve_quant("int3", None)


@pytest.mark.parametrize(
    "fmt",
    [
        {"weight_format": "nvfp4", "activation_format": "nvfp4"},
        {"weight_format": "mxfp8", "activation_format": "mxfp8"},
        {"weight_format": "int8", "activation_format": "int8"},
        {"weight_format": "fp8_e4m3", "activation_format": "fp8_e4m3"},
        {"weight_format": "int4", "weight_group_size": 32, "activation_format": "int8"},
    ],
)
def test_tensor_parallel_shards_quantize_like_the_whole(monkeypatch, fmt):
    config = fake_quant.FakeQuantConfig.from_mapping(fmt)
    generator = torch.Generator().manual_seed(5)
    weight = (torch.randn(64, 128, generator=generator) * torch.logspace(-2, 1, 128)).bfloat16()
    activations = (torch.randn(6, 128, generator=generator) * 3).bfloat16()
    whole_w = fake_quant.quantize_weight_shard(weight, config, tp_size=1, row_parallel=False)
    whole_a = fake_quant.quantize_activation_shard(activations, config, tp_size=1, row_parallel=False)

    def unsharded(value, of):
        return fake_quant._amax(of) if value.ndim == 0 else fake_quant._amax(of.reshape(-1, of.shape[-1]), -1)

    monkeypatch.setattr(fake_quant, "_tp_max", lambda value, tp: unsharded(value, weight))
    shards = [fake_quant.quantize_weight_shard(part, config, tp_size=2, row_parallel=True) for part in weight.chunk(2, 1)]
    assert torch.equal(torch.cat(shards, 1), whole_w)
    monkeypatch.setattr(fake_quant, "_tp_max", lambda value, tp: unsharded(value, activations))
    shards = [
        fake_quant.quantize_activation_shard(part, config, tp_size=2, row_parallel=True)
        for part in activations.chunk(2, 1)
    ]
    assert torch.equal(torch.cat(shards, 1), whole_a)
    monkeypatch.setattr(fake_quant, "_tp_max", lambda value, tp: unsharded(value, weight))
    shards = [fake_quant.quantize_weight_shard(part, config, tp_size=2, row_parallel=False) for part in weight.chunk(2, 0)]
    assert torch.equal(torch.cat(shards, 0), whole_w)


def test_packing_refuses_nvfp4_on_a_fused_qkv():
    config = fake_quant.FakeQuantConfig.from_mapping({"weight_format": "nvfp4", "activation_format": "nvfp4"})
    module = torch.nn.Linear(64, 3 * 32, bias=False).to(torch.bfloat16)
    targets = ["attn.to_q", "attn.to_k", "attn.to_v"]
    factors = [(torch.zeros(4, 64), torch.zeros(32, 4)) for _ in targets]
    before = module.weight.detach().clone()
    with pytest.raises(ValueError, match="fused projection"):
        fake_quant.install_merged_fake_quant(module, targets, factors, config, scale=1.0, row_parallel=False, pack=True)
    assert torch.equal(module.weight, before)
    fake_quant.install_merged_fake_quant(module, targets, factors, config, scale=1.0, row_parallel=False)
    assert module.sparkar_fake_quant_packed is False


def test_adaln_stays_bf16_so_packed_weights_can_stage_it_on_the_host():
    from sparkstreamer.serving.quantization import QATMixedConfig

    config = QATMixedConfig()
    assert config.quantizes_prefix("transformer_blocks.0.adaln_proj") is False
    assert config.quantizes_prefix("transformer_blocks.0.attn.to_q") is True
    assert config.quantizes_prefix("transformer_blocks.0.ff.net.2") is True
