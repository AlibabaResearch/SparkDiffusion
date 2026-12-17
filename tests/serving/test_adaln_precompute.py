# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


import pytest
import torch

import sparkstreamer.serving.transformer as transformer

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _Proj(torch.nn.Module):
    def __init__(self, in_features=4, out_features=8):
        super().__init__()
        self.linear = torch.nn.Linear(in_features, out_features)
        self.calls = 0

    def forward(self, t_emb):
        self.calls += 1
        return (self.linear(t_emb),)


class _Transformer(torch.nn.Module):
    def __init__(self, blocks=2):
        super().__init__()
        self.blocks = torch.nn.ModuleList([torch.nn.Module() for _ in range(blocks)])
        for block in self.blocks:
            block.adaln_proj = _Proj()
        self.final_layer = torch.nn.Module()
        self.final_layer.adaln_proj = _Proj()

    def projections(self):
        return [block.adaln_proj for block in self.blocks] + [self.final_layer.adaln_proj]


CPU = torch.device("cpu")


def test_resident_detection_follows_the_weight_device():
    assert transformer._is_resident(torch.empty(1)) is False
    assert transformer._is_resident(torch.empty(1, device="meta")) is True


def test_resident_cache_reuses_outputs_without_moving_weights():
    proj = _Proj()
    cache = transformer._AdalnProjectionCache(proj, torch.device("cpu"), resident=True)
    with torch.inference_mode():
        t_emb = torch.ones(2, 4)
        first = cache.forward(t_emb)
        second = cache.forward(t_emb)
        assert proj.calls == 1
        assert torch.equal(first[0], second[0])
        other = t_emb.clone()
        other[0, 0] = 2.0
        cache.forward(other)
        assert proj.calls == 2
        assert cache.hits == 1 and cache.misses == 2
        assert cache.entries


def test_install_patches_and_caches_repeated_inputs(monkeypatch):
    monkeypatch.setattr(transformer, "_is_resident", lambda weight: True)
    model = _Transformer()
    with torch.inference_mode():
        info = transformer.install_adaln_precompute(model, device=CPU)
        assert info == {"patched": 3, "skipped": 0}
        assert all(cache.resident for cache in model._adaln_precompute_caches)
        t_emb = torch.ones(2, 4)
        for projection in model.projections():
            projection(t_emb)
            projection(t_emb)
            assert projection.calls == 1
    report = transformer.report_adaln_precompute(model)
    assert "projections=3" in report and "hits=3" in report


def test_prime_fills_every_projection_once(monkeypatch):
    monkeypatch.setattr(transformer, "_is_resident", lambda weight: True)
    model = _Transformer(blocks=2)
    with torch.inference_mode():
        transformer.install_adaln_precompute(model, device=CPU)
        plans = [torch.full((1, 4), float(v)) for v in (0.25, 0.5, 0.75)]
        info = transformer.prime(model, plans)
        assert info == {"primed": 3, "plans": 3}
        assert all(projection.calls == 3 for projection in model.projections())
        transformer.prime(model, plans)
        assert all(projection.calls == 3 for projection in model.projections())


def test_install_skips_projections_with_forward_hooks(monkeypatch):
    monkeypatch.setattr(transformer, "_is_resident", lambda weight: True)
    model = _Transformer(blocks=1)
    handle = model.blocks[0].adaln_proj.linear.register_forward_hook(lambda module, args, out: out)
    try:
        with torch.inference_mode():
            info = transformer.install_adaln_precompute(model, device=CPU)
        assert info == {"patched": 1, "skipped": 1}
        assert model.blocks[0].adaln_proj.calls == 0
    finally:
        handle.remove()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="host staging pins memory and needs CUDA")
def test_host_staged_install_caches_repeated_inputs():
    model = _Transformer(blocks=1)
    with torch.inference_mode():
        info = transformer.install_adaln_precompute(model, device=torch.device("cuda", 0))
        assert info == {"patched": 2, "skipped": 0}
        assert not any(cache.resident for cache in model._adaln_precompute_caches)
        t_emb = torch.ones(2, 4, device="cuda")
        projection = model.blocks[0].adaln_proj
        projection(t_emb)
        projection(t_emb)
        assert projection.calls == 1
