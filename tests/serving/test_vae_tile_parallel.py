# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

tile_parallel = pytest.importorskip("sparkstreamer.serving.vae")


class _FakeDist:

    def __init__(self) -> None:
        self.sent = []
        self.received = []

    def isend(self, tensor, dst=None, group=None):
        self.sent.append((dst, tensor.clone()))
        return SimpleNamespace(wait=lambda: None)

    def irecv(self, tensor, src=None, group=None):
        self.received.append((src, tensor))
        return SimpleNamespace(wait=lambda: None)


class _Model:

    spatial_compression_ratio = 2
    tile_sample_min_height = 4
    tile_sample_min_overlap_height = 2
    tile_sample_min_width = 4
    tile_sample_min_overlap_width = 2
    use_tiling = True

    def __init__(self) -> None:
        self.decoder_calls = 0
        self.post_quant_conv = torch.nn.Identity()

    def _split_tiles(self, full, size, overlap):
        half = full // 2
        return [0, half], [half, half], [0, 0]

    def _decode_clip(self, z):
        raise AssertionError("install must replace this")

    def decoder(self, tile):
        self.decoder_calls += 1
        return tile.repeat_interleave(2, dim=-1).repeat_interleave(2, dim=-2)

    def _stitch_tiles(self, rows, y_overlaps, x_overlaps):
        top = torch.cat(rows[0], dim=-1)
        bottom = torch.cat(rows[1], dim=-1)
        return torch.cat([top, bottom], dim=-2)


def _install(monkeypatch, rank: int, world: int = 4):
    fake = _FakeDist()
    monkeypatch.setattr(tile_parallel, "dist", fake, raising=False)
    model = _Model()
    info = tile_parallel.install_tile_parallel(model, group=None, rank=rank, world=world)
    return fake, model, info


def test_helper_ranks_send_to_rank0_and_publish_nothing(monkeypatch):
    fake, model, info = _install(monkeypatch, rank=2)
    assert info is not None
    z = torch.zeros(1, 1, 7, 4, 4)
    assert model._decode_clip(z) is None
    assert [dst for dst, _ in fake.sent] == [0]
    assert not fake.received


def test_rank0_receives_from_every_helper_and_stitches(monkeypatch):
    fake, model, info = _install(monkeypatch, rank=0)
    assert info is not None
    z = torch.zeros(1, 1, 7, 4, 4)
    out = model._decode_clip(z)
    assert out is not None
    assert sorted(src for src, _ in fake.received) == [1, 2, 3]
    assert not fake.sent
    assert out.shape[-2:] == (8, 8)


def test_every_rank_decodes_its_own_share(monkeypatch):
    for rank in range(4):
        _, model, _ = _install(monkeypatch, rank=rank)
        model._decode_clip(torch.zeros(1, 1, 7, 4, 4))
        assert 0 < model.decoder_calls < 4, f"rank {rank} decoded {model.decoder_calls} times"
