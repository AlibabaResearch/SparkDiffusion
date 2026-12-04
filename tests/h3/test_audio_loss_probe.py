# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

import sparkstreamer.backends.minimax_h3.runtime as runtime_module
from sparkstreamer.errors import ConfigurationError

from .test_av_stage0p5_loss import _runtime

torch = pytest.importorskip("torch")


class _LoraCore:

    def __init__(self, a: Any, b: Any) -> None:
        self.a, self.b = a, b
        self.seeds: list[int | None] = []

    def forward_losses(self, batch: Any, *, noise_seed: int | None, audio_loss_weight: float, audio_condition: str) -> Any:
        del batch, audio_condition
        self.seeds.append(noise_seed)
        video = (2.0 * self.a).square().sum()
        audio = (3.0 * (self.a + self.b)).sum()
        return SimpleNamespace(total=video + audio_loss_weight * audio, video=video, audio=audio, audio_present=True)


def _probe_runtime(monkeypatch: pytest.MonkeyPatch, value: str | None, step: int = 0) -> tuple[Any, Any, Any]:
    if value is None:
        monkeypatch.delenv("SPARKSTREAMER_H3_AUDIO_LOSS_PROBE", raising=False)
    else:
        monkeypatch.setenv("SPARKSTREAMER_H3_AUDIO_LOSS_PROBE", value)
    monkeypatch.setattr(runtime_module, "sync_lora_gradients", lambda params: None)
    runtime = _runtime(0.5)
    a = torch.tensor([1.0, -2.0], requires_grad=True)
    b = torch.tensor([0.5, 0.5], requires_grad=True)
    runtime.core = _LoraCore(a, b)
    runtime.lora = SimpleNamespace(parameters=(a, b))
    runtime._global_step = step
    return runtime, a, b


def test_probe_leaves_the_update_unchanged_and_measures_both_terms(monkeypatch: pytest.MonkeyPatch) -> None:
    reference, a0, b0 = _probe_runtime(monkeypatch, None)
    plain = reference.train_microbatch(0, 1)
    assert "probe_grad_ratio_audio_video" not in plain.losses
    runtime, a, b = _probe_runtime(monkeypatch, "1")
    result = runtime.train_microbatch(0, 1)
    assert torch.equal(a.grad, a0.grad) and torch.equal(b.grad, b0.grad)
    assert torch.allclose(a.grad, torch.tensor([9.5, -14.5])) and torch.allclose(b.grad, torch.tensor([1.5, 1.5]))
    assert runtime.core.seeds == [None, 123, 123]
    video_norm, audio_norm = 320.0**0.5, 6.0
    losses = result.losses
    assert losses["probe_grad_norm_video"] == pytest.approx(video_norm)
    assert losses["probe_grad_norm_audio"] == pytest.approx(audio_norm)
    assert losses["probe_grad_ratio_audio_video"] == pytest.approx(audio_norm / video_norm)
    assert losses["probe_grad_cosine"] == pytest.approx(-24.0 / (audio_norm * video_norm))
    assert {key: value for key, value in losses.items() if not key.startswith("probe_")} == dict(plain.losses)


def test_probe_interval_and_value(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime, _a, _b = _probe_runtime(monkeypatch, "2", step=1)
    assert "probe_grad_ratio_audio_video" not in runtime.train_microbatch(0, 1).losses
    runtime, _a, _b = _probe_runtime(monkeypatch, "2", step=4)
    assert "probe_grad_ratio_audio_video" in runtime.train_microbatch(0, 1).losses
    for bad in ("0", "x", "-1"):
        runtime, _a, _b = _probe_runtime(monkeypatch, bad)
        with pytest.raises(ConfigurationError, match="SPARKSTREAMER_H3_AUDIO_LOSS_PROBE"):
            runtime.train_microbatch(0, 1)
