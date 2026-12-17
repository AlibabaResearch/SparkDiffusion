# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from sparkstreamer.backends.minimax_h3.flow_matching_loss import (
    SparkARFlowMatchingConfig,
    h3_flow_matching_loss,
    sample_h3_noise_level,
)
from sparkstreamer.backends.minimax_h3.stage0p5 import SparkARStage0p5Core


def _sparkdiffusion_trigflow_loss(x0, eps, t_trig, wan_velocity):
    t = t_trig.view(-1, *([1] * (x0.ndim - 1)))
    cos_t, sin_t = torch.cos(t), torch.sin(t)
    xt = cos_t * x0 + sin_t * eps
    c_skip = 1 / (cos_t + sin_t)
    c_out = -sin_t / (cos_t + sin_t)
    x0_pred = c_skip * xt + c_out * wan_velocity
    v_pred = (cos_t * xt - x0_pred) / sin_t
    v_target = cos_t * eps - sin_t * x0
    return ((v_pred - v_target) ** 2).mean(dim=tuple(range(1, x0.ndim)))


def test_trigflow_weighting_reproduces_sparkdiffusion_loss() -> None:
    generator = torch.Generator().manual_seed(0)
    for _ in range(8):
        x0 = torch.randn(1, 6, 5, generator=generator, dtype=torch.float64)
        eps = torch.randn(1, 6, 5, generator=generator, dtype=torch.float64)
        t_trig = torch.rand(1, generator=generator, dtype=torch.float64) * (math.pi / 2 - 0.02) + 0.01
        wan_velocity = torch.randn(1, 6, 5, generator=generator, dtype=torch.float64)
        reference = _sparkdiffusion_trigflow_loss(x0, eps, t_trig, wan_velocity)
        noise_level = torch.sin(t_trig) / (torch.cos(t_trig) + torch.sin(t_trig))
        ours = h3_flow_matching_loss(-wan_velocity, x0, eps, noise_level, weighting="trigflow")
        torch.testing.assert_close(ours.double(), reference.mean(), rtol=1e-5, atol=1e-7)


def test_uniform_unweighted_is_stage0p5_flow_matching() -> None:
    import torch.nn.functional as F

    config = SparkARFlowMatchingConfig(time_sampling="uniform", shift=12.0, weighting="none")
    ours = sample_h3_noise_level(config, generator=torch.Generator().manual_seed(7), device="cpu")
    stage0p5_t = SparkARStage0p5Core.shifted_timestep(
        torch.Generator().manual_seed(7), shift=12.0, device="cpu"
    )
    assert ours.shape == (1,)
    assert torch.equal(1.0 - ours[0], stage0p5_t)

    generator = torch.Generator().manual_seed(1)
    clean, noise, prediction = (torch.randn(1, 4, 3, generator=generator) for _ in range(3))
    loss = h3_flow_matching_loss(prediction, clean, noise, ours, weighting="none")
    torch.testing.assert_close(loss, F.mse_loss(prediction, clean - noise))


def test_logit_normal_matches_sparkdiffusion_lognormal_raw_rf() -> None:
    config = SparkARFlowMatchingConfig(time_sampling="logit_normal", shift=12.0)
    ours = sample_h3_noise_level(config, generator=torch.Generator().manual_seed(3), device="cpu")
    normal = torch.randn((), generator=torch.Generator().manual_seed(3))
    sigma = torch.exp(normal * 1.6 - 0.8)
    rf_t = sigma / (sigma + 1.0)
    expected = 12.0 * rf_t / (1 + 11.0 * rf_t)
    torch.testing.assert_close(ours[0], expected)


def test_default_is_uniform_shift12_with_trigflow_weight() -> None:
    config = SparkARFlowMatchingConfig.from_mapping({})
    assert (config.time_sampling, config.shift, config.weighting) == ("uniform", 12.0, "trigflow")
    s = torch.tensor([0.0, 0.5, 1.0])
    loss = [
        h3_flow_matching_loss(torch.ones(1, 2), torch.zeros(1, 2), torch.zeros(1, 2), v.view(1), weighting="trigflow")
        for v in s
    ]
    torch.testing.assert_close(torch.stack(loss), torch.tensor([1.0, 0.5, 1.0]))


@pytest.mark.parametrize(
    "values",
    [
        {"time_sampling": "lognormal"},
        {"weighting": "edm"},
        {"shift": 0.0},
        {"logit_std": -1.0},
        {"shift": float("nan")},
        {"unknown": 1},
    ],
)
def test_invalid_flow_matching_config_is_rejected(values) -> None:
    with pytest.raises(ValueError):
        SparkARFlowMatchingConfig.from_mapping(values)


def test_stage1_flow_matching_route_is_supported() -> None:
    from sparkstreamer.config.routes import Route, supported_routes

    assert Route("minimax_h3", "stage1", "teacher_forcing", "flow_matching") in supported_routes()
