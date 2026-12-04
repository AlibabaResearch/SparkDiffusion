# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


import copy
import io

import pytest
import torch

from sparkstreamer.backends.minimax_h3.optimizer import FP32MasterAdamW


def _parameters(device="cpu"):
    return [
        torch.nn.Parameter(torch.linspace(-0.7, 0.9, 35, device=device).reshape(5, 7).bfloat16()),
        torch.nn.Parameter(torch.linspace(-0.3, 0.4, 13, device=device).bfloat16()),
    ]


def _gradient(parameters, iteration):
    for index, parameter in enumerate(parameters):
        parameter.grad = None if index == 1 and iteration % 3 == 0 else (
            torch.arange(parameter.numel(), device=parameter.device).reshape(parameter.shape)
            .add_(iteration + 1).sin().mul_(0.2).to(parameter.dtype)
        )


def _assert_equal(left, right):
    for lp, rp in zip(left.param_groups[0]["params"], right.param_groups[0]["params"], strict=True):
        assert torch.equal(lp.detach().cpu(), rp.detach().cpu())
        assert set(left.state.get(lp, {})) == set(right.state.get(rp, {}))
        for key, value in left.state.get(lp, {}).items():
            assert torch.equal(value.cpu(), right.state[rp][key].cpu()), key


@pytest.mark.parametrize("decay", [0.0, 0.03])
def test_cpu_policy_matches_default_and_restores_full_state(decay):
    live, parked = _parameters(), _parameters()
    reference = FP32MasterAdamW(live, lr=0.005, betas=(0.9, 0.95), weight_decay=decay)
    offloaded = FP32MasterAdamW(parked, lr=0.005, betas=(0.9, 0.95), weight_decay=decay,
                              state_device="cpu")
    for iteration in range(5):
        _gradient(live, iteration)
        _gradient(parked, iteration)
        reference.step()
        offloaded.step()
        _assert_equal(reference, offloaded)
    buffer = io.BytesIO()
    torch.save(offloaded.state_dict(), buffer)
    buffer.seek(0)
    saved = torch.load(buffer, map_location="cpu", weights_only=True)
    restored_parameters = [torch.nn.Parameter(p.detach().clone()) for p in parked]
    restored = FP32MasterAdamW(restored_parameters, lr=999, state_device="cpu")
    restored.load_state_dict(saved)
    saved_snapshot = copy.deepcopy(saved)
    for iteration in range(5, 9):
        _gradient(live, iteration)
        _gradient(restored_parameters, iteration)
        reference.step()
        restored.step()
        _assert_equal(reference, restored)
    for identifier, slots in saved["state"].items():
        for name, value in slots.items():
            assert torch.equal(value, saved_snapshot["state"][identifier][name])
    assert restored.state_device == torch.device("cpu")
    assert all(v.device.type == "cpu" and v.dtype == torch.float32
               for state in restored.state.values() for v in state.values())


def test_cpu_policy_preserves_lazy_state_and_rejects_corrupt_slots():
    parameters = _parameters()
    optimizer = FP32MasterAdamW(parameters, state_device="cpu")
    _gradient(parameters, 0)
    optimizer.step()
    assert parameters[1] not in optimizer.state
    state = optimizer.state[parameters[0]]
    assert state["step"].item() == 1
    state["exp_avg"] = state["exp_avg"].bfloat16()
    with pytest.raises(RuntimeError, match="exp_avg"):
        optimizer.step()
    saved = copy.deepcopy(optimizer.state_dict())
    saved["state"][0]["exp_avg"] = torch.zeros(3)
    with pytest.raises(ValueError, match="exp_avg"):
        FP32MasterAdamW(_parameters(), state_device="cpu").load_state_dict(saved)
    with pytest.raises(ValueError, match="state_device"):
        FP32MasterAdamW(_parameters(), state_device="cuda:0")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA; run on server")
def test_cuda_math_matches_default_and_only_one_parameter_is_active(monkeypatch):
    live, parked = _parameters("cuda"), _parameters("cuda")
    reference = FP32MasterAdamW(live, lr=0.01, betas=(0.9, 0.95), weight_decay=0.03)
    offloaded = FP32MasterAdamW(parked, lr=0.01, betas=(0.9, 0.95), weight_decay=0.03,
                              state_device="cpu")
    original = FP32MasterAdamW._step_parameter
    visited = []

    def audit(parameter, gradient, values, *args):
        if parameter in offloaded.state:
            active = [p for p, state in offloaded.state.items()
                      if state and state["master_param"].device.type == "cuda"]
            assert len(active) == 1 and active[0] is parameter
            assert values["step"].device.type == "cpu"
            visited.append(parameter)
        return original(parameter, gradient, values, *args)

    monkeypatch.setattr(offloaded, "_step_parameter", audit)
    for iteration in range(4):
        _gradient(live, iteration)
        _gradient(parked, iteration)
        reference.step()
        offloaded.step()
        _assert_equal(reference, offloaded)
        assert all(v.device.type == "cpu" for state in offloaded.state.values() for v in state.values())
    assert visited
    restored = FP32MasterAdamW(parked, state_device="cpu")
    restored.load_state_dict(reference.state_dict())
    assert all(v.device.type == "cpu" for state in restored.state.values() for v in state.values())
    _assert_equal(reference, restored)
