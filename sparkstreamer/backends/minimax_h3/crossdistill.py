# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any

import torch

from .crossdistill_config import SparkARCrossDistillConfig
from .sgf import h3_sgf_schedule
from .sgf_rollout import h3_student_forward
from .torch_flow import check_finite, shift_sigma
from .weight_swap import weight_swap_scope

SUPERVISED_LATENTS = 47


@dataclass(frozen=True)
class SparkARPCMResult:
    loss: torch.Tensor
    per_chunk: tuple[float, ...]


class SparkARSharedBasePCMTeacher:

    def __init__(self, lora: Any, spec: Any) -> None:
        from types import SimpleNamespace

        from .weights import load_initial_weights

        rola_keys = set(getattr(lora, "rola_keys", ()))
        self.parameters = {key: value for key, value in lora.parameter_by_key.items() if key not in rola_keys}
        self.snapshot = {key: torch.empty_like(value.detach(), device="cpu") for key, value in self.parameters.items()}
        self.stash = {key: torch.empty_like(value) for key, value in self.snapshot.items()}
        shim = SimpleNamespace(parameter_by_key=self.snapshot, rola_keys=(), rank=getattr(lora, "rank", 384))
        self.identity = load_initial_weights(spec, shim)

    @contextmanager
    def active(self):
        if torch.is_grad_enabled():
            raise RuntimeError("H3 shared-base PCM teacher swaps only under no_grad")
        for key, parameter in self.parameters.items():
            self.stash[key].copy_(parameter.data)
            parameter.data.copy_(self.snapshot[key])
        try:
            with weight_swap_scope():
                yield
        finally:
            for key, parameter in self.parameters.items():
                parameter.data.copy_(self.stash[key])


def pcm_teacher_timesteps(config: SparkARCrossDistillConfig, *, video_shift: float, device: Any) -> torch.Tensor:
    raw = torch.tensor(config.teacher_raw_sigmas(), dtype=torch.float32, device=device)
    return 1.0 - shift_sigma(raw, video_shift)


def crossing_timestep(config: SparkARCrossDistillConfig, *, video_shift: float, device: Any) -> torch.Tensor:
    schedule, _ = h3_sgf_schedule(video_shift=video_shift, device=device)
    return schedule.timesteps[config.crossing_step]


def h3_pcm_loss(
    *,
    student: Any,
    teacher: Any,
    inputs: Any,
    rollout: Any,
    config: SparkARCrossDistillConfig,
    video_shift: float = 12.0,
    teacher_scope: Any = None,
    teacher_use_rola: bool = True,
    finite_guard: Any = None,
) -> SparkARPCMResult:
    noise = rollout.initial_noise
    history = rollout.cache_target
    if noise is None or noise.shape != history.shape:
        raise ValueError("H3 PCM needs the rollout's starting noise for every chunk")
    times = pcm_teacher_timesteps(config, video_shift=video_shift, device=noise.device)
    crossing = crossing_timestep(config, video_shift=video_shift, device=noise.device)
    if not float(times[-1]) < float(crossing):
        raise ValueError("H3 PCM teacher steps must end before the crossing time")

    def velocity(model: Any, sample: Any, timestep: Any, **options: Any) -> Any:
        return h3_student_forward(
            model, inputs, sample, timestep, clean=history, return_velocity=True, **options
        ).float()

    scope = teacher_scope or nullcontext
    teacher_options = {} if teacher_use_rola else {"use_rola": False}
    with torch.no_grad():
        sample = noise
        for index in range(config.pcm_teacher_steps):
            with scope():
                teacher_velocity = velocity(teacher, sample, times[index], **teacher_options)
            sample = sample + (times[index + 1] - times[index]) * teacher_velocity
            check_finite(sample, label=f"H3 PCM teacher Euler step={index}", guard=finite_guard)
        target = sample + (crossing - times[-1]) * velocity(student, sample, times[-1])
        check_finite(target, label="H3 PCM student target", guard=finite_guard)
    prediction = noise + (crossing - times[0]) * velocity(student, noise, times[0])
    difference = (prediction - target.detach())[:, :, :SUPERVISED_LATENTS]
    check_finite(difference, label="H3 PCM prediction or target", guard=finite_guard)
    loss = 0.5 * difference.square().mean()
    check_finite(loss, label="H3 PCM loss", guard=finite_guard)
    with torch.no_grad():
        squared = difference.detach().square()
        per_chunk = tuple(
            float(0.5 * squared[:, :, start : start + 5].mean())
            for start in range(0, SUPERVISED_LATENTS, 5)
        )
    return SparkARPCMResult(loss=loss, per_chunk=per_chunk)


__all__ = [
    "SparkARPCMResult",
    "SparkARSharedBasePCMTeacher",
    "crossing_timestep",
    "h3_pcm_loss",
    "pcm_teacher_timesteps",
]
