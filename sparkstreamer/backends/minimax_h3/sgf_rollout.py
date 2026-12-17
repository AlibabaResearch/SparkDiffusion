# Copyright 2026 SolarWM Contributors.
# Copyright (c) 2026 Alibaba Group Holding Limited. (modifications)
# SPDX-License-Identifier: Apache-2.0
# Modified from SolarWM: https://github.com/Junchao-cs/SolarWM (ce1da4e7705391eda8eeda6016c0fd3f614b975e).


from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from .distributed import broadcast_sp_tensor as broadcast_sequence_parallel_tensor
from .layout import build_stage0p5_layout, build_stage1_layout, patchify_video, unpatchify_video
from .sgf import SparkARSGFWindow, h3_sgf_schedule, h3_sgf_windows
from .sgf_attention import SparkARRawKVCache, SparkARSGFAttention
from .torch_flow import check_finite, predict_clean_sample, scale_noise
from .torch_layout import build_row_timesteps


@dataclass
class SparkARSGFInputs:
    prompt: torch.Tensor
    text_tags: torch.Tensor
    anchor_rows: torch.Tensor
    audio_rows: torch.Tensor
    audio_timestep: torch.Tensor
    camera_viewmats: torch.Tensor
    camera_K: torch.Tensor
    latent_height: int
    latent_width: int
    keyframe_timestep: float = 0.999
    sp_enabled: bool = False
    layouts: dict[str, Any] = field(default_factory=dict)
    rola_checkpoint: bool = False
    deterministic_attention: bool = False

    def layout(self, mode):
        if mode not in self.layouts:
            builder = build_stage1_layout if mode == "replay" else build_stage0p5_layout
            self.layouts[mode] = builder(
                self.text_tags.cpu(),
                50 if mode == "replay" else 5,
                self.latent_height,
                self.latent_width,
                self.audio_rows.shape[1] // 2,
            ).to(self.prompt.device)
        return self.layouts[mode]


@dataclass(frozen=True)
class SparkARSGFRollout:
    cache_target: torch.Tensor
    noisy_at_exit: torch.Tensor
    exit_index: int
    native_exit_timestep: torch.Tensor
    initial_noise: torch.Tensor | None = None


def h3_relay_update(current, x0, timestep, next_timestep):
    noise = (current - timestep * x0) / (1.0 - timestep)
    return scale_noise(x0, noise, next_timestep)


def _random_like(value, *, inputs, generator=None):
    noise = torch.randn(value.shape, device=value.device, dtype=value.dtype, generator=generator)
    if inputs.sp_enabled:
        broadcast_sequence_parallel_tensor(noise)
    return noise


def h3_student_forward(
    student,
    inputs: SparkARSGFInputs,
    noisy,
    timestep,
    *,
    clean=None,
    chunk_index=0,
    cache=None,
    commit_cache=False,
    return_velocity=False,
    use_rola=True,
):
    mode = "replay" if clean is not None else "rollout"
    layout = inputs.layout(mode)
    frames = 50 if mode == "replay" else 5
    video_parts = [inputs.anchor_rows]
    if clean is not None:
        video_parts.append(patchify_video(clean.detach()))
    video_parts.append(patchify_video(noisy))
    times, indices = build_row_timesteps(
        layout,
        timestep,
        inputs.audio_timestep,
        text_timestep=1.0,
        condition_video_timestep=inputs.keyframe_timestep,
        device=noisy.device,
    )
    control = SparkARSGFAttention(
        layout,
        inputs.camera_viewmats,
        inputs.camera_K,
        mode,
        chunk_index=chunk_index,
        cache=cache,
        commit_cache=commit_cache,
        rola_checkpoint=inputs.rola_checkpoint,
        deterministic_attention=inputs.deterministic_attention,
        use_rola=use_rola,
    )
    prediction, _ = student(
        hidden_states=torch.cat(video_parts, dim=1),
        audio_hidden_states=inputs.audio_rows,
        encoder_hidden_states=inputs.prompt,
        timestep=times,
        timestep_indices=indices,
        fused_prope=True,
        packed_sequence_parallel=inputs.sp_enabled,
        sgf_attention=control,
        return_dict=False,
        **layout.transformer_kwargs(),
    )
    velocity = unpatchify_video(
        prediction[:, layout.noisy_video_output_slice],
        frames,
        inputs.latent_height,
        inputs.latent_width,
    )
    if return_velocity:
        return velocity
    return predict_clean_sample(noisy, velocity, timestep)


def h3_sgf_rollout(
    *,
    student,
    inputs: SparkARSGFInputs,
    noise,
    exit_index=None,
    per_rank_exit_step=True,
    last_step_only=False,
    generator=None,
    video_shift=12.0,
    progress=None,
    inference_full_length=False,
    output_device=None,
    relay_steps=0,
    min_exit_index=0,
    finite_guard=None,
):
    if not 0 <= relay_steps < 4 or not 0 <= min_exit_index < 4:
        raise ValueError("H3 SGF relay steps and minimum exit index must lie in [0,4)")
    if output_device is not None and not inference_full_length:
        raise ValueError("Output offload is inference-only")
    if inference_full_length:
        count = int(noise.shape[2])
        if count <= 0 or count % 5 or exit_index != 3:
            raise ValueError(
                "Full-length H3 inference requires complete five-latent chunks and exit_index=3"
            )
        if inputs.camera_viewmats.shape[1] != count + 1 or inputs.camera_K.shape[1] != count + 1:
            raise ValueError("Full-length H3 inference requires anchor plus every rollout camera")
        windows = tuple(
            SparkARSGFWindow(i, max(0, i - 5) * 5, i * 5, (i + 1) * 5, (i + 1) * 5)
            for i in range(count // 5)
        )
    elif noise.shape[2] != 50:
        raise ValueError("H3 SGF requires exactly 50 rollout latents")
    else:
        windows = h3_sgf_windows()
    schedule, _ = h3_sgf_schedule(video_shift=video_shift, device=noise.device)
    if exit_index is None:
        selected = (
            torch.full((), 3, device=noise.device, dtype=torch.long)
            if last_step_only
            else torch.randint(min_exit_index, 4, (), device=noise.device, generator=generator)
        )
        if not per_rank_exit_step and torch.distributed.is_initialized():
            torch.distributed.broadcast(selected, src=0)
        if inputs.sp_enabled:
            broadcast_sequence_parallel_tensor(selected)
        exit_index = int(selected)
    if not min_exit_index <= exit_index < 4:
        raise ValueError(f"H3 SGF exit index must lie in [{min_exit_index},4)")
    cache = SparkARRawKVCache()
    committed, noisy_exits = [], []
    try:
        with torch.no_grad():
            for window in windows:
                current = noise[:, :, window.current_start : window.stop]
                exit_x0 = None
                for step_index, timestep in enumerate(schedule.timesteps):
                    if step_index == exit_index:
                        noisy_exits.append(
                            current.detach().to(output_device).clone()
                            if output_device
                            else current.detach().clone()
                        )
                    x0 = h3_student_forward(
                        student,
                        inputs,
                        current,
                        timestep,
                        chunk_index=window.chunk_index,
                        cache=cache,
                    )
                    check_finite(
                        x0,
                        label=f"H3 SGF chunk={window.chunk_index}, denoise={step_index}",
                        guard=finite_guard,
                    )
                    if step_index == exit_index:
                        exit_x0 = x0.detach().clone()
                    if step_index < relay_steps:
                        current = h3_relay_update(
                            current, x0, timestep, schedule.timesteps[step_index + 1]
                        )
                    elif step_index < 3:
                        current = scale_noise(
                            x0,
                            _random_like(x0, inputs=inputs, generator=generator),
                            schedule.timesteps[step_index + 1],
                        )
                    if step_index < 3:
                        check_finite(
                            current,
                            label=f"H3 SGF chunk={window.chunk_index}, next input={step_index + 1}",
                            guard=finite_guard,
                        )
                committed.append(exit_x0.to(output_device) if output_device else exit_x0)
                committed_x0 = h3_student_forward(
                    student,
                    inputs,
                    exit_x0,
                    noise.new_tensor(1.0),
                    chunk_index=window.chunk_index,
                    cache=cache,
                    commit_cache=True,
                )
                check_finite(
                    committed_x0, label=f"H3 SGF chunk={window.chunk_index}, commit", guard=finite_guard
                )
                if progress is not None:
                    progress(window.chunk_index + 1)
        return SparkARSGFRollout(
            torch.cat(committed, dim=2),
            torch.cat(noisy_exits, dim=2),
            exit_index,
            schedule.timesteps[exit_index],
            initial_noise=noise if relay_steps else None,
        )
    finally:
        cache.clear()


def h3_sgf_replay(*, student, inputs, rollout):
    return h3_student_forward(
        student,
        inputs,
        rollout.noisy_at_exit,
        rollout.native_exit_timestep,
        clean=rollout.cache_target,
    )
