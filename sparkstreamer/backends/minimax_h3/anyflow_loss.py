# Copyright 2026 SolarWM Contributors.
# Copyright (c) 2026 Alibaba Group Holding Limited. (modifications)
# SPDX-License-Identifier: Apache-2.0
# Modified from SolarWM: https://github.com/Junchao-cs/SolarWM (ce1da4e7705391eda8eeda6016c0fd3f614b975e).


from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from sparkstreamer.training.anyflow import (
    adaptive_rescale_non_diffusion_losses,
    apply_timestep_shift,
    bounded_difference_timesteps,
    central_difference_derivative,
    gaussian_timestep_weights,
)


def h3_anyflow_v15_loss(
    model_velocity: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    clean: torch.Tensor,
    noise: torch.Tensor,
    sigma_t: torch.Tensor,
    sigma_r: torch.Tensor,
    is_diffusion: torch.Tensor,
    *,
    epsilon: float,
    shift: float,
    num_train_timesteps: int = 1000,
    process_group=None,
) -> torch.Tensor:
    if clean.shape != noise.shape or clean.shape[0] != sigma_t.numel():
        raise ValueError("H3 AnyFlow clean/noise/time batch shapes disagree")
    shape = (clean.shape[0],) + (1,) * (clean.ndim - 1)
    raw_t = sigma_t.float() * num_train_timesteps
    raw_r = sigma_r.float() * num_train_timesteps
    noisy = (1 - sigma_t.view(shape)) * clean + sigma_t.view(shape) * noise

    def noise_velocity(sample, t, r):
        return -model_velocity(
            sample, 1 - t / num_train_timesteps, 1 - r / num_train_timesteps
        ).float()

    with torch.no_grad():
        diagonal = noise_velocity(noisy, raw_t, raw_t)
        plus_t, minus_t = bounded_difference_timesteps(
            raw_t,
            raw_r,
            epsilon=epsilon,
            num_train_timesteps=num_train_timesteps,
        )
        plus = noisy + diagonal * ((plus_t - raw_t) / num_train_timesteps).view(shape)
        minus = noisy - diagonal * ((raw_t - minus_t) / num_train_timesteps).view(shape)
        plus_v = noise_velocity(plus, plus_t, raw_r)
        minus_v = noise_velocity(minus, minus_t, raw_r)
        derivative = central_difference_derivative(plus_v, minus_v, plus_t, minus_t)
    del diagonal, plus, minus, plus_v, minus_v
    prediction = noise_velocity(noisy, raw_t, raw_r)
    residual = prediction + (raw_t - raw_r).view(shape) * derivative - (noise - clean)
    per_sample = residual.square().flatten(1).mean(1)
    per_sample = adaptive_rescale_non_diffusion_losses(
        per_sample,
        is_diffusion,
        process_group=process_group,
    )
    weights = gaussian_timestep_weights(
        raw_t,
        shift=shift,
        num_train_timesteps=num_train_timesteps,
    )
    return (per_sample * weights).mean()


@dataclass(frozen=True)
class SparkARAnyFlowAVLosses:

    video: torch.Tensor
    audio: torch.Tensor
    video_residual: torch.Tensor
    audio_residual: torch.Tensor


def h3_anyflow_v15_av_loss(
    model_velocity: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    clean_video: torch.Tensor,
    noise_video: torch.Tensor,
    clean_audio: torch.Tensor,
    noise_audio: torch.Tensor,
    progress_t: torch.Tensor,
    progress_r: torch.Tensor,
    is_diffusion: torch.Tensor,
    audio_present: torch.Tensor,
    *,
    epsilon: float,
    video_shift: float = 12.0,
    audio_shift: float = 3.0,
    num_train_timesteps: int = 1000,
    process_group=None,
) -> SparkARAnyFlowAVLosses:
    if clean_video.shape != noise_video.shape or clean_audio.shape != noise_audio.shape:
        raise ValueError("H3 AV AnyFlow clean/noise shapes disagree")
    batch = clean_video.shape[0]
    if clean_audio.shape[0] != batch or progress_t.numel() != batch or progress_r.numel() != batch:
        raise ValueError("H3 AV AnyFlow batch sizes disagree")
    total = float(num_train_timesteps)
    present = audio_present.reshape(batch).to(device=clean_video.device, dtype=torch.bool)
    is_diffusion = is_diffusion.reshape(batch).to(device=clean_video.device, dtype=torch.bool)

    def view(value: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        return value.reshape((batch,) + (1,) * (like.ndim - 1))

    t = progress_t.reshape(batch).float()
    r = progress_r.reshape(batch).float()
    sigma_tv, sigma_ta = apply_timestep_shift(t, video_shift), apply_timestep_shift(t, audio_shift)
    raw_tv = sigma_tv * total
    raw_rv = apply_timestep_shift(r, video_shift) * total
    raw_ta = sigma_ta * total
    raw_ra = torch.where(present, apply_timestep_shift(r, audio_shift) * total, raw_ta)
    noisy_v = (1 - view(sigma_tv, clean_video)) * clean_video + view(sigma_tv, clean_video) * noise_video
    noisy_a = (1 - view(sigma_ta, clean_audio)) * clean_audio + view(sigma_ta, clean_audio) * noise_audio

    def noise_velocity(video, audio, tv, rv, ta, ra):
        v, a = model_velocity(video, audio, 1 - tv / total, 1 - rv / total, 1 - ta / total, 1 - ra / total)
        return -v.float(), -a.float()

    def to_audio(raw_video: torch.Tensor) -> torch.Tensor:
        sigma = raw_video / total
        progress = sigma / (video_shift - (video_shift - 1.0) * sigma)
        return torch.where(present, apply_timestep_shift(progress, audio_shift) * total, raw_ta)

    with torch.no_grad():
        diag_v, diag_a = noise_velocity(noisy_v, noisy_a, raw_tv, raw_tv, raw_ta, raw_ta)
        plus_tv, minus_tv = bounded_difference_timesteps(
            raw_tv, raw_rv, epsilon=epsilon, num_train_timesteps=num_train_timesteps
        )
        plus_ta, minus_ta = to_audio(plus_tv), to_audio(minus_tv)
        plus_v = noisy_v + diag_v * view((plus_tv - raw_tv) / total, diag_v)
        minus_v = noisy_v - diag_v * view((raw_tv - minus_tv) / total, diag_v)
        plus_a = noisy_a + diag_a * view((plus_ta - raw_ta) / total, diag_a)
        minus_a = noisy_a - diag_a * view((raw_ta - minus_ta) / total, diag_a)
        plus_vel_v, plus_vel_a = noise_velocity(plus_v, plus_a, plus_tv, raw_rv, plus_ta, raw_ra)
        minus_vel_v, minus_vel_a = noise_velocity(minus_v, minus_a, minus_tv, raw_rv, minus_ta, raw_ra)
        derivative_v = central_difference_derivative(plus_vel_v, minus_vel_v, plus_tv, minus_tv)
        derivative_a = central_difference_derivative(plus_vel_a, minus_vel_a, plus_ta, minus_ta)
        derivative_a = torch.where(view(present, derivative_a), derivative_a, torch.zeros_like(derivative_a))
    del diag_v, diag_a, plus_v, minus_v, plus_a, minus_a, plus_vel_v, plus_vel_a, minus_vel_v, minus_vel_a
    prediction_v, prediction_a = noise_velocity(noisy_v, noisy_a, raw_tv, raw_rv, raw_ta, raw_ra)
    residual_v = prediction_v + view(raw_tv - raw_rv, prediction_v) * derivative_v - (noise_video - clean_video)
    residual_a = prediction_a + view(raw_ta - raw_ra, prediction_a) * derivative_a - (noise_audio - clean_audio)
    per_video = residual_v.square().flatten(1).mean(1)
    per_audio = residual_a.square().flatten(1).mean(1)
    video_residual, audio_residual = per_video.detach(), per_audio.detach()
    per_video = adaptive_rescale_non_diffusion_losses(per_video, is_diffusion, process_group=process_group)
    per_audio = adaptive_rescale_non_diffusion_losses(
        per_audio, is_diffusion & present, process_group=process_group
    )
    weights_v = gaussian_timestep_weights(raw_tv, shift=video_shift, num_train_timesteps=num_train_timesteps)
    weights_a = gaussian_timestep_weights(raw_ta, shift=audio_shift, num_train_timesteps=num_train_timesteps)
    return SparkARAnyFlowAVLosses(
        video=(per_video * weights_v).mean(),
        audio=(per_audio * weights_a * present.float()).mean(),
        video_residual=video_residual,
        audio_residual=audio_residual,
    )
