# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any

import torch

from .av_layout import (
    build_av_rollout_plan,
    build_stage1_av_layout,
    build_stage1_av_row_timesteps,
    pack_audio,
    unpack_audio,
)
from .distributed import broadcast_sp_tensor
from .layout import build_stage0p5_layout, patchify_video, unpatchify_video
from .sgf import h3_sgf_schedule
from .sgf_attention_av import SparkARRawAVKVCache, SparkARSGFAttentionAV
from .torch_flow import check_finite, predict_clean_sample, scale_noise, shift_sigma
from .torch_layout import build_row_timesteps

ROLLOUT_LATENTS = 50
DECODED_LATENTS = 47
DECODED_AUDIO_LATENTS = 263


@dataclass
class SparkARSGFInputsAV:

    prompt: torch.Tensor
    text_tags: torch.Tensor
    anchor_rows: torch.Tensor
    camera_viewmats: torch.Tensor
    camera_K: torch.Tensor
    latent_height: int
    latent_width: int
    plan: Any
    keyframe_timestep: float = 0.999
    sp_enabled: bool = False
    rola_checkpoint: bool = False
    deterministic_attention: bool = False
    audio_window_rule: str = "time_trim"
    layouts: dict[int, Any] = field(default_factory=dict)

    @property
    def num_chunks(self) -> int:
        return len(self.plan.audio_chunk_bounds) - 1

    def chunk_layout(self, audio_latents: int) -> Any:
        if audio_latents not in self.layouts:
            self.layouts[audio_latents] = build_stage0p5_layout(
                self.text_tags.cpu(), 5, self.latent_height, self.latent_width, int(audio_latents)
            ).to(self.prompt.device)
        return self.layouts[audio_latents]

    def chunk_latents(self, chunk: int) -> torch.Tensor:
        bounds = self.plan.audio_chunk_bounds
        return self.plan.audio_row_latent[bounds[chunk] : (bounds[chunk] + bounds[chunk + 1]) // 2]


def av_plan(text_tags: Any, height: int, width: int, *, lag_latents: int, device: Any) -> Any:
    return build_stage1_av_layout(
        text_tags.detach().cpu().tolist(), ROLLOUT_LATENTS, height, width, audio_lag_latents=lag_latents
    ).to(device)


def av_rollout_plan(text_tags: Any, height: int, width: int, *, lag_latents: int, num_latents: int, device: Any) -> Any:
    return build_av_rollout_plan(
        text_tags.detach().cpu().tolist(), int(num_latents), height, width, audio_lag_latents=lag_latents
    ).to(device)


def _control(inputs: SparkARSGFInputsAV, layout: Any, mode: str, **options: Any) -> SparkARSGFAttentionAV:
    return SparkARSGFAttentionAV(
        layout,
        inputs.camera_viewmats,
        inputs.camera_K,
        mode,
        num_chunks=inputs.num_chunks,
        rola_checkpoint=inputs.rola_checkpoint,
        deterministic_attention=inputs.deterministic_attention,
        audio_window_rule=inputs.audio_window_rule,
        **options,
    )


def av_rollout_forward(
    model: Any,
    inputs: SparkARSGFInputsAV,
    chunk: int,
    video: Any,
    audio: Any,
    video_t: Any,
    audio_t: Any,
    cache: SparkARRawAVKVCache,
    *,
    commit: bool = False,
    use_rola: bool = True,
    video_r: Any = None,
    audio_r: Any = None,
) -> tuple[Any, Any]:
    batch, channels, width, count = audio.shape
    layout = inputs.chunk_layout(count)
    times, indices = build_row_timesteps(
        layout,
        video_t,
        audio_t,
        text_timestep=1.0,
        condition_video_timestep=inputs.keyframe_timestep,
        device=video.device,
    )
    anyflow = {}
    if video_r is not None or audio_r is not None:
        rows = times[indices]
        targets = rows.clone()
        if video_r is not None:
            targets[layout.noisy_video_indices] = torch.as_tensor(video_r, device=video.device).reshape(()).float()
        if audio_r is not None:
            targets[layout.audio_indices] = torch.as_tensor(audio_r, device=video.device).reshape(()).float()
        pairs, indices = torch.unique(torch.stack((rows, targets), dim=1), sorted=True, dim=0, return_inverse=True)
        times, anyflow = pairs[:, 0], {"r_timestep": pairs[:, 1]}
    control = _control(
        inputs,
        layout,
        "rollout",
        chunk_index=int(chunk),
        cache=cache,
        commit_cache=commit,
        audio_plan=inputs.plan,
        use_rola=use_rola,
    )
    prediction, audio_prediction = model(
        hidden_states=torch.cat((inputs.anchor_rows, patchify_video(video)), dim=1),
        audio_hidden_states=audio.permute(0, 1, 3, 2).reshape(batch, channels * count, width),
        encoder_hidden_states=inputs.prompt,
        timestep=times,
        **anyflow,
        timestep_indices=indices,
        fused_prope=True,
        packed_sequence_parallel=inputs.sp_enabled,
        sgf_attention=control,
        return_dict=False,
        **layout.transformer_kwargs(),
    )
    video_velocity = unpatchify_video(
        prediction[:, layout.noisy_video_output_slice], 5, inputs.latent_height, inputs.latent_width
    )
    audio_velocity = audio_prediction.reshape(batch, channels, count, width).permute(0, 1, 3, 2)
    return video_velocity, audio_velocity


def av_replay_forward(
    model: Any,
    inputs: SparkARSGFInputsAV,
    clean_video: Any,
    noisy_video: Any,
    clean_audio: Any,
    noisy_audio: Any,
    video_t: Any,
    audio_t: Any,
    *,
    use_rola: bool = True,
) -> tuple[Any, Any]:
    plan = inputs.plan
    times, indices = build_stage1_av_row_timesteps(
        plan, video_t, audio_t, keyframe_timestep=inputs.keyframe_timestep, device=noisy_video.device
    )
    prediction, audio_prediction = model(
        hidden_states=torch.cat(
            (inputs.anchor_rows, patchify_video(clean_video.detach()), patchify_video(noisy_video)), dim=1
        ),
        audio_hidden_states=torch.cat(
            (pack_audio(clean_audio.detach(), plan), pack_audio(noisy_audio, plan)), dim=1
        ),
        encoder_hidden_states=inputs.prompt,
        timestep=times,
        timestep_indices=indices,
        fused_prope=True,
        packed_sequence_parallel=inputs.sp_enabled,
        sgf_attention=_control(inputs, plan, "replay", use_rola=use_rola),
        return_dict=False,
        **plan.transformer_kwargs(),
    )
    video_velocity = unpatchify_video(
        prediction[:, plan.noisy_video_output_slice], ROLLOUT_LATENTS, inputs.latent_height, inputs.latent_width
    )
    return video_velocity, unpack_audio(audio_prediction[:, plan.noisy_audio_output_slice], plan)


def h3_av_schedules(*, device: Any, video_shift: float = 12.0, audio_shift: float = 3.0) -> tuple[Any, Any]:
    video, audio = h3_sgf_schedule(video_shift=video_shift, audio_shift=audio_shift, device=device)
    as_tensor = lambda grid: torch.as_tensor(grid.timesteps, device=device, dtype=torch.float32)
    return as_tensor(video), as_tensor(audio)


@dataclass(frozen=True)
class SparkARSGFRolloutAV:
    cache_target: torch.Tensor
    noisy_at_exit: torch.Tensor
    exit_index: int
    native_exit_timestep: torch.Tensor
    audio_target: torch.Tensor
    audio_noisy_at_exit: torch.Tensor
    audio_exit_timestep: torch.Tensor
    initial_noise: torch.Tensor | None = None
    audio_initial_noise: torch.Tensor | None = None


def _relay(current: Any, x0: Any, timestep: Any, next_timestep: Any) -> Any:
    noise = (current - timestep * x0) / (1.0 - timestep)
    return scale_noise(x0, noise, next_timestep)


def h3_sgf_rollout_av(
    *,
    student: Any,
    inputs: SparkARSGFInputsAV,
    video_noise: Any,
    audio_noise: Any,
    exit_index: int | None = None,
    generator: Any = None,
    relay_steps: int = 0,
    min_exit_index: int = 0,
    progress: Any = None,
    finite_guard: Any = None,
    history_video: Any = None,
    history_audio: Any = None,
    inference_full_length: bool = False,
    output_device: Any = None,
    use_rola: bool = True,
) -> SparkARSGFRolloutAV:
    if not 0 <= relay_steps < 4 or not 0 <= min_exit_index < 4:
        raise ValueError("H3 SGF relay steps and minimum exit index must lie in [0,4)")
    if output_device is not None and not inference_full_length:
        raise ValueError("Output offload is inference-only")
    if inference_full_length:
        count = int(video_noise.shape[2])
        if count <= 0 or count != 5 * inputs.num_chunks or exit_index != 3:
            raise ValueError("Full-length H3 AV inference needs whole five-latent chunks and exit_index=3")
        if relay_steps or min_exit_index or history_video is not None or history_audio is not None:
            raise ValueError("Full-length H3 AV inference samples native SGF on its own history")
        if inputs.camera_viewmats.shape[1] != count + 1 or inputs.camera_K.shape[1] != count + 1:
            raise ValueError("Full-length H3 AV inference requires anchor plus every rollout camera")
        if audio_noise.shape[-1] != inputs.plan.num_audio_latents:
            raise ValueError("H3 AV rollout audio noise differs from the rollout plan")
    elif video_noise.shape[2] != ROLLOUT_LATENTS or audio_noise.shape[-1] != inputs.plan.num_audio_latents:
        raise ValueError("H3 AV rollout noise differs from the 50-latent rollout plan")

    def keep(value: Any) -> Any:
        return value.to(output_device) if output_device is not None else value

    device = video_noise.device
    video_ts, audio_ts = h3_av_schedules(device=device)
    if exit_index is None:
        selected = torch.randint(min_exit_index, 4, (), device=device, generator=generator)
        if inputs.sp_enabled:
            broadcast_sp_tensor(selected)
        exit_index = int(selected)
    if not min_exit_index <= exit_index < 4:
        raise ValueError(f"H3 SGF exit index must lie in [{min_exit_index},4)")

    def fresh(value: Any) -> Any:
        noise = torch.randn(value.shape, device=value.device, dtype=value.dtype, generator=generator)
        if inputs.sp_enabled:
            broadcast_sp_tensor(noise)
        return noise

    one = torch.ones((), device=device)
    cache = SparkARRawAVKVCache()
    committed, exits, committed_audio, exits_audio = [], [], [], []
    try:
        with torch.no_grad():
            for chunk in range(inputs.num_chunks):
                latents = inputs.chunk_latents(chunk)
                video = video_noise[:, :, 5 * chunk : 5 * chunk + 5]
                audio = audio_noise.index_select(3, latents)
                for step in range(4):
                    if step == exit_index:
                        exits.append(keep(video.clone()))
                        exits_audio.append(keep(audio.clone()))
                    video_velocity, audio_velocity = av_rollout_forward(
                        student, inputs, chunk, video, audio, video_ts[step], audio_ts[step], cache,
                        use_rola=use_rola,
                    )
                    video_x0 = predict_clean_sample(video, video_velocity, video_ts[step])
                    audio_x0 = predict_clean_sample(audio, audio_velocity, audio_ts[step])
                    check_finite(
                        video_x0, audio_x0, label=f"H3 AV rollout chunk={chunk}, step={step}", guard=finite_guard
                    )
                    if step == exit_index:
                        exit_video, exit_audio = video_x0.clone(), audio_x0.clone()
                    if step < relay_steps:
                        video = _relay(video, video_x0, video_ts[step], video_ts[step + 1])
                        audio = _relay(audio, audio_x0, audio_ts[step], audio_ts[step + 1])
                    elif step < 3:
                        video = scale_noise(video_x0, fresh(video_x0), video_ts[step + 1])
                        audio = scale_noise(audio_x0, fresh(audio_x0), audio_ts[step + 1])
                    if step < 3:
                        check_finite(
                            video, audio, label=f"H3 AV rollout chunk={chunk}, next input={step + 1}", guard=finite_guard
                        )
                committed.append(keep(exit_video))
                committed_audio.append(keep(exit_audio))
                if history_video is not None or history_audio is not None:
                    from .eval_sampler import _commit_inputs

                    exit_video, exit_audio = _commit_inputs(
                        inputs, chunk, exit_video, exit_audio, history_video, history_audio
                    )
                commit_video, commit_audio = av_rollout_forward(
                    student, inputs, chunk, exit_video, exit_audio, one, one, cache, commit=True,
                    use_rola=use_rola,
                )
                check_finite(
                    commit_video, commit_audio, label=f"H3 AV rollout chunk={chunk}, commit", guard=finite_guard
                )
                if progress is not None:
                    progress(chunk + 1)
        return SparkARSGFRolloutAV(
            cache_target=torch.cat(committed, dim=2),
            noisy_at_exit=torch.cat(exits, dim=2),
            exit_index=exit_index,
            native_exit_timestep=video_ts[exit_index],
            audio_target=torch.cat(committed_audio, dim=3),
            audio_noisy_at_exit=torch.cat(exits_audio, dim=3),
            audio_exit_timestep=audio_ts[exit_index],
            initial_noise=video_noise if relay_steps else None,
            audio_initial_noise=audio_noise if relay_steps else None,
        )
    finally:
        cache.clear()


def h3_sgf_replay_av(*, student: Any, inputs: SparkARSGFInputsAV, rollout: SparkARSGFRolloutAV, use_rola: bool = True):
    video_velocity, audio_velocity = av_replay_forward(
        student,
        inputs,
        rollout.cache_target,
        rollout.noisy_at_exit,
        rollout.audio_target,
        rollout.audio_noisy_at_exit,
        rollout.native_exit_timestep,
        rollout.audio_exit_timestep,
        use_rola=use_rola,
    )
    return (
        predict_clean_sample(rollout.noisy_at_exit, video_velocity, rollout.native_exit_timestep),
        predict_clean_sample(rollout.audio_noisy_at_exit, audio_velocity, rollout.audio_exit_timestep),
    )


@dataclass(frozen=True)
class SparkARPCMResultAV:
    loss: torch.Tensor
    audio_loss: torch.Tensor
    per_chunk: tuple[float, ...]


def h3_pcm_loss_av(
    *,
    student: Any,
    teacher: Any,
    inputs: SparkARSGFInputsAV,
    rollout: SparkARSGFRolloutAV,
    config: Any,
    video_shift: float = 12.0,
    audio_shift: float = 3.0,
    teacher_scope: Any = None,
    teacher_use_rola: bool = True,
    finite_guard: Any = None,
) -> SparkARPCMResultAV:
    noise_v, noise_a = rollout.initial_noise, rollout.audio_initial_noise
    history_v, history_a = rollout.cache_target, rollout.audio_target
    if noise_v is None or noise_a is None or noise_v.shape != history_v.shape or noise_a.shape != history_a.shape:
        raise ValueError("H3 AV PCM needs the rollout's starting noise for every chunk of both modalities")
    raw = torch.tensor(config.teacher_raw_sigmas(), dtype=torch.float32, device=noise_v.device)
    times_v, times_a = 1.0 - shift_sigma(raw, video_shift), 1.0 - shift_sigma(raw, audio_shift)
    video_ts, audio_ts = h3_av_schedules(device=noise_v.device, video_shift=video_shift, audio_shift=audio_shift)
    crossing_v, crossing_a = video_ts[config.crossing_step], audio_ts[config.crossing_step]
    if not (float(times_v[-1]) < float(crossing_v) and float(times_a[-1]) < float(crossing_a)):
        raise ValueError("H3 PCM teacher steps must end before the crossing time")

    def velocity(model: Any, video: Any, audio: Any, index: int | None, **options: Any):
        tv = times_v[index] if index is not None else times_v[-1]
        ta = times_a[index] if index is not None else times_a[-1]
        v, a = av_replay_forward(model, inputs, history_v, video, history_a, audio, tv, ta, **options)
        return v.float(), a.float()

    scope = teacher_scope or nullcontext
    teacher_options = {} if teacher_use_rola else {"use_rola": False}
    with torch.no_grad():
        video, audio = noise_v, noise_a
        for index in range(config.pcm_teacher_steps):
            with scope():
                tv_vel, ta_vel = velocity(teacher, video, audio, index, **teacher_options)
            video = video + (times_v[index + 1] - times_v[index]) * tv_vel
            audio = audio + (times_a[index + 1] - times_a[index]) * ta_vel
            check_finite(video, audio, label=f"H3 AV PCM teacher Euler step={index}", guard=finite_guard)
        sv_vel, sa_vel = velocity(student, video, audio, None)
        target_v = video + (crossing_v - times_v[-1]) * sv_vel
        target_a = audio + (crossing_a - times_a[-1]) * sa_vel
        check_finite(target_v, target_a, label="H3 AV PCM student target", guard=finite_guard)
    pv_vel, pa_vel = velocity(student, noise_v, noise_a, 0)
    pred_v = noise_v + (crossing_v - times_v[0]) * pv_vel
    pred_a = noise_a + (crossing_a - times_a[0]) * pa_vel
    diff_v = (pred_v - target_v.detach())[:, :, :DECODED_LATENTS]
    diff_a = (pred_a - target_a.detach())[..., :DECODED_AUDIO_LATENTS]
    check_finite(diff_v, diff_a, label="H3 AV PCM prediction or target", guard=finite_guard)
    loss, audio_loss = 0.5 * diff_v.square().mean(), 0.5 * diff_a.square().mean()
    check_finite(loss, audio_loss, label="H3 AV PCM loss", guard=finite_guard)
    with torch.no_grad():
        squared = diff_v.detach().square()
        per_chunk = tuple(
            float(0.5 * squared[:, :, start : start + 5].mean()) for start in range(0, DECODED_LATENTS, 5)
        )
    return SparkARPCMResultAV(loss=loss, audio_loss=audio_loss, per_chunk=per_chunk)


__all__ = [
    "SparkARPCMResultAV",
    "SparkARSGFInputsAV",
    "SparkARSGFRolloutAV",
    "av_plan",
    "av_replay_forward",
    "av_rollout_plan",
    "av_rollout_forward",
    "h3_av_schedules",
    "h3_pcm_loss_av",
    "h3_sgf_replay_av",
    "h3_sgf_rollout_av",
]
