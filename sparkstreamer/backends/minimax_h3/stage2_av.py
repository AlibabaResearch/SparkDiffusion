# Copyright 2026 SolarWM Contributors.
# Copyright (c) 2026 Alibaba Group Holding Limited. (modifications)
# SPDX-License-Identifier: Apache-2.0
# Modified from SolarWM: https://github.com/Junchao-cs/SolarWM (ce1da4e7705391eda8eeda6016c0fd3f614b975e).
# The camera checks and padding in prepare_inputs come from SolarWM's stage2.py.

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .audio_dmd import pack_score_audio
from .layout import patchify_video
from .sgf_rollout_av import (
    SparkARSGFInputsAV,
    av_plan,
    h3_pcm_loss_av,
    h3_sgf_replay_av,
    h3_sgf_rollout_av,
)
from .sgf import h3_sgf_score_timesteps
from .stage2 import SparkARSGFCore
from .torch_flow import scale_noise


@dataclass(frozen=True)
class SparkARAVScoreInputs:

    noisy: Any
    noise: Any
    video_time: Any
    audio: Any
    audio_noise: Any
    audio_time: Any
    audio_clean: Any


class SparkARSGFAVCore(SparkARSGFCore):

    def __init__(
        self, model: Any, silence_latents: Any, device: Any, *, lag_latents: int, audio_window_rule: str
    ) -> None:
        super().__init__(model, silence_latents, device)
        self.lag_latents = int(lag_latents)
        self.audio_window_rule = str(audio_window_rule)
        self._plans: dict[tuple, Any] = {}

    def _plan(self, tags: Any, height: int, width: int) -> Any:
        key = (tuple(tags.detach().cpu().tolist()), height, width)
        if key not in self._plans:
            self._plans[key] = av_plan(tags, height, width, lag_latents=self.lag_latents, device=self.device)
            while len(self._plans) > 4:
                self._plans.pop(next(iter(self._plans)))
        return self._plans[key]

    def prepare_inputs(self, batch: Any, *, generator: Any = None) -> SparkARSGFInputsAV:
        import torch

        from .distributed import is_sequence_parallel_enabled

        prompt = batch.prompt_embeds.unsqueeze(0).to(self.device, torch.bfloat16)
        tags = batch.text_token_tags.to(self.device, torch.long)
        anchor = batch.anchor_latents.unsqueeze(0).to(self.device, torch.float32)
        views = batch.camera_viewmats.unsqueeze(0).to(self.device, torch.float32)
        intrinsics = batch.camera_K.unsqueeze(0).to(self.device, torch.float32)
        self._broadcast_logical_sample(prompt, tags, anchor, views, intrinsics)
        if views.shape[1] == 47 * 1008:
            for value in (views, intrinsics):
                grouped = value.unflatten(1, (47, 1008))
                if not torch.equal(grouped, grouped[:, :, :1].expand_as(grouped)):
                    raise ValueError("H3 SGF needs one camera per latent; spatial cameras differ")
            views, intrinsics = views[:, ::1008], intrinsics[:, ::1008]
        if views.shape[1] != 47 or intrinsics.shape[1] != 47:
            raise ValueError("H3 SGF requires the exact 47 source latent cameras")
        views = torch.cat((views[:, :1], views, views[:, -1:].expand(-1, 3, -1, -1)), 1)
        intrinsics = torch.cat((intrinsics[:, :1], intrinsics, intrinsics[:, -1:].expand(-1, 3, -1, -1)), 1)
        anchor = scale_noise(anchor, self.random_like(anchor, generator=generator), 0.999)
        height, width = int(anchor.shape[-2]), int(anchor.shape[-1])
        return SparkARSGFInputsAV(
            prompt=prompt,
            text_tags=tags,
            anchor_rows=patchify_video(anchor),
            camera_viewmats=views,
            camera_K=intrinsics,
            latent_height=height,
            latent_width=width,
            plan=self._plan(tags, height, width),
            sp_enabled=is_sequence_parallel_enabled(),
            rola_checkpoint=self.rola_checkpoint,
            deterministic_attention=self.deterministic_attention,
            audio_window_rule=self.audio_window_rule,
        )

    def rollout(
        self,
        inputs: SparkARSGFInputsAV,
        *,
        generator: Any = None,
        exit_index: int | None = None,
        progress: Any = None,
        finite_guard: Any = None,
        history_video: Any = None,
        history_audio: Any = None,
    ) -> Any:
        import torch

        audio = torch.empty((1, 2, 32, inputs.plan.num_audio_latents), device=self.device, dtype=torch.float32)
        video = torch.empty(
            (1, 24, 50, inputs.latent_height, inputs.latent_width), device=self.device, dtype=torch.float32
        )
        audio_noise = self.random_like(audio, generator=generator)
        video_noise = self.random_like(video, generator=generator)
        return h3_sgf_rollout_av(
            student=self.model,
            inputs=inputs,
            video_noise=video_noise,
            audio_noise=audio_noise,
            exit_index=exit_index,
            generator=generator,
            relay_steps=self.relay_steps,
            min_exit_index=self.min_exit_index,
            progress=progress,
            finite_guard=finite_guard,
            history_video=history_video,
            history_audio=history_audio,
        )

    def score_inputs_av(self, clean: Any, audio: Any, *, independent_fraction: float = 0.0) -> SparkARAVScoreInputs:
        import torch

        video_time, audio_time = h3_sgf_score_timesteps(device=self.device)
        if independent_fraction > 0:
            coin = torch.rand((), device=self.device)
            _, own = h3_sgf_score_timesteps(device=self.device)
            audio_time = torch.where(coin < independent_fraction, own, audio_time)
        self._broadcast_logical_sample(video_time, audio_time)
        noise = self.random_like(clean)
        audio_clean = pack_score_audio(audio)
        audio_noise = self.random_like(audio_clean)
        return SparkARAVScoreInputs(
            noisy=scale_noise(clean, noise, video_time),
            noise=noise,
            video_time=video_time,
            audio=scale_noise(audio_clean, audio_noise, audio_time),
            audio_noise=audio_noise,
            audio_time=audio_time,
            audio_clean=audio_clean,
        )

    def replay_av(self, student: Any, inputs: SparkARSGFInputsAV, rollout: Any) -> tuple[Any, Any]:
        return h3_sgf_replay_av(student=student, inputs=inputs, rollout=rollout)

    def pcm_loss(self, **kwargs: Any) -> Any:
        return h3_pcm_loss_av(**kwargs)

    supports_real_history = True

    def generate(
        self, batch: Any, *, noise_seed: int, num_inference_steps: int, history: str = "self", **_: Any
    ) -> Any:
        import torch

        if num_inference_steps != 4:
            raise ValueError("H3 SGF validation requires four denoiser evaluations")
        generator = torch.Generator(device=self.device).manual_seed(int(noise_seed))
        with torch.no_grad():
            inputs = self.prepare_inputs(batch, generator=generator)
            history_video, history_audio = self._real_history(history, batch)
            rollout = self.rollout(
                inputs,
                generator=generator,
                exit_index=3,
                history_video=history_video,
                history_audio=history_audio,
            )
        return rollout.cache_target[:, :, :47], rollout.audio_target[0, ..., :263]

    def _real_history(self, history: str, batch: Any) -> tuple[Any, Any]:
        from .eval_sampler import resolve_history

        return resolve_history(history, batch, device=self.device, broadcast=self._broadcast_logical_sample)

    def generate_joint(self, *args: Any, **kwargs: Any) -> Any:
        return self.generate(*args, **kwargs)


def make_sgf_core(model: Any, silence_latents: Any, device: Any, train: Any) -> SparkARSGFCore:
    if train.get("audio_layout", "prefix") != "chunk_causal":
        return SparkARSGFCore(model, silence_latents, device)
    return SparkARSGFAVCore(
        model,
        silence_latents,
        device,
        lag_latents=int(train["audio_lag_latents"]),
        audio_window_rule=str(train.get("audio_window_rule", "time_trim")),
    )


__all__ = ["SparkARAVScoreInputs", "SparkARSGFAVCore", "make_sgf_core"]
