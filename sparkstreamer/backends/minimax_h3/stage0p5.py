# Copyright 2026 SolarWM Contributors.
# Copyright (c) 2026 Alibaba Group Holding Limited. (modifications)
# SPDX-License-Identifier: Apache-2.0
# Modified from SolarWM: https://github.com/Junchao-cs/SolarWM (ce1da4e7705391eda8eeda6016c0fd3f614b975e).


from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from .artifacts import SparkARArtifactBatch
from .codec import H3_AUDIO_CONDITIONS
from .distributed import broadcast_sp_tensor, is_sequence_parallel_enabled
from .flow import make_shifted_schedule
from .layout import (
    SparkARPackedLayout,
    build_row_timesteps,
    build_stage0p5_layout,
    patchify_video,
    unpatchify_video,
)


@dataclass(frozen=True)
class SparkARTorchLayout:
    source: SparkARPackedLayout
    position_ids: Any
    token_tags: Any
    video_indices: Any
    audio_indices: Any
    text_indices: Any
    camera_video_indices: Any
    camera_frame_ids: Any

    @property
    def target_video_output_slice(self) -> slice:
        return self.source.target_video_output_slice


@dataclass(frozen=True)
class SparkARStage0p5Losses:
    total: Any
    video: Any
    audio: Any | None
    audio_present: bool | None = None
    diagnostics: Any | None = None
    raw_mse: Any | None = None


class SparkARStage0p5Core:

    def __init__(self, model: Any, silence_latents: Any, device: Any) -> None:
        self.model = model
        self.device = device
        self.silence = silence_latents
        self._layouts: dict[str, SparkARTorchLayout] = {}

    def layout(self, tags: Any) -> SparkARTorchLayout:
        import torch

        tags_cpu = tags.detach().cpu().long().numpy()
        key = hashlib.blake2s(tags_cpu.tobytes()).hexdigest()
        cached = self._layouts.get(key)
        if cached is not None:
            return cached
        source = build_stage0p5_layout(tags_cpu, 47, 48, 84, 263)
        layout = SparkARTorchLayout(
            source=source,
            position_ids=torch.from_numpy(source.position_ids).to(self.device),
            token_tags=torch.from_numpy(source.token_tags).long().to(self.device),
            video_indices=torch.from_numpy(source.video_indices).long().to(self.device),
            audio_indices=torch.from_numpy(source.audio_indices).long().to(self.device),
            text_indices=torch.from_numpy(source.text_indices).long().to(self.device),
            camera_video_indices=torch.from_numpy(source.camera_video_indices)
            .long()
            .to(self.device),
            camera_frame_ids=torch.from_numpy(source.camera_frame_ids).long().to(self.device),
        )
        self._layouts[key] = layout
        while len(self._layouts) > 4:
            self._layouts.pop(next(iter(self._layouts)))
        return layout

    def audio_rows(self) -> Any:
        audio = self.silence.to(
            device=self.device, dtype=__import__("torch").float32, non_blocking=True
        ).unsqueeze(0)
        return audio.permute(0, 1, 3, 2).reshape(1, -1, 32).contiguous()

    @staticmethod
    def _broadcast_logical_sample(*values: Any) -> None:

        if is_sequence_parallel_enabled():
            for value in values:
                broadcast_sp_tensor(value)

    def _camera(self, batch: SparkARArtifactBatch, layout: SparkARTorchLayout) -> tuple[Any, Any, Any]:
        import torch

        views = batch.camera_viewmats.to(
            self.device, dtype=torch.float32, non_blocking=True
        ).unsqueeze(0)
        K = batch.camera_K.to(self.device, dtype=torch.float32, non_blocking=True).unsqueeze(0)
        if views.shape[1] == 47:
            return views, K, layout.camera_frame_ids
        if views.shape[1] == 47 * 1008:
            anchor_views = views[:, :1008]
            anchor_K = K[:, :1008]
            return (
                torch.cat((anchor_views, views), dim=1),
                torch.cat((anchor_K, K), dim=1),
                None,
            )
        raise RuntimeError("H3 camera artifact is neither latent nor token aligned")

    @staticmethod
    def shifted_timestep(generator: Any | None, *, shift: float, device: Any) -> Any:
        import torch

        sigma = torch.rand((), generator=generator, device=device, dtype=torch.float32)
        shifted = float(shift) * sigma / (1.0 + (float(shift) - 1.0) * sigma)
        return 1.0 - shifted

    @staticmethod
    def _row_times(
        layout: SparkARTorchLayout, video_t: Any, audio_t: Any, device: Any
    ) -> tuple[Any, Any]:
        import torch

        times, inverse = build_row_timesteps(
            layout.source,
            float(video_t.item()),
            float(audio_t.item()),
            condition_video_timestep=0.999,
        )
        return (
            torch.from_numpy(times).to(device=device, dtype=torch.float32),
            torch.from_numpy(inverse).to(device=device, dtype=torch.long),
        )

    def _forward(
        self,
        *,
        video_rows: Any,
        audio_rows: Any,
        prompt: Any,
        layout: SparkARTorchLayout,
        video_t: Any,
        audio_t: Any,
        viewmats: Any,
        K: Any,
        frame_ids: Any,
        fused_prope: bool = True,
    ) -> tuple[Any, Any]:
        times, inverse = self._row_times(layout, video_t, audio_t, self.device)
        video, audio = self.model(
            hidden_states=video_rows,
            audio_hidden_states=audio_rows,
            encoder_hidden_states=prompt,
            timestep=times,
            timestep_indices=inverse,
            token_tags=layout.token_tags,
            position_ids=layout.position_ids,
            video_indices=layout.video_indices,
            audio_indices=layout.audio_indices,
            text_indices=layout.text_indices,
            attention_mask=None,
            fused_prope=fused_prope,
            prope_token_indices=layout.camera_video_indices,
            prope_frame_ids=frame_ids,
            cam_viewmats=viewmats,
            cam_K=K,
            stage0p5_sequence_parallel=is_sequence_parallel_enabled(),
            return_dict=False,
        )
        return video[:, layout.target_video_output_slice], audio

    def forward_losses(
        self,
        batch: SparkARArtifactBatch,
        *,
        noise_seed: int | None,
        audio_loss_weight: float,
        audio_condition: str = "data",
        noise_level: float | None = None,
        audio_noise_level: float | None = None,
        fused_prope: bool = True,
    ) -> SparkARStage0p5Losses:

        import torch
        import torch.nn.functional as F

        generator = (
            None
            if noise_seed is None
            else torch.Generator(device=self.device).manual_seed(int(noise_seed))
        )
        clean = batch.target_latents.to(
            self.device, dtype=torch.float32, non_blocking=True
        ).unsqueeze(0)
        anchor = batch.anchor_latents.to(
            self.device, dtype=torch.float32, non_blocking=True
        ).unsqueeze(0)
        prompt = batch.prompt_embeds.to(
            self.device, dtype=torch.bfloat16, non_blocking=True
        ).unsqueeze(0)
        tags = batch.text_token_tags.to(self.device, dtype=torch.long)
        self._broadcast_logical_sample(tags)
        layout = self.layout(tags)
        viewmats, K, frame_ids = self._camera(batch, layout)
        if audio_loss_weight < 0:
            raise ValueError("H3 audio_loss_weight must be non-negative")
        if audio_condition not in H3_AUDIO_CONDITIONS:
            raise ValueError(f"H3 audio_condition must be one of {H3_AUDIO_CONDITIONS}")
        if audio_condition == "silence" and audio_loss_weight > 0:
            raise ValueError("H3 audio loss requires audio_condition='data'")
        audio_target_latents = getattr(batch, "audio_latents", None)
        if audio_loss_weight > 0 and audio_target_latents is None:
            raise RuntimeError("H3 audio loss requires per-sample AudioVAE target latents")
        audio_present = getattr(batch, "audio_present", None)
        if audio_target_latents is not None and audio_present is None:
            raise RuntimeError("H3 per-sample audio latents require audio_present")
        audio_clean = (
            self.audio_rows()
            if audio_target_latents is None or audio_condition == "silence"
            else audio_target_latents.to(self.device, dtype=torch.float32, non_blocking=True)
            .permute(0, 2, 1)
            .reshape(1, -1, 32)
            .contiguous()
        )
        present = (
            None
            if audio_target_latents is None
            else torch.tensor(
                1.0 if audio_present else 0.0, device=self.device, dtype=torch.float32
            )
        )
        sample = (clean, anchor, prompt, viewmats, K, audio_clean)
        self._broadcast_logical_sample(*sample, *(() if present is None else (present,)))
        anchor_noise = torch.randn(
            anchor.shape, generator=generator, device=self.device, dtype=torch.float32
        )
        audio_noise = torch.randn(
            audio_clean.shape, generator=generator, device=self.device, dtype=torch.float32
        )
        audio_t = self.shifted_timestep(generator, shift=3.0, device=self.device)
        video_noise = torch.randn(
            clean.shape, generator=generator, device=self.device, dtype=torch.float32
        )
        video_t = self.shifted_timestep(generator, shift=12.0, device=self.device)
        if audio_noise_level is not None:
            audio_t = torch.full_like(audio_t, 1.0 - float(audio_noise_level))
        if noise_level is not None:
            video_t = torch.full_like(video_t, 1.0 - float(noise_level))
        if is_sequence_parallel_enabled():
            for value in (anchor_noise, audio_noise, video_noise, video_t, audio_t):
                broadcast_sp_tensor(value)
        anchor_t = torch.tensor(0.999, device=self.device, dtype=anchor.dtype)
        anchor_noisy = anchor_t * anchor + (1.0 - anchor_t) * anchor_noise
        audio_noisy = audio_t * audio_clean + (1.0 - audio_t) * audio_noise
        video_noisy = video_t * clean + (1.0 - video_t) * video_noise
        video_rows = torch.cat((patchify_video(anchor_noisy), patchify_video(video_noisy)), dim=1)
        target_rows = patchify_video(clean - video_noise)
        prediction, audio_prediction = self._forward(
            video_rows=video_rows,
            audio_rows=audio_noisy,
            prompt=prompt,
            layout=layout,
            video_t=video_t,
            audio_t=audio_t,
            viewmats=viewmats,
            K=K,
            frame_ids=frame_ids,
            fused_prope=fused_prope,
        )
        if tuple(prediction.shape) != tuple(target_rows.shape):
            raise RuntimeError(
                f"H3 predicted rows {tuple(prediction.shape)} != {tuple(target_rows.shape)}"
            )
        video_loss = F.mse_loss(prediction.float(), target_rows.float())
        if audio_loss_weight == 0:
            return SparkARStage0p5Losses(total=video_loss, video=video_loss, audio=None)
        audio_target = audio_clean - audio_noise
        if tuple(audio_prediction.shape) != tuple(audio_target.shape):
            raise RuntimeError(
                f"H3 predicted audio rows {tuple(audio_prediction.shape)} != "
                f"target {tuple(audio_target.shape)}"
            )
        audio_loss = F.mse_loss(audio_prediction.float(), audio_target.float()) * present
        return SparkARStage0p5Losses(
            total=video_loss + float(audio_loss_weight) * audio_loss,
            video=video_loss,
            audio=audio_loss,
            audio_present=bool(present.item()),
        )

    def forward_loss(self, batch: SparkARArtifactBatch, *, noise_seed: int | None) -> Any:

        return self.forward_losses(
            batch,
            noise_seed=noise_seed,
            audio_loss_weight=0.0,
            audio_condition="silence",
        ).total

    def generate(
        self,
        batch: SparkARArtifactBatch,
        *,
        noise_seed: int,
        num_inference_steps: int,
        audio_condition: str = "silence",
    ) -> Any:

        video, _audio = self._generate(
            batch,
            noise_seed=noise_seed,
            num_inference_steps=num_inference_steps,
            generate_audio=False,
            audio_condition=audio_condition,
        )
        return video

    def generate_joint(
        self, batch: SparkARArtifactBatch, *, noise_seed: int, num_inference_steps: int
    ) -> tuple[Any, Any]:

        video, audio = self._generate(
            batch,
            noise_seed=noise_seed,
            num_inference_steps=num_inference_steps,
            generate_audio=True,
        )
        if audio is None:
            raise RuntimeError("H3 joint generation returned no audio latents")
        return video, audio

    def _generate(
        self,
        batch: SparkARArtifactBatch,
        *,
        noise_seed: int,
        num_inference_steps: int,
        generate_audio: bool,
        audio_condition: str = "silence",
    ) -> tuple[Any, Any | None]:
        import torch

        generator = torch.Generator(device=self.device).manual_seed(int(noise_seed))
        anchor = batch.anchor_latents.to(
            self.device, dtype=torch.float32, non_blocking=True
        ).unsqueeze(0)
        prompt = batch.prompt_embeds.to(
            self.device, dtype=torch.bfloat16, non_blocking=True
        ).unsqueeze(0)
        tags = batch.text_token_tags.to(self.device, dtype=torch.long)
        self._broadcast_logical_sample(tags)
        layout = self.layout(tags)
        viewmats, K, frame_ids = self._camera(batch, layout)
        self._broadcast_logical_sample(anchor, prompt, viewmats, K)
        anchor_noise = torch.randn(
            anchor.shape, generator=generator, device=self.device, dtype=torch.float32
        )
        if audio_condition not in H3_AUDIO_CONDITIONS:
            raise ValueError(f"H3 audio_condition must be one of {H3_AUDIO_CONDITIONS}")
        stored_audio = getattr(batch, "audio_latents", None)
        audio_clean = (
            self.audio_rows()
            if audio_condition == "silence" or stored_audio is None
            else stored_audio.to(self.device, dtype=torch.float32, non_blocking=True)
            .permute(0, 2, 1)
            .reshape(1, -1, 32)
            .contiguous()
        )
        if audio_condition == "data" and stored_audio is not None:
            self._broadcast_logical_sample(audio_clean)
        audio_noise = torch.randn(
            audio_clean.shape, generator=generator, device=self.device, dtype=torch.float32
        )
        current_audio = audio_noise
        current = torch.randn(
            (1, 24, 47, 48, 84),
            generator=generator,
            device=self.device,
            dtype=torch.float32,
        )
        if is_sequence_parallel_enabled():
            for value in (anchor_noise, audio_noise, current):
                broadcast_sp_tensor(value)
        anchor_rows = patchify_video(0.999 * anchor + 0.001 * anchor_noise)
        video_schedule = make_shifted_schedule(num_inference_steps, shift=12.0)
        audio_schedule = make_shifted_schedule(num_inference_steps, shift=3.0)
        with torch.no_grad():
            for index, (video_time, audio_time) in enumerate(
                zip(
                    video_schedule.timesteps,
                    audio_schedule.timesteps,
                    strict=True,
                )
            ):
                video_t = torch.tensor(float(video_time), device=self.device)
                audio_t = torch.tensor(float(audio_time), device=self.device)
                audio_rows = (
                    current_audio
                    if generate_audio
                    else audio_t * audio_clean + (1.0 - audio_t) * audio_noise
                )
                prediction_rows, audio_prediction_rows = self._forward(
                    video_rows=torch.cat((anchor_rows, patchify_video(current)), dim=1),
                    audio_rows=audio_rows,
                    prompt=prompt,
                    layout=layout,
                    video_t=video_t,
                    audio_t=audio_t,
                    viewmats=viewmats,
                    K=K,
                    frame_ids=frame_ids,
                )
                velocity = unpatchify_video(prediction_rows, 47, 48, 84, channels=24).float()
                if tuple(velocity.shape) != tuple(current.shape):
                    raise RuntimeError(
                        f"H3 inference velocity {tuple(velocity.shape)} != "
                        f"sample {tuple(current.shape)}"
                    )
                if not bool(torch.isfinite(velocity).all().item()):
                    raise FloatingPointError("H3 Stage0.5 inference predicted non-finite velocity")
                sigma = float(video_schedule.sigmas[index])
                sigma_next = float(video_schedule.sigmas[index + 1])
                if sigma == 0:
                    raise RuntimeError("H3 Euler schedule reached sigma zero early")
                denoised = current + sigma * velocity
                ratio = sigma_next / sigma
                current = ratio * current + (1.0 - ratio) * denoised
                if generate_audio:
                    if tuple(audio_prediction_rows.shape) != tuple(current_audio.shape):
                        raise RuntimeError(
                            f"H3 audio inference velocity {tuple(audio_prediction_rows.shape)} != "
                            f"sample {tuple(current_audio.shape)}"
                        )
                    audio_velocity = audio_prediction_rows.float()
                    if not bool(torch.isfinite(audio_velocity).all().item()):
                        raise FloatingPointError(
                            "H3 Stage0.5 inference predicted non-finite audio velocity"
                        )
                    audio_sigma = float(audio_schedule.sigmas[index])
                    audio_sigma_next = float(audio_schedule.sigmas[index + 1])
                    if audio_sigma == 0:
                        raise RuntimeError("H3 audio Euler schedule reached sigma zero early")
                    audio_denoised = current_audio + audio_sigma * audio_velocity
                    audio_ratio = audio_sigma_next / audio_sigma
                    current_audio = (
                        audio_ratio * current_audio + (1.0 - audio_ratio) * audio_denoised
                    )
        if not bool(torch.isfinite(current).all().item()):
            raise FloatingPointError("H3 inference generated non-finite latents")
        if not generate_audio:
            return current.contiguous(), None
        if not bool(torch.isfinite(current_audio).all().item()):
            raise FloatingPointError("H3 inference generated non-finite audio latents")
        audio_latents = (
            current_audio.reshape(1, 2, 263, 32).permute(0, 1, 3, 2).squeeze(0).contiguous()
        )
        return current.contiguous(), audio_latents


__all__ = ["SparkARStage0p5Core", "SparkARStage0p5Losses", "SparkARTorchLayout"]
