# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

from typing import Any

from .av_layout import (
    build_stage1_av_layout,
    build_stage1_av_row_time_pairs,
    build_stage1_av_row_timesteps,
    pack_audio,
    unpack_audio,
)
from .codec import H3_AUDIO_CONDITIONS
from .flow_matching_loss import h3_flow_matching_loss, sample_h3_noise_level
from .layout import patchify_video
from .sgf_attention_av import SparkARSGFAttentionAV
from .sgf_rollout_av import SparkARSGFInputsAV, av_rollout_forward, h3_sgf_rollout_av
from .stage0p5 import SparkARStage0p5Losses
from .stage1_segmented import SparkARStage1SegmentedCore, segment_cameras


class SparkARStage1SegmentedAVCore(SparkARStage1SegmentedCore):

    def __init__(
        self,
        *args: Any,
        audio_lag_latents: int | None = None,
        audio_window_rule: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.anyflow = self.objective == "anyflow_forward_map"
        from .anyflow_av_config import SparkARAnyFlowAVConfig

        self.anyflow_av = SparkARAnyFlowAVConfig.from_mapping(self.train.get("anyflow_av")) if self.anyflow else None
        self.cd = None
        self.cd_teacher = self.cd_target = self.finite_guard = None
        if self.objective == "causal_cd":
            self._init_causal_cd()
        self.training_step = 0
        self.audio_lag_latents = int(
            self.train["audio_lag_latents"] if audio_lag_latents is None else audio_lag_latents
        )
        self.audio_window_rule = str(
            self.train.get("audio_window_rule", "time_trim")
            if audio_window_rule is None
            else audio_window_rule
        )
        self.audio_loss_weight = float(self.train.get("audio_loss_weight", 0.0))

    latent_grid = (45, 48, 84)
    supports_eval_sampler = True
    supports_real_history = True

    def set_training_step(self, step: int) -> None:
        self.training_step = int(step)

    def _init_causal_cd(self) -> None:

        import torch

        from .causal_cd_config import SparkARCausalCDConfig
        from .sgf import h3_sgf_schedule
        from .torch_flow import make_shifted_schedule

        self.cd = SparkARCausalCDConfig.from_mapping(self.train.get("causal_cd"))
        n = self.cd.num_intervals
        grid_v = make_shifted_schedule(n + 1, shift=12.0).sigmas
        grid_a = make_shifted_schedule(n + 1, shift=3.0).sigmas
        sgf_v, sgf_a = h3_sgf_schedule()
        if not (torch.equal(grid_v[:: n // 4], sgf_v.sigmas) and torch.equal(grid_a[:: n // 4], sgf_a.sigmas)):
            raise ValueError("causal_cd grid does not contain the four SGF nodes bit for bit")
        self.cd_sigma_v = grid_v.to(self.device)
        self.cd_sigma_a = grid_a.to(self.device)

    @property
    def joint_anyflow(self) -> bool:
        return self.anyflow_av is not None and self.anyflow_av.coupling == "joint"

    def anyflow_mode(self) -> str:
        return self.anyflow_av.mode(self.training_step)

    @property
    def sample_solver(self) -> str:
        return "chunk_flowmap" if self.joint_anyflow else "self_forcing"

    def layout(self, tags: Any) -> Any:
        key = tuple(tags.detach().cpu().tolist())
        if key not in self._layouts:
            frames, height, width = self.latent_grid
            self._layouts[key] = build_stage1_av_layout(
                key, frames, height, width, audio_lag_latents=self.audio_lag_latents
            ).to(self.device)
            while len(self._layouts) > 4:
                self._layouts.pop(next(iter(self._layouts)))
        return self._layouts[key]

    def attention_inputs(
        self, layout: Any, views: Any, intrinsics: Any, frame_ids: Any, *, use_rola: bool = True
    ) -> dict:
        viewmats, camera_K = segment_cameras(layout, views, intrinsics, frame_ids)
        chunk_rows = 5 * int(layout.rows_per_video_frame)
        return {
            "sgf_attention": SparkARSGFAttentionAV(
                layout,
                viewmats,
                camera_K,
                "replay",
                num_chunks=int(layout.num_clean_video_rows) // chunk_rows,
                position_mode=self.position_mode,
                clean_history=self.clean_history,
                rola_checkpoint=bool(self.train.get("rola_chunk_checkpoint", False)),
                deterministic_attention=bool(self.train.get("deterministic_attention", False)),
                audio_window_rule=self.audio_window_rule,
                use_rola=use_rola,
            )
        }

    def _clean_audio(self, batch: Any, layout: Any, audio_condition: str) -> tuple[Any, Any]:
        import torch

        if audio_condition not in H3_AUDIO_CONDITIONS:
            raise ValueError(f"H3 audio_condition must be one of {H3_AUDIO_CONDITIONS}")
        latents = getattr(batch, "audio_latents", None)
        present = getattr(batch, "audio_present", None)
        if latents is not None and present is None:
            raise RuntimeError("H3 per-sample audio latents require audio_present")
        if latents is None or audio_condition == "silence":
            source, present = self.silence, False
        else:
            source = latents
        count = layout.num_audio_latents
        if source.shape[-1] < count:
            raise ValueError(f"H3 audio has {source.shape[-1]} latents, chunk-causal needs {count}")
        clean = source[..., :count].to(self.device, torch.float32, non_blocking=True).unsqueeze(0)
        flag = torch.tensor(1.0 if present else 0.0, device=self.device, dtype=torch.float32)
        return clean.contiguous(), flag

    def _draw_inputs(self, batch: Any, generator: Any, audio_condition: str) -> Any:

        import torch
        from types import SimpleNamespace

        clean = batch.target_latents.to(self.device, torch.float32).unsqueeze(0)
        anchor = batch.anchor_latents.to(self.device, torch.float32).unsqueeze(0)
        prompt = batch.prompt_embeds.to(self.device, torch.bfloat16).unsqueeze(0)
        tags = batch.text_token_tags.to(self.device, torch.long)
        self._broadcast_logical_sample(tags, clean, anchor, prompt)
        clean = clean[:, :, : self.latent_grid[0]].contiguous()
        layout = self.layout(tags)
        views, intrinsics, frame_ids = self._camera(batch, layout)
        audio_clean, present = self._clean_audio(batch, layout, audio_condition)
        self._broadcast_logical_sample(views, intrinsics, audio_clean, present)

        def noise_like(value: Any) -> Any:
            return torch.randn(
                value.shape, device=self.device, dtype=torch.float32, generator=generator
            )

        anchor_noise = noise_like(anchor)
        self._broadcast_logical_sample(anchor_noise)
        anchor_t = torch.tensor(0.999, device=self.device, dtype=anchor.dtype)
        anchor_rows = patchify_video(anchor_t * anchor + (1.0 - anchor_t) * anchor_noise)
        audio_noise = noise_like(audio_clean)
        audio_t = self.shifted_timestep(generator, shift=3.0, device=self.device)
        self._broadcast_logical_sample(audio_noise, audio_t)
        audio_noisy = audio_t * audio_clean + (1.0 - audio_t) * audio_noise
        noise = noise_like(clean)
        self._broadcast_logical_sample(noise)
        return SimpleNamespace(
            clean=clean,
            prompt=prompt,
            layout=layout,
            views=views,
            intrinsics=intrinsics,
            frame_ids=frame_ids,
            present=present,
            anchor_rows=anchor_rows,
            audio_clean=audio_clean,
            audio_noise=audio_noise,
            audio_t=audio_t,
            audio_noisy=audio_noisy,
            noise=noise,
        )

    def forward_losses(
        self,
        batch: Any,
        *,
        noise_seed: int | None,
        audio_loss_weight: float | None = None,
        audio_condition: str = "data",
        noise_level: float | None = None,
        cd_level: int | None = None,
    ) -> SparkARStage0p5Losses:

        import torch

        weight = self.audio_loss_weight if audio_loss_weight is None else float(audio_loss_weight)
        if weight < 0:
            raise ValueError("H3 audio_loss_weight must be non-negative")
        generator = (
            None
            if noise_seed is None
            else torch.Generator(device=self.device).manual_seed(int(noise_seed))
        )
        draw = self._draw_inputs(batch, generator, audio_condition)
        layout, views, intrinsics, frame_ids = draw.layout, draw.views, draw.intrinsics, draw.frame_ids
        clean, prompt, present = draw.clean, draw.prompt, draw.present
        anchor_rows, audio_clean, audio_noise = draw.anchor_rows, draw.audio_clean, draw.audio_noise
        audio_t, audio_noisy, noise = draw.audio_t, draw.audio_noisy, draw.noise
        if self.cd is not None and noise_level is None:
            return self._causal_cd_losses(
                draw, generator=generator, audio_loss_weight=weight, level=cd_level
            )
        if self.anyflow and noise_level is None and self.anyflow_mode() == "joint":
            return self._anyflow_joint_losses(
                layout,
                anchor_rows,
                patchify_video(clean),
                patchify_video(noise),
                audio_clean,
                audio_noise,
                present,
                prompt,
                views,
                intrinsics,
                frame_ids,
                generator=generator,
                audio_loss_weight=weight,
            )
        if self.anyflow and noise_level is None:
            return self._anyflow_losses(
                layout,
                anchor_rows,
                patchify_video(clean),
                patchify_video(noise),
                audio_clean,
                audio_noise,
                audio_noisy,
                audio_t,
                present,
                prompt,
                views,
                intrinsics,
                frame_ids,
                generator=generator,
                audio_loss_weight=weight,
            )
        fixed_level = noise_level is not None
        if noise_level is None:
            noise_level = sample_h3_noise_level(
                self.flow_matching, generator=generator, device=self.device
            )
        else:
            if self.joint_anyflow:
                from .anyflow_av_config import paired_audio_sigma

                audio_t = torch.full_like(audio_t, 1.0 - paired_audio_sigma(float(noise_level)))
                audio_noisy = audio_t * audio_clean + (1.0 - audio_t) * audio_noise
            noise_level = torch.tensor([float(noise_level)], device=self.device)
        self._broadcast_logical_sample(noise_level)
        if self.cd is not None or (not self.anyflow and self.flow_matching.audio_coupling == "paired"):
            from .anyflow_av_config import H3_AUDIO_SHIFT, H3_VIDEO_SHIFT

            sigma_v = noise_level.float().reshape(-1)
            progress = sigma_v / (H3_VIDEO_SHIFT - (H3_VIDEO_SHIFT - 1.0) * sigma_v)
            sigma_a = H3_AUDIO_SHIFT * progress / (1.0 + (H3_AUDIO_SHIFT - 1.0) * progress)
            audio_t = (1.0 - sigma_a).reshape(audio_t.shape).to(audio_t.dtype)
            audio_noisy = audio_t * audio_clean + (1.0 - audio_t) * audio_noise
        video_t = 1.0 - noise_level
        clean_rows, noise_rows = patchify_video(clean), patchify_video(noise)
        noisy = video_t * clean_rows + noise_level * noise_rows

        video_velocity, audio_velocity = self.replay_forward(
            layout,
            anchor_rows,
            clean_rows,
            noisy,
            audio_clean,
            audio_noisy,
            video_t,
            audio_t,
            prompt,
            views,
            intrinsics,
            frame_ids,
        )
        weighting = "none" if self.anyflow or self.cd is not None else self.flow_matching.weighting
        video_loss = h3_flow_matching_loss(
            video_velocity,
            clean_rows,
            noise_rows,
            noise_level,
            weighting=weighting,
        )
        raw_mse = None
        if fixed_level:
            video_square = (video_velocity.float() - (clean_rows.float() - noise_rows.float())).square()
            chunk_rows = 5 * int(layout.rows_per_video_frame)
            blocks = video_square.reshape(video_square.shape[0], -1, chunk_rows * video_square.shape[-1])
            audio_square = (audio_velocity.float() - (audio_clean.float() - audio_noise.float())).square()
            raw_mse = {
                "video": video_square.mean().detach(),
                "video_blocks": blocks.mean(dim=(0, 2)).detach(),
                "audio": audio_square.mean().detach(),
                "audio_sigma": (1.0 - audio_t).reshape(-1)[0].detach(),
                "audio_present": bool(present.item()),
            }
        if weight == 0:
            return SparkARStage0p5Losses(total=video_loss, video=video_loss, audio=None, raw_mse=raw_mse)
        audio_loss = (
            h3_flow_matching_loss(
                audio_velocity,
                audio_clean,
                audio_noise,
                (1.0 - audio_t).reshape(1),
                weighting=weighting,
            )
            * present
        )
        return SparkARStage0p5Losses(
            total=video_loss + weight * audio_loss,
            video=video_loss,
            audio=audio_loss,
            audio_present=bool(present.item()),
            raw_mse=raw_mse,
        )


    def _cd_check(self, *values: Any, label: str) -> None:
        from .torch_flow import check_finite

        check_finite(*values, label=label, guard=self.finite_guard)

    def cd_forward(self, draw: Any, video: Any, audio: Any, sigma_v: Any, sigma_a: Any, **options: Any) -> tuple[Any, Any]:

        video_velocity, audio_velocity = self.replay_forward(
            draw.layout,
            draw.anchor_rows,
            patchify_video(draw.clean),
            video,
            draw.audio_clean,
            audio,
            1.0 - sigma_v,
            1.0 - sigma_a,
            draw.prompt,
            draw.views,
            draw.intrinsics,
            draw.frame_ids,
            **options,
        )
        return video_velocity.float(), audio_velocity.float()

    def cd_levels(self, level: Any) -> tuple[Any, Any, Any, Any]:

        return (
            self.cd_sigma_v[level],
            self.cd_sigma_v[level + 1],
            self.cd_sigma_a[level],
            self.cd_sigma_a[level + 1],
        )

    def cd_teacher_step(self, draw: Any, video: Any, audio: Any, level: Any) -> tuple[Any, Any]:

        sv, sv2, sa, sa2 = self.cd_levels(level)
        tv, ta = self.cd_forward(draw, video, audio, sv, sa, use_rola=False)
        return video + (sv - sv2) * tv, audio + (sa - sa2) * ta

    def _causal_cd_losses(
        self, draw: Any, *, generator: Any, audio_loss_weight: float, level: int | None = None
    ) -> SparkARStage0p5Losses:

        import torch

        from .weight_swap import assert_no_weight_swap_active

        clean_rows, noise_rows = patchify_video(draw.clean), patchify_video(draw.noise)
        audio_clean, audio_noise, present = draw.audio_clean, draw.audio_noise, draw.present
        if level is None:
            n = torch.randint(0, self.cd.level_count(), (1,), generator=generator, device=self.device)
        else:
            n = torch.tensor([int(level)], dtype=torch.int64, device=self.device)
        self._broadcast_logical_sample(n)
        sv, sv2, sa, sa2 = self.cd_levels(n)
        a_v = (1.0 - sv) * clean_rows + sv * noise_rows
        a_a = (1.0 - sa) * audio_clean + sa * audio_noise
        assert_no_weight_swap_active("the causal_cd teacher forward")
        with torch.no_grad():
            with self.cd_teacher.active():
                b_v, b_a = self.cd_teacher_step(draw, a_v, a_a, n)
            self._broadcast_logical_sample(b_v, b_a)
            self._cd_check(b_v, b_a, label="H3 CD teacher Euler")
            if self.cd.target == "ema":
                with self.cd_target():
                    ev, ea = self.cd_forward(draw, b_v, b_a, sv2, sa2)
            else:
                ev, ea = self.cd_forward(draw, b_v, b_a, sv2, sa2)
            target_v = torch.where(sv2 > 0, b_v + sv2 * ev, b_v)
            target_a = torch.where(sa2 > 0, b_a + sa2 * ea, b_a)
            del ev, ea
            self._cd_check(target_v, target_a, label="H3 CD target")
        assert_no_weight_swap_active("the causal_cd student forward")
        velocity_v, velocity_a = self.cd_forward(draw, a_v, a_a, sv, sa)
        x0_v, x0_a = a_v + sv * velocity_v, a_a + sa * velocity_a
        video = (x0_v - target_v).square().flatten(1).mean(1).mean()
        audio = (x0_a - target_a).square().flatten(1).mean(1).mean() * present
        if self.cd.loss_space == "velocity_trigflow":
            video = video * (sv.square() + (1.0 - sv).square()).mean() / sv.square().mean()
            audio = audio * (sa.square() + (1.0 - sa).square()).mean() / sa.square().mean()
        total = video + audio_loss_weight * audio
        self._cd_check(total, video, audio, label="H3 CD loss")
        diagnostics = {
            "cd_level": int(n.item()),
            "cd_video": float(video.detach()),
            "cd_audio": float(audio.detach()),
            "cd_dsigma_v": float((sv - sv2).item()),
            "cd_dsigma_a": float((sa - sa2).item()),
            "audio_present": bool(present.item()),
        }
        return SparkARStage0p5Losses(
            total=total,
            video=video,
            audio=None if audio_loss_weight == 0 else audio,
            audio_present=bool(present.item()),
            diagnostics=diagnostics,
        )


    def cd_case(self, batch: Any, *, noise_seed: int, audio_condition: str = "data") -> Any:

        import torch

        generator = torch.Generator(device=self.device).manual_seed(int(noise_seed))
        return self._draw_inputs(batch, generator, audio_condition)

    def cd_reference(self, draw: Any, node_levels: Any) -> dict:

        import torch

        n_total = self.cd.num_intervals
        video, audio = patchify_video(draw.noise), draw.audio_noise
        states = {}
        with torch.no_grad(), self.cd_teacher.active():
            for n in range(n_total):
                if n in node_levels:
                    states[n] = (video.cpu(), audio.cpu())
                video, audio = self.cd_teacher_step(
                    draw, video, audio, torch.tensor([n], dtype=torch.int64, device=self.device)
                )
        states[n_total] = (video.cpu(), audio.cpu())
        return states

    def cd_node_errors(self, draw: Any, states: dict, node_levels: Any) -> dict:

        import torch

        end_v, end_a = (value.to(self.device) for value in states[self.cd.num_intervals])
        errors = {}
        with torch.no_grad():
            for n in node_levels:
                video, audio = (value.to(self.device) for value in states[n])
                level = torch.tensor([n], dtype=torch.int64, device=self.device)
                sv, _, sa, _ = self.cd_levels(level)
                velocity_v, velocity_a = self.cd_forward(draw, video, audio, sv, sa)
                errors[n] = (
                    (video + sv * velocity_v - end_v).square().mean(),
                    (audio + sa * velocity_a - end_a).square().mean() * draw.present,
                )
        return errors

    def cd_consistency_pairs(self, draw: Any, pair_levels: Any) -> dict:

        import torch

        clean_rows, noise_rows = patchify_video(draw.clean), patchify_video(draw.noise)
        pairs = {}
        with torch.no_grad(), self.cd_teacher.active():
            for n in pair_levels:
                level = torch.tensor([n], dtype=torch.int64, device=self.device)
                sv, _, sa, _ = self.cd_levels(level)
                a_v = (1.0 - sv) * clean_rows + sv * noise_rows
                a_a = (1.0 - sa) * draw.audio_clean + sa * draw.audio_noise
                pairs[n] = (a_v, a_a, *self.cd_teacher_step(draw, a_v, a_a, level))
        return pairs

    def cd_self_consistency(self, draw: Any, pairs: dict) -> dict:

        import torch

        out = {}
        with torch.no_grad():
            for n, (a_v, a_a, b_v, b_a) in pairs.items():
                level = torch.tensor([n], dtype=torch.int64, device=self.device)
                sv, sv2, sa, sa2 = self.cd_levels(level)
                velocity_v, velocity_a = self.cd_forward(draw, a_v, a_a, sv, sa)
                first_v, first_a = a_v + sv * velocity_v, a_a + sa * velocity_a
                if float(sv2) > 0:
                    velocity_v, velocity_a = self.cd_forward(draw, b_v, b_a, sv2, sa2)
                    second_v, second_a = b_v + sv2 * velocity_v, b_a + sa2 * velocity_a
                else:
                    second_v, second_a = b_v, b_a
                out[n] = (
                    (first_v - second_v).square().mean(),
                    (first_a - second_a).square().mean() * draw.present,
                    float(sv - sv2),
                    float(sa - sa2),
                )
        return out

    def _anyflow_losses(
        self,
        layout: Any,
        anchor_rows: Any,
        clean_rows: Any,
        noise_rows: Any,
        audio_clean: Any,
        audio_noise: Any,
        audio_noisy: Any,
        audio_t: Any,
        present: Any,
        prompt: Any,
        views: Any,
        intrinsics: Any,
        frame_ids: Any,
        *,
        generator: Any,
        audio_loss_weight: float,
    ) -> SparkARStage0p5Losses:

        from sparkstreamer.training.anyflow import apply_timestep_shift, sample_anyflow_time_pairs

        from .anyflow_loss import h3_anyflow_v15_loss
        from .distributed import get_dp_group, get_dp_rank, get_dp_world_size

        pairs = sample_anyflow_time_pairs(
            1,
            logical_dp_rank=get_dp_rank(),
            logical_dp_world_size=get_dp_world_size(),
            diffusion_ratio=float(self.train["diffusion_ratio"]),
            consistency_ratio=float(self.train["consistency_ratio"]),
            generator=generator,
            device=self.device,
        )
        self._broadcast_logical_sample(*pairs)
        audio_out: dict[str, Any] = {}

        def velocity(noisy: Any, video_t: Any, video_r: Any) -> Any:
            video, audio = self.replay_forward(
                layout,
                anchor_rows,
                clean_rows,
                noisy,
                audio_clean,
                audio_noisy,
                video_t,
                audio_t,
                prompt,
                views,
                intrinsics,
                frame_ids,
                video_r=video_r,
            )
            audio_out["velocity"] = audio
            return video

        video_loss = h3_anyflow_v15_loss(
            velocity,
            clean_rows,
            noise_rows,
            apply_timestep_shift(pairs.t, 12.0),
            apply_timestep_shift(pairs.r, 12.0),
            pairs.is_diffusion,
            epsilon=float(self.train["finite_difference_epsilon"]),
            shift=12.0,
            process_group=get_dp_group(),
        )
        if audio_loss_weight == 0:
            return SparkARStage0p5Losses(total=video_loss, video=video_loss, audio=None)
        audio_loss = (
            h3_flow_matching_loss(
                audio_out["velocity"],
                audio_clean,
                audio_noise,
                (1.0 - audio_t).reshape(1),
                weighting="none",
            )
            * present
        )
        return SparkARStage0p5Losses(
            total=video_loss + audio_loss_weight * audio_loss,
            video=video_loss,
            audio=audio_loss,
            audio_present=bool(present.item()),
        )

    def _anyflow_joint_losses(
        self,
        layout: Any,
        anchor_rows: Any,
        clean_rows: Any,
        noise_rows: Any,
        audio_clean: Any,
        audio_noise: Any,
        present: Any,
        prompt: Any,
        views: Any,
        intrinsics: Any,
        frame_ids: Any,
        *,
        generator: Any,
        audio_loss_weight: float,
    ) -> SparkARStage0p5Losses:

        from sparkstreamer.training.anyflow import sample_anyflow_time_pairs

        from .anyflow_loss import h3_anyflow_v15_av_loss
        from .distributed import get_dp_group, get_dp_rank, get_dp_world_size

        pairs = sample_anyflow_time_pairs(
            1,
            logical_dp_rank=get_dp_rank(),
            logical_dp_world_size=get_dp_world_size(),
            diffusion_ratio=float(self.train["diffusion_ratio"]),
            consistency_ratio=float(self.train["consistency_ratio"]),
            generator=generator,
            device=self.device,
        )
        self._broadcast_logical_sample(*pairs)

        def velocity(video: Any, audio: Any, video_t: Any, video_r: Any, audio_t: Any, audio_r: Any) -> Any:
            return self.replay_forward(
                layout,
                anchor_rows,
                clean_rows,
                video,
                audio_clean,
                audio,
                video_t,
                audio_t,
                prompt,
                views,
                intrinsics,
                frame_ids,
                video_r=video_r,
                audio_r=audio_r,
            )

        terms = h3_anyflow_v15_av_loss(
            velocity,
            clean_rows,
            noise_rows,
            audio_clean,
            audio_noise,
            pairs.t,
            pairs.r,
            pairs.is_diffusion,
            present.reshape(1) > 0,
            epsilon=float(self.train["finite_difference_epsilon"]),
            process_group=get_dp_group(),
        )
        diagnostics = {
            "sample_type": int(pairs.sample_type.reshape(-1)[0].item()),
            "video_residual": float(terms.video_residual.reshape(-1)[0].item()),
            "audio_residual": float(terms.audio_residual.reshape(-1)[0].item()),
            "audio_present": bool(present.item()),
        }
        if audio_loss_weight == 0:
            return SparkARStage0p5Losses(total=terms.video, video=terms.video, audio=None, diagnostics=diagnostics)
        return SparkARStage0p5Losses(
            total=terms.video + audio_loss_weight * terms.audio,
            video=terms.video,
            audio=terms.audio,
            audio_present=bool(present.item()),
            diagnostics=diagnostics,
        )

    def replay_forward(
        self,
        layout: Any,
        anchor_rows: Any,
        clean_rows: Any,
        noisy_rows: Any,
        audio_clean: Any,
        audio_noisy: Any,
        video_t: Any,
        audio_t: Any,
        prompt: Any,
        views: Any,
        intrinsics: Any,
        frame_ids: Any,
        *,
        video_r: Any = None,
        audio_r: Any = None,
        use_rola: bool = True,
    ) -> tuple[Any, Any]:

        import torch

        if self.anyflow:
            times, targets, indices = build_stage1_av_row_time_pairs(
                layout,
                video_t,
                video_t if video_r is None else video_r,
                audio_t,
                audio_r_timestep=audio_r,
                keyframe_timestep=0.999,
                device=self.device,
            )
            anyflow = {"r_timestep": targets}
        elif video_r is not None or audio_r is not None:
            raise ValueError("video_r / audio_r require the anyflow_forward_map objective")
        else:
            times, indices = build_stage1_av_row_timesteps(
                layout, video_t, audio_t, keyframe_timestep=0.999, device=self.device
            )
            anyflow = {}
        prediction, audio_prediction = self.model(
            hidden_states=torch.cat((anchor_rows, clean_rows, noisy_rows), dim=1),
            audio_hidden_states=torch.cat(
                (pack_audio(audio_clean, layout), pack_audio(audio_noisy, layout)), dim=1
            ),
            encoder_hidden_states=prompt,
            timestep=times,
            **anyflow,
            timestep_indices=indices,
            fused_prope=True,
            packed_sequence_parallel=self._sp_enabled(),
            **self.attention_inputs(layout, views, intrinsics, frame_ids, use_rola=use_rola),
            return_dict=False,
            **layout.transformer_kwargs(),
        )
        return (
            prediction[:, layout.noisy_video_output_slice],
            unpack_audio(audio_prediction[:, layout.noisy_audio_output_slice], layout),
        )

    def _chunk_layout(self, tags: Any, audio_latents: int) -> Any:

        from .layout import build_stage0p5_layout

        key = ("rollout", tuple(tags.detach().cpu().tolist()), int(audio_latents))
        if key not in self._layouts:
            _, height, width = self.latent_grid
            self._layouts[key] = build_stage0p5_layout(
                key[1], 5, height, width, int(audio_latents)
            ).to(self.device)
        return self._layouts[key]

    def rollout_forward(
        self,
        plan: Any,
        inputs: Any,
        chunk: int,
        video: Any,
        audio: Any,
        video_t: Any,
        audio_t: Any,
        cache: Any,
        *,
        commit: bool = False,
    ) -> tuple[Any, Any]:
        return av_rollout_forward(
            self._sampling_model(),
            self._av_inputs(plan, inputs),
            chunk,
            video,
            audio,
            video_t,
            audio_t,
            cache,
            commit=commit,
        )

    def _sampling_model(self) -> Any:

        model = self.model
        if not self.anyflow:
            return model

        def instantaneous(**kwargs: Any) -> Any:
            return model(r_timestep=kwargs["timestep"], **kwargs)

        return instantaneous

    def _av_inputs(self, plan: Any, inputs: Any) -> SparkARSGFInputsAV:
        _, height, width = self.latent_grid
        return SparkARSGFInputsAV(
            prompt=inputs.prompt,
            text_tags=inputs.tags,
            anchor_rows=inputs.anchor_rows,
            camera_viewmats=inputs.views,
            camera_K=inputs.intrinsics,
            latent_height=height,
            latent_width=width,
            plan=plan,
            sp_enabled=self._sp_enabled(),
            deterministic_attention=bool(self.train.get("deterministic_attention", False)),
            audio_window_rule=self.audio_window_rule,
        )

    def forward_loss(
        self, batch: Any, *, noise_seed: int | None, noise_level: float | None = None
    ) -> Any:

        return self.forward_losses(
            batch, noise_seed=noise_seed, audio_loss_weight=0.0, noise_level=noise_level
        ).video

    def generate(
        self,
        batch: Any,
        *,
        noise_seed: int,
        num_inference_steps: int,
        sampler: Any = None,
        history: str = "self",
        **_: Any,
    ) -> Any:

        import torch

        from types import SimpleNamespace

        from .eval_sampler import SparkARChunkFlowMap, resolve_history
        from .torch_flow import scale_noise

        if sampler is None and self.joint_anyflow:
            sampler = SparkARChunkFlowMap(int(num_inference_steps))
        if isinstance(sampler, SparkARChunkFlowMap) and not self.anyflow:
            raise ValueError("chunk_flowmap sampling needs an AnyFlow model (train.objective: anyflow_forward_map)")
        if sampler is not None:
            if num_inference_steps != sampler.num_steps:
                raise ValueError("Stage1-AV eval sampler: num_inference_steps differs from the sampler's")
        elif num_inference_steps != 4:
            raise ValueError("Stage1-R-AV sampling requires four denoiser evaluations")
        generator = torch.Generator(device=self.device).manual_seed(int(noise_seed))
        views = getattr(batch, "rollout_camera_viewmats", None)
        intrinsics = getattr(batch, "rollout_camera_K", None)
        if views is None or intrinsics is None:
            views, intrinsics = batch.camera_viewmats, batch.camera_K
        views = views[:47].unsqueeze(0).to(self.device, torch.float32)
        intrinsics = intrinsics[:47].unsqueeze(0).to(self.device, torch.float32)
        if views.shape[1] != 47:
            raise ValueError("Stage1-R-AV sampling needs the 47 source latent cameras")
        views = torch.cat((views[:, :1], views, views[:, -1:].expand(-1, 3, -1, -1)), 1)
        intrinsics = torch.cat((intrinsics[:, :1], intrinsics, intrinsics[:, -1:].expand(-1, 3, -1, -1)), 1)
        prompt = batch.prompt_embeds.unsqueeze(0).to(self.device, torch.bfloat16)
        tags = batch.text_token_tags.to(self.device, torch.long)
        anchor = batch.anchor_latents.unsqueeze(0).to(self.device, torch.float32)
        self._broadcast_logical_sample(prompt, tags, anchor, views, intrinsics)
        _, height, width = self.latent_grid
        plan = self._rollout_plan(tags, height, width)

        def noise(shape: Any) -> Any:
            value = torch.randn(shape, device=self.device, dtype=torch.float32, generator=generator)
            self._broadcast_logical_sample(value)
            return value

        anchor = scale_noise(anchor, noise(anchor.shape), 0.999)
        audio_noise = noise((1, 2, 32, plan.num_audio_latents))
        video_noise = noise((1, 24, 50, height, width))
        inputs = self._av_inputs(
            plan,
            SimpleNamespace(prompt=prompt, tags=tags, anchor_rows=patchify_video(anchor), views=views, intrinsics=intrinsics),
        )
        history_video, history_audio = resolve_history(
            history, batch, device=self.device, broadcast=self._broadcast_logical_sample
        )
        if isinstance(sampler, SparkARChunkFlowMap):
            from .eval_sampler import h3_chunk_flowmap_rollout_av

            video, audio = h3_chunk_flowmap_rollout_av(
                student=self.model,
                inputs=inputs,
                video_noise=video_noise,
                audio_noise=audio_noise,
                sampler=sampler,
                history_video=history_video,
                history_audio=history_audio,
            )
            return video[:, :, :47], audio[0, ..., :263]
        if sampler is not None:
            from .eval_sampler import h3_chunk_euler_rollout_av

            video, audio = h3_chunk_euler_rollout_av(
                student=self._sampling_model(),
                inputs=inputs,
                video_noise=video_noise,
                audio_noise=audio_noise,
                sampler=sampler,
                history_video=history_video,
                history_audio=history_audio,
            )
            return video[:, :, :47], audio[0, ..., :263]
        rollout = h3_sgf_rollout_av(
            student=self._sampling_model(),
            inputs=inputs,
            video_noise=video_noise,
            audio_noise=audio_noise,
            exit_index=3,
            generator=generator,
            history_video=history_video,
            history_audio=history_audio,
        )
        return rollout.cache_target[:, :, :47], rollout.audio_target[0, ..., :263]

    def _rollout_plan(self, tags: Any, height: int, width: int) -> Any:
        key = ("plan", tuple(tags.detach().cpu().tolist()), height, width)
        if key not in self._layouts:
            self._layouts[key] = build_stage1_av_layout(
                key[1], 50, height, width, audio_lag_latents=self.audio_lag_latents
            ).to(self.device)
        return self._layouts[key]

    def generate_joint(self, *args: Any, **kwargs: Any) -> Any:
        return self.generate(*args, **kwargs)


__all__ = ["SparkARStage1SegmentedAVCore"]
