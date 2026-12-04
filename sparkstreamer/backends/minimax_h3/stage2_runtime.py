# Copyright 2026 SolarWM Contributors.
# Copyright (c) 2026 Alibaba Group Holding Limited. (modifications)
# SPDX-License-Identifier: Apache-2.0
# Modified from SolarWM: https://github.com/Junchao-cs/SolarWM (ce1da4e7705391eda8eeda6016c0fd3f614b975e).


from __future__ import annotations

import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from sparkstreamer.training import JsonlEventSink, StepPolicy
from sparkstreamer.training.sgf import compute_sgf_kl_gradient, sgf_student_loss, should_update_student

from .audio_dmd import audio_dmd_config, checkpoint_hears_audio, pack_score_audio
from .crossdistill_config import crossdistill_config
from .distributed import get_sp_size, sync_lora_gradients
from .runtime import SparkARTrainingRuntime, _base_model_load_receipt
from .sgf import h3_sgf_critic_loss
from .sgf_rollout import h3_sgf_replay
from .stage2 import SparkARSGFCore
from .torch_flow import predict_clean_sample


class SparkARSGFTrainingRuntime(SparkARTrainingRuntime):
    def __init__(self, config: Any) -> None:
        self.crossdistill = crossdistill_config(config["train"])
        self.audio_dmd = audio_dmd_config(config["train"])
        super().__init__(config, defer_resume=True)
        self.initialization = {"student": self._weights_id}
        from .length_extrapolation import length_extrapolation_config

        self.length_extrap = length_extrapolation_config(self.train_cfg)
        self._extrap_draws: dict[str, tuple[int, int]] = {}
        if self.length_extrap is not None and (self.audio_dmd is None or not hasattr(self.core, "replay_av")):
            raise ValueError(
                "train.length_extrapolation requires train.audio_layout: chunk_causal with train.audio_dmd"
            )
        torch = self.torch
        cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state(self.device)
        self.pcm_teacher = self.pcm_shared = None
        try:
            if self.audio_dmd is not None and self.audio_dmd.require_audio_teacher:
                for role in ("teacher", "critic"):
                    path = self.checkpoint_cfg["initialization"][role]["path"]
                    if not checkpoint_hears_audio(path):
                        raise ValueError(
                            f"train.audio_dmd: checkpoint.initialization.{role} is not an audio-trained "
                            f"Stage0.5 (h3.158f.av1, audio_loss_weight > 0, audio_condition=data): {path}"
                        )
            self.teacher, _ = self._build_score_role("teacher", trainable=False)
            critic, critic_lora = self._build_score_role("critic", trainable=True)
            if self.crossdistill is not None:
                if self.train_cfg["fsdp"].get("pcm_teacher_placement", "separate") == "shared_base":
                    from .crossdistill import SparkARSharedBasePCMTeacher

                    self.pcm_shared = SparkARSharedBasePCMTeacher(
                        self.lora, self.checkpoint_cfg["initialization"]["pcm_teacher"]
                    )
                    self.initialization["pcm_teacher"] = f"{self.pcm_shared.identity}:shared_base"
                    if self.is_main:
                        print(f"[h3-sgf-init] pcm_teacher={self.initialization['pcm_teacher']}", flush=True)
                else:
                    self.pcm_teacher, _ = self._build_score_role("pcm_teacher", trainable=False)
        finally:
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(cuda_rng, self.device)
        from .optimizer import FP32MasterAdamW

        cfg = self.train_cfg["critic_optimizer"]
        optimizer = FP32MasterAdamW(
            critic_lora.parameters,
            lr=float(cfg["learning_rate"]),
            betas=tuple(cfg["betas"]),
            eps=float(cfg["epsilon"]),
            weight_decay=float(cfg["weight_decay"]),
            state_device=(
                "cpu"
                if self.cpu_state_profile or cfg.get("state_device") == "cpu"
                else None
            ),
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        self.extra_roles["critic"] = {
            "model": critic,
            "lora": critic_lora,
            "optimizer": optimizer,
            "scheduler": scheduler,
        }
        self.model.eval()
        from .weights import H3_INITIALIZATION_IDENTITY_VERSION

        self.contract = replace(
            self.contract,
            extras={
                **self.contract.extras,
                "initialization_identity_version": H3_INITIALIZATION_IDENTITY_VERSION,
                "initialization": dict(self.initialization),
            },
        )
        resume = str(self.checkpoint_cfg.get("resume_from") or "")
        if resume:
            self.load_checkpoint(resume)
        self._check_ema_boundary()

    def _make_core(self) -> SparkARSGFCore:
        from .stage2_av import make_sgf_core

        core = make_sgf_core(self.model, self.silence, self.device, self.train_cfg)
        core.rola_checkpoint = bool(self.train_cfg.get("rola_chunk_checkpoint", False))
        core.deterministic_attention = bool(self.train_cfg.get("deterministic_attention", False))
        if self.crossdistill is not None:
            core.relay_steps = self.crossdistill.crossing_step
            core.min_exit_index = self.crossdistill.crossing_step
        return core

    def _build_score_role(self, role: str, *, trainable: bool) -> tuple[Any, Any]:
        from .fsdp import wrap_h3_fsdp
        from .lora import inject_h3_lora
        from .optional import load_transformer
        from .weights import load_initial_weights

        seed = 0x48330000 + int(self.config["data"]["seed"])
        self.torch.manual_seed(seed)
        self.torch.cuda.manual_seed_all(seed)
        fsdp = self.train_cfg["fsdp"]
        modules = load_transformer(
            self.model_cfg,
            device=self.torch.device("cpu") if self.cpu_state_profile else self.device,
        )
        modules.transformer.requires_grad_(False)
        model, lora = inject_h3_lora(
            modules.transformer,
            self.model_cfg["adapter"],
            base_identity=_base_model_load_receipt(self.model_cfg, modules.transformer),
        )
        model = wrap_h3_fsdp(
            model,
            local_rank=self.topology.local_rank,
            transformer_block_cls=modules.transformer_block_cls,
            fp32_units=modules.fp32_fsdp_units,
            ignored_parameters=lora.parameters,
            activation_checkpointing=trainable,
            frozen_base_shard_size=int(fsdp["frozen_base_shard_size"]),
            cpu_offload=role in fsdp.get("cpu_offload_roles", ()),
            prefetch=not self.cpu_state_profile,
        )
        identity = load_initial_weights(self.checkpoint_cfg["initialization"][role], lora)
        self.initialization[role] = identity
        if self.is_main:
            print(f"[h3-sgf-init] {role}={identity}", flush=True)
        if not trainable:
            model.requires_grad_(False)
            if role in fsdp.get("cpu_offload_roles", ()):
                from .fsdp import drop_frozen_offload_gradients

                drop_frozen_offload_gradients(model, self.device)
        return model.eval(), lora

    def _check_ema_boundary(self) -> None:
        expected = self.student_step >= int(self.checkpoint_cfg["ema"]["start_step"])
        if expected != (self.ema is not None):
            raise ValueError("H3 SGF EMA presence differs from the saved student-update boundary")

    def save_checkpoint(self, step: int) -> str:
        self.torch.cuda.synchronize(self.device)
        self.torch.cuda.empty_cache()
        return super().save_checkpoint(step)

    def _student_ema_update(self) -> None:
        from .ema import SparkARShardedEMA

        cfg = self.checkpoint_cfg["ema"]
        if self.ema is None and self.student_step >= int(cfg["start_step"]):
            self.ema = SparkARShardedEMA(
                self.model, decay=float(cfg["decay"]), device=cfg.get("device", self.device)
            )
            if self.is_main:
                print(f"[h3-sgf-ema] created student_step={self.student_step}", flush=True)
        if self.ema is not None:
            self.ema.update(self.model)

    def _finish_update(
        self, model: Any, lora: Any, optimizer: Any, scheduler: Any, gradient_clip: float
    ) -> float:
        sync_lora_gradients(lora.parameters)
        diagnostics = self.diagnostics if lora is self.lora else None
        if diagnostics is not None:
            diagnostics.record_gradients(lora.parameter_by_key, model.parameters())
        finite, norm = self._finite_clip_norm(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            gradient_clip,
        )
        if not finite:
            raise FloatingPointError(f"non-finite H3 SGF gradient norm={norm}")
        if diagnostics is not None:
            diagnostics.before_update(self.student_step + 1, lora.parameter_by_key, model.parameters(), optimizer)
        optimizer.step()
        if diagnostics is not None:
            diagnostics.after_update(lora.parameter_by_key, model.parameters(), optimizer)
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        return norm

    def _phase(self, name: str) -> None:
        if self.is_main:
            print(
                f"[h3-sgf-phase] outer_step={self.global_step + 1} {name} "
                f"elapsed_s={time.monotonic() - self._step_started:.1f}",
                flush=True,
            )

    def _extrap_long_inputs(self, inputs: Any, *, role: str) -> Any:
        if self.length_extrap is None:
            return None
        from .length_extrapolation import prepare_long_inputs

        step = int(self.global_step)
        last_step, count = self._extrap_draws.get(role, (step, 0))
        ordinal = count if last_step == step else 0
        self._extrap_draws[role] = (step, ordinal + 1)
        num_latents = self.length_extrap.draw(role=role, step=step, ordinal=ordinal)
        return prepare_long_inputs(self.core, inputs, num_latents)

    def _rollout(self, inputs: Any) -> Any:
        return self.core.rollout(
            inputs,
            progress=lambda chunk: self._phase(f"rollout_chunk={chunk}/10"),
            finite_guard=self._check_finite,
        )

    def _student_microbatch(self, accumulation: int, tag: str) -> dict[str, float]:
        torch, core = self.torch, self.core
        critic = self.extra_roles["critic"]
        cd = self.crossdistill
        result: dict[str, float] = {}
        self._phase(f"student_rollout{tag}")
        inputs = core.prepare_inputs(self._next_batch_collective())
        long_inputs = self._extrap_long_inputs(inputs, role="student")
        if long_inputs is None:
            rollout = self._rollout(inputs)
        else:
            from .length_extrapolation import long_rollout_av

            rollout = long_rollout_av(
                core,
                long_inputs,
                long_inputs.num_chunks * 5,
                progress=lambda chunk: self._phase(f"rollout_chunk={chunk}/{long_inputs.num_chunks}"),
                finite_guard=self._check_finite,
            )
        audio_core = hasattr(core, "replay_av")
        if cd is not None and cd.pcm_weight > 0:
            from .crossdistill import h3_pcm_loss

            self._phase(f"student_pcm{tag}")
            shared = self.pcm_shared
            pcm_rollout = rollout
            if long_inputs is not None:
                from .length_extrapolation import pcm_rollout_slice

                pcm_rollout = pcm_rollout_slice(rollout, lag_latents=core.lag_latents)
            pcm = (core.pcm_loss if audio_core else h3_pcm_loss)(
                student=self.model,
                teacher=self.model if shared is not None else self.pcm_teacher,
                inputs=inputs,
                rollout=pcm_rollout,
                config=cd,
                video_shift=float(self.train_cfg["video_timestep_shift"]),
                teacher_scope=None if shared is None else shared.active,
                teacher_use_rola=shared is None,
                finite_guard=self._check_finite,
            )
            self._check_finite(
                pcm.loss, *((pcm.audio_loss,) if audio_core else ()), label="H3 SGF PCM component"
            )
            pcm_total = pcm.loss
            if audio_core:
                pcm_total = pcm_total + float(self.train_cfg.get("audio_pcm_weight", 1.0)) * pcm.audio_loss
                result["loss_pcm_audio"] = float(pcm.audio_loss.detach())
            weighted_pcm = cd.pcm_weight * pcm_total
            scaled_pcm = weighted_pcm / (accumulation * get_sp_size())
            self._check_finite(pcm_total, weighted_pcm, scaled_pcm, label="H3 SGF PCM total/scaled loss")
            scaled_pcm.backward()
            result["loss_pcm"] = float(pcm.loss.detach())
            result.update({f"loss_pcm_chunk{index}": value for index, value in enumerate(pcm.per_chunk)})
            del pcm
        self._phase(f"student_replay{tag}")
        audio_x0 = audio_output = None
        if audio_core:
            if long_inputs is None:
                output, audio_x0 = core.replay_av(self.model, inputs, rollout)
                output = output[:, :, :47]
            else:
                from .length_extrapolation import long_replay_av

                long_output, audio_x0 = long_replay_av(self.model, long_inputs, rollout)
                output = long_output[:, :, : long_output.shape[2] - 3]
            if self.audio_dmd is None:
                audio_x0 = None
            elif long_inputs is None:
                audio_output = pack_score_audio(audio_x0)
        else:
            output = h3_sgf_replay(student=self.model, inputs=inputs, rollout=rollout)[:, :, :47]
        self._check_finite(output, *(() if audio_output is None else (audio_output,)), label="H3 SGF student replay")
        with torch.no_grad():
            self._phase(f"student_scores{tag}")
            if not audio_core or self.audio_dmd is None:
                noisy, noise, vt, audio, at = core.score_inputs(output.detach())
                self._check_finite(noisy, noise, vt, audio, at, label="H3 SGF student score inputs")
                fake_velocity = core.score_forward(critic["model"], inputs, noisy, vt, audio, at)
                fake = predict_clean_sample(noisy, fake_velocity, vt)
                self._check_finite(fake_velocity, fake, label="H3 SGF fake score output")
                real_velocity = core.score_forward(self.teacher, inputs, noisy, vt, audio, at)
                real = predict_clean_sample(noisy, real_velocity, vt)
                self._check_finite(real_velocity, real, label="H3 SGF score output")
                gradient = compute_sgf_kl_gradient(fake_x0=fake, real_x0=real, student_output=output.detach())
                self._check_finite(gradient, label="H3 SGF DMD gradient")
            elif long_inputs is not None:
                from .length_extrapolation import windowed_dmd_gradients

                gradient, audio_gradient, audio_covered, scores = windowed_dmd_gradients(
                    core=core,
                    teacher=self.teacher,
                    critic_model=critic["model"],
                    inputs=long_inputs,
                    output=long_output.detach(),
                    audio=audio_x0.detach(),
                    independent_fraction=self.audio_dmd.independent_score_fraction,
                    stride=self.length_extrap.score_stride,
                    check_finite_fn=self._check_finite,
                )
                result.update(scores)
            else:
                gradient, audio_gradient, scores = self._joint_dmd_gradients(
                    inputs, output.detach(), audio_x0.detach(), critic["model"]
                )
                result.update(scores)
        if long_inputs is not None and audio_x0 is not None:
            from .length_extrapolation import pack_audio_rows

            audio_output = pack_audio_rows(audio_x0, audio_covered)
        loss = sgf_student_loss(output, gradient)
        if audio_output is not None:
            audio_loss = sgf_student_loss(audio_output, audio_gradient)
            result["loss_student_video"] = float(loss.detach())
            result["loss_student_audio"] = float(audio_loss.detach())
            loss = loss + self.audio_dmd.weight * audio_loss
        self._phase(f"student_backward{tag}")
        dmd_weight = 1.0 if cd is None else cd.dmd_weight
        weighted_loss = dmd_weight * loss
        scaled_loss = weighted_loss / (accumulation * get_sp_size())
        self._check_finite(loss, weighted_loss, scaled_loss, label="H3 SGF DMD loss/scaled loss")
        scaled_loss.backward()
        result["loss_student"] = float(loss.detach())
        if audio_output is not None and long_inputs is None and os.environ.get("SPARKSTREAMER_H3_AUDIO_DMD_PROBE") == "1":
            del output, audio_output, loss, weighted_loss, scaled_loss
            self._phase(f"student_audio_dmd_probe{tag}")
            result.update(self._audio_dmd_gradient_probe(inputs, rollout, gradient, audio_gradient))
        return result

    def _joint_dmd_gradients(
        self, inputs: Any, output: Any, audio_x0: Any, critic_model: Any
    ) -> tuple[Any, Any, dict[str, float]]:
        core = self.core
        score = core.score_inputs_av(
            output, audio_x0, independent_fraction=self.audio_dmd.independent_score_fraction
        )
        audio_output = score.audio_clean
        self._check_finite(
            score.noisy, score.noise, score.video_time, score.audio, score.audio_noise, score.audio_time,
            label="H3 SGF student joint score inputs",
        )
        estimates = {}
        for name, model in (("fake", critic_model), ("real", self.teacher)):
            video_velocity, audio_velocity = core.score_forward(
                model, inputs, score.noisy, score.video_time, score.audio, score.audio_time, return_audio=True
            )
            video = predict_clean_sample(score.noisy, video_velocity, score.video_time)
            audio = predict_clean_sample(score.audio, audio_velocity, score.audio_time)
            self._check_finite(video_velocity, audio_velocity, video, audio, label=f"H3 SGF {name} joint score output")
            estimates[name] = (video, audio)
        (fake, fake_audio), (real, real_audio) = estimates["fake"], estimates["real"]
        gradient = compute_sgf_kl_gradient(fake_x0=fake, real_x0=real, student_output=output)
        audio_gradient = compute_sgf_kl_gradient(fake_x0=fake_audio, real_x0=real_audio, student_output=audio_output)
        self._check_finite(gradient, audio_gradient, label="H3 SGF joint DMD gradient")
        scores = {
            "dmd_video_gap": float((fake - real).abs().mean()),
            "dmd_audio_gap": float((fake_audio - real_audio).abs().mean()),
            "dmd_video_normalizer": float((output - real).abs().mean()),
            "dmd_audio_normalizer": float((audio_output - real_audio).abs().mean()),
            "student_audio_rms": float(audio_output.square().mean().sqrt()),
            "score_video_sigma": float(1.0 - score.video_time),
            "score_audio_sigma": float(1.0 - score.audio_time),
        }
        return gradient, audio_gradient, scores

    def _audio_dmd_gradient_probe(self, inputs: Any, rollout: Any, gradient: Any, audio_gradient: Any) -> dict[str, float]:
        params = tuple(self.lora.parameters)
        stash = [None if p.grad is None else p.grad.detach().to("cpu", copy=True) for p in params]
        for p in params:
            p.grad = None
        grads = {}
        for name in ("audio", "video"):
            video_x0, audio_x0 = self.core.replay_av(self.model, inputs, rollout)
            if name == "video":
                term = sgf_student_loss(video_x0[:, :, :47], gradient)
            else:
                term = sgf_student_loss(pack_score_audio(audio_x0), audio_gradient)
            (term / get_sp_size()).backward()
            del video_x0, audio_x0, term
            sync_lora_gradients(params)
            grads[name] = [None if p.grad is None else p.grad.detach().float().cpu() for p in params]
            for p in params:
                p.grad = None
        for p, value in zip(params, stash):
            p.grad = None if value is None else value.to(p.device)
        norm = {name: sum(float(g.square().sum()) for g in values if g is not None) ** 0.5 for name, values in grads.items()}
        dot = sum(
            float((a * v).sum()) for a, v in zip(grads["audio"], grads["video"]) if a is not None and v is not None
        )
        return {
            "probe_grad_norm_video": norm["video"],
            "probe_grad_norm_audio": norm["audio"],
            "probe_grad_ratio_audio_video": norm["audio"] / max(norm["video"], 1e-30),
            "probe_grad_cosine": dot / max(norm["audio"] * norm["video"], 1e-30),
        }

    def _critic_microbatch(self, accumulation: int, tag: str) -> dict[str, float]:
        torch, core = self.torch, self.core
        critic = self.extra_roles["critic"]
        inputs = core.prepare_inputs(self._next_batch_collective())
        long_inputs = self._extrap_long_inputs(inputs, role="critic")
        if long_inputs is not None:
            from .length_extrapolation import long_replay_av, long_rollout_av, windowed_critic_backward

            self._phase(f"critic_rollout{tag}")
            rollout = long_rollout_av(
                core,
                long_inputs,
                long_inputs.num_chunks * 5,
                progress=lambda chunk: self._phase(f"rollout_chunk={chunk}/{long_inputs.num_chunks}"),
                finite_guard=self._check_finite,
            )
            self._phase(f"critic_replay{tag}")
            with torch.no_grad():
                clean, clean_audio = long_replay_av(self.model, long_inputs, rollout)
                self._check_finite(clean, clean_audio, label="H3 SGF critic long replay")
            return windowed_critic_backward(
                core=core,
                critic_model=critic["model"],
                inputs=long_inputs,
                clean=clean,
                clean_audio=clean_audio,
                independent_fraction=self.audio_dmd.independent_score_fraction,
                stride=self.length_extrap.score_stride,
                critic_weight=self.audio_dmd.critic_weight,
                accumulation=accumulation,
                check_finite_fn=self._check_finite,
                phase=lambda name: self._phase(f"{name}{tag}"),
            )
        self._phase(f"critic_rollout{tag}")
        rollout = self._rollout(inputs)
        self._phase(f"critic_replay{tag}")
        joint = self.audio_dmd is not None
        with torch.no_grad():
            if hasattr(core, "replay_av"):
                clean, clean_audio = core.replay_av(self.model, inputs, rollout)
                clean = clean[:, :, :47]
            else:
                clean = h3_sgf_replay(student=self.model, inputs=inputs, rollout=rollout)[:, :, :47]
            self._check_finite(clean, label="H3 SGF critic replay")
            if joint:
                score = core.score_inputs_av(
                    clean, clean_audio, independent_fraction=self.audio_dmd.independent_score_fraction
                )
                noisy, noise, vt, audio, at = score.noisy, score.noise, score.video_time, score.audio, score.audio_time
            else:
                noisy, noise, vt, audio, at = core.score_inputs(clean)
            self._check_finite(noisy, noise, vt, audio, at, label="H3 SGF critic score inputs")
        self._phase(f"critic_forward{tag}")
        result = {}
        if joint:
            velocity, audio_velocity = core.score_forward(
                critic["model"], inputs, noisy, vt, audio, at, return_audio=True
            )
            video_loss = h3_sgf_critic_loss(velocity, noise=noise, clean=clean)
            audio_loss = h3_sgf_critic_loss(audio_velocity, noise=score.audio_noise, clean=score.audio_clean)
            loss = video_loss + self.audio_dmd.critic_weight * audio_loss
            self._check_finite(audio_velocity, audio_loss, label="H3 SGF critic audio loss")
            result = {"loss_critic_video": float(video_loss.detach()), "loss_critic_audio": float(audio_loss.detach())}
        else:
            velocity = core.score_forward(critic["model"], inputs, noisy, vt, audio, at)
            loss = h3_sgf_critic_loss(velocity, noise=noise, clean=clean)
        scaled_loss = loss / (accumulation * get_sp_size())
        self._check_finite(velocity, loss, scaled_loss, label="H3 SGF critic loss/scaled loss")
        self._phase(f"critic_backward{tag}")
        scaled_loss.backward()
        return {"loss_critic": float(loss.detach()), **result}

    def train_outer_step(self) -> dict[str, float]:
        self._step_started = time.monotonic()
        if self.diagnostics is not None:
            self.diagnostics.step_begin()
        critic = self.extra_roles["critic"]
        student_lr = float(self.optimizer.param_groups[0]["lr"])
        critic_lr = float(critic["optimizer"].param_groups[0]["lr"])
        update_student = should_update_student(
            self.global_step, int(self.train_cfg["critic_updates_per_student"])
        )
        accumulation = int(self.train_cfg.get("gradient_accumulation_steps", 1))

        def tag(index: int) -> str:
            return f" micro={index + 1}/{accumulation}" if accumulation > 1 else ""

        stats = {
            "student_updated": float(update_student),
            "loss_student": 0.0,
            "student_grad_norm": 0.0,
        }
        cd = self.crossdistill
        if cd is not None:
            stats["loss_pcm"] = 0.0
        if update_student:
            totals: dict[str, float] = {}
            for index in range(accumulation):
                for key, value in self._student_microbatch(accumulation, tag(index)).items():
                    totals[key] = totals.get(key, 0.0) + value / accumulation
            stats.update(totals)
            stats["student_grad_norm"] = self._finish_update(
                self.model,
                self.lora,
                self.optimizer,
                self.scheduler,
                float(self.train_cfg["optimizer"]["gradient_clip"]),
            )
            self.student_step += 1
            self._student_ema_update()
        self.torch.cuda.synchronize(self.device)
        self.torch.cuda.empty_cache()
        critic_totals: dict[str, float] = {}
        for index in range(accumulation):
            for key, value in self._critic_microbatch(accumulation, tag(index)).items():
                critic_totals[key] = critic_totals.get(key, 0.0) + value / accumulation
        critic_loss = critic_totals.pop("loss_critic")
        stats.update(critic_totals)
        stats["critic_grad_norm"] = self._finish_update(
            critic["model"],
            critic["lora"],
            critic["optimizer"],
            critic["scheduler"],
            float(self.train_cfg["critic_optimizer"]["gradient_clip"]),
        )
        self.torch.cuda.synchronize(self.device)
        self.torch.cuda.empty_cache()
        self._global_step += 1
        stats.update(
            loss_critic=critic_loss,
            student_step=float(self.student_step),
            loss=stats["loss_student"] if update_student else critic_loss,
            lr=student_lr,
            next_lr=float(self.optimizer.param_groups[0]["lr"]),
            critic_lr=critic_lr,
            critic_next_lr=float(critic["optimizer"].param_groups[0]["lr"]),
            compute_time_s=time.monotonic() - self._step_started,
        )
        if self.diagnostics is not None:
            stats["diagnostics"] = self.diagnostics.collect()
        if self.is_main:
            print(
                f"[h3-sgf] outer_step={self.global_step} student_step={self.student_step} "
                f"student_loss={stats['loss_student']:.6f} critic_loss={stats['loss_critic']:.6f} "
                + (f"pcm_loss={stats['loss_pcm']:.6f} " if cd is not None else "")
                + f"compute_time_s={stats['compute_time_s']:.2f} "
                f"ema={'present' if self.ema is not None else 'not_started'}",
                flush=True,
            )
        return stats


def run_sgf_training(config: Any) -> int:
    runtime = SparkARSGFTrainingRuntime(config)
    policy = StepPolicy(
        max_steps=int(config["train"]["max_steps"]),
        save_every=int(config["checkpoint"]["save_every_steps"]),
        save_steps=tuple(config["checkpoint"].get("save_steps", ())),
        validate_every=int(config["validation"]["validate_every_steps"]),
        validation_steps=tuple(
            step
            for step in (
                int(config["validation"]["smoke_step"]),
                int(config["train"]["max_steps"]) if int(config["validation"]["validate_every_steps"]) > 0 else 0,
            )
            if step > 0
        ),
    )
    sink = (
        JsonlEventSink(Path(str(config["runtime"]["output_dir"])) / "training-events.jsonl")
        if runtime.is_main
        else None
    )
    try:
        while runtime.global_step < policy.max_steps:
            stats = runtime.train_outer_step()
            step = runtime.global_step
            if sink is not None:
                sink({"event": "train_step", "step": step, **stats})
            if policy.should_save(step):
                runtime.save_checkpoint(step)
            if policy.should_validate(step):
                report = runtime.validate(step)
                if sink is not None:
                    sink({"event": "validation", "step": step, "report": report})
    finally:
        runtime.reader.close()
    return 0
