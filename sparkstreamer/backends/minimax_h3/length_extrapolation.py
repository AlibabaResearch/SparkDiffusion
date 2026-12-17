# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import random
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .av_layout import (
    audio_latents_for_chunks,
    audio_window_start,
    build_stage1_av_layout,
    pack_audio,
    unpack_audio,
)
from .distributed import broadcast_sp_tensor, get_sp_size, is_sequence_parallel_enabled
from .geometry import temporal_position_grid
from .layout import build_stage0p5_layout, patchify_video, unpatchify_video
from .sgf import h3_sgf_critic_loss
from .sgf_rollout_av import (
    DECODED_AUDIO_LATENTS,
    DECODED_LATENTS,
    ROLLOUT_LATENTS,
    SparkARSGFInputsAV,
    SparkARSGFRolloutAV,
    _control,
    _relay,
    av_rollout_forward,
    h3_av_schedules,
)
from .sgf_attention_av import SparkARRawAVKVCache
from .torch_flow import check_finite, predict_clean_sample, scale_noise
from .torch_layout import build_row_timesteps
from sparkstreamer.training.sgf import compute_sgf_kl_gradient

H3_LENGTH_EXTRAPOLATION_VERSION = "h3.length_extrapolation.v2"

_MAX_LATENTS = 200


@dataclass(frozen=True)
class LengthExtrapolation:

    lengths: tuple[int, ...] = (50, 75, 100, 145)
    probs: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0)
    seed: int = 0
    score_stride: int = 45

    @classmethod
    def from_mapping(cls, raw: Any) -> "LengthExtrapolation":
        if not isinstance(raw, dict):
            raise ValueError("train.length_extrapolation must be a mapping")
        unknown = sorted(set(raw) - {"enabled", "lengths", "probs", "seed", "score_stride"})
        if unknown:
            raise ValueError(f"train.length_extrapolation: unknown keys {unknown}")
        lengths = tuple(int(v) for v in raw.get("lengths", cls.lengths))
        probs = tuple(float(v) for v in raw.get("probs", cls.probs))
        if not lengths or len(lengths) != len(probs):
            raise ValueError("train.length_extrapolation: lengths and probs must be non-empty and aligned")
        for length in lengths:
            if length < ROLLOUT_LATENTS or length > _MAX_LATENTS or length % 5:
                raise ValueError(
                    f"train.length_extrapolation: lengths must be whole chunks in [50,{_MAX_LATENTS}], got {length}"
                )
        if any(p <= 0 for p in probs):
            raise ValueError("train.length_extrapolation: probs must be positive")
        stride = int(raw.get("score_stride", cls.score_stride))
        if stride <= 0 or stride % 5:
            raise ValueError("train.length_extrapolation: score_stride must be a positive multiple of 5")
        total = sum(probs)
        return cls(
            lengths=lengths,
            probs=tuple(p / total for p in probs),
            seed=int(raw.get("seed", cls.seed)),
            score_stride=stride,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "lengths": list(self.lengths),
            "probs": list(self.probs),
            "seed": self.seed,
            "score_stride": self.score_stride,
        }

    def draw(self, *, role: str, step: int, ordinal: int) -> int:
        rng = random.Random(f"{self.seed}|{role}|{step}|{ordinal}")
        return int(rng.choices(self.lengths, weights=self.probs, k=1)[0])


def length_extrapolation_config(train: Any) -> LengthExtrapolation | None:
    raw = train.get("length_extrapolation")
    if raw is None:
        return None
    if isinstance(raw, dict) and raw.get("enabled", True) is False:
        return None
    return LengthExtrapolation.from_mapping(raw)


def score_windows(num_latents: int, *, stride: int = 45) -> tuple[int, ...]:
    supervised = num_latents - 3
    if supervised < DECODED_LATENTS:
        raise ValueError(f"length extrapolation needs at least {ROLLOUT_LATENTS} latents")
    starts = list(range(0, supervised - DECODED_LATENTS + 1, stride))
    if starts[-1] != supervised - DECODED_LATENTS:
        starts.append(supervised - DECODED_LATENTS)
    if any(start % 5 for start in starts):
        raise ValueError("length extrapolation windows must start on chunk boundaries")
    return tuple(starts)


def extend_cameras(views: Any, intrinsics: Any, num_latents: int) -> tuple[Any, Any]:
    import torch

    if views.shape[1] != 51 or intrinsics.shape[1] != 51:
        raise ValueError("length extrapolation extends the released 51-row camera document")
    extra = num_latents - DECODED_LATENTS
    if extra < 0:
        raise ValueError("length extrapolation cannot shorten the camera track")
    real = views[:, 1:48].double()
    rotation, translation = real[..., :3, :3], real[..., :3, 3]
    step_rotation = rotation[:, -2].transpose(-1, -2) @ rotation[:, -1]
    velocity = translation[:, -1] - translation[:, -2]
    rows = []
    current_rotation = rotation[:, -1].clone()
    current_translation = translation[:, -1].clone()
    for _ in range(extra):
        current_rotation = current_rotation @ step_rotation
        current_translation = current_translation + velocity
        pose = torch.zeros((1, 4, 4), dtype=torch.float64, device=views.device)
        pose[:, :3, :3] = current_rotation
        pose[:, :3, 3] = current_translation
        pose[:, 3, 3] = 1.0
        rows.append(pose)
    extended = torch.stack(rows, dim=0).squeeze(1).to(views.dtype) if rows else views.new_zeros((0, 4, 4))
    out_views = torch.cat((views[:, :1], views[:, 1:48], extended.unsqueeze(0)), dim=1)
    out_K = torch.cat(
        (intrinsics[:, :1], intrinsics[:, 1:48], intrinsics[:, 47:48].expand(-1, extra, -1, -1)), dim=1
    )
    return out_views, out_K


def prepare_long_inputs(core: Any, inputs: SparkARSGFInputsAV, num_latents: int) -> SparkARSGFInputsAV:
    if num_latents % 5 or num_latents < ROLLOUT_LATENTS:
        raise ValueError("length extrapolation rollouts need whole chunks of at least 50 latents")
    views, intrinsics = extend_cameras(inputs.camera_viewmats, inputs.camera_K, num_latents)
    key = (tuple(inputs.text_tags.detach().cpu().tolist()), inputs.latent_height, inputs.latent_width, num_latents)
    cache = getattr(core, "_extrap_plans", None)
    if cache is None:
        cache = {}
        core._extrap_plans = cache
    if key not in cache:
        cache[key] = build_stage1_av_layout(
            list(key[0]), num_latents, inputs.latent_height, inputs.latent_width, audio_lag_latents=core.lag_latents
        ).to(inputs.prompt.device)
        while len(cache) > 8:
            cache.pop(next(iter(cache)))
    return replace(inputs, camera_viewmats=views, camera_K=intrinsics, plan=cache[key])


def long_rollout_av(
    core: Any,
    inputs: SparkARSGFInputsAV,
    num_latents: int,
    *,
    generator: Any = None,
    progress: Any = None,
    finite_guard: Any = None,
) -> SparkARSGFRolloutAV:
    import torch

    if num_latents % 5 or num_latents < ROLLOUT_LATENTS:
        raise ValueError("length extrapolation rollouts need whole chunks of at least 50 latents")
    if inputs.num_chunks != num_latents // 5:
        raise ValueError("length extrapolation plan differs from the rollout length")
    if inputs.camera_viewmats.shape[1] != num_latents + 1 or inputs.camera_K.shape[1] != num_latents + 1:
        raise ValueError("length extrapolation needs anchor plus every rollout camera")
    audio = torch.empty((1, 2, 32, inputs.plan.num_audio_latents), device=core.device, dtype=torch.float32)
    video = torch.empty(
        (1, 24, num_latents, inputs.latent_height, inputs.latent_width), device=core.device, dtype=torch.float32
    )
    audio_noise = core.random_like(audio, generator=generator)
    video_noise = core.random_like(video, generator=generator)
    if audio_noise.shape[-1] != inputs.plan.num_audio_latents:
        raise ValueError("length extrapolation audio noise differs from the rollout plan")

    device = video_noise.device
    video_ts, audio_ts = h3_av_schedules(device=device)
    relay_steps, min_exit_index = int(core.relay_steps), int(core.min_exit_index)
    if not 0 <= relay_steps < 4 or not 0 <= min_exit_index < 4:
        raise ValueError("H3 SGF relay steps and minimum exit index must lie in [0,4)")
    selected = torch.randint(min_exit_index, 4, (), device=device, generator=generator)
    if inputs.sp_enabled:
        broadcast_sp_tensor(selected)
    exit_index = int(selected)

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
                video_chunk = video_noise[:, :, 5 * chunk : 5 * chunk + 5]
                audio_chunk = audio_noise.index_select(3, latents)
                for step in range(4):
                    if step == exit_index:
                        exits.append(video_chunk.clone())
                        exits_audio.append(audio_chunk.clone())
                    video_velocity, audio_velocity = av_rollout_forward(
                        core.model, inputs, chunk, video_chunk, audio_chunk, video_ts[step], audio_ts[step], cache
                    )
                    video_x0 = predict_clean_sample(video_chunk, video_velocity, video_ts[step])
                    audio_x0 = predict_clean_sample(audio_chunk, audio_velocity, audio_ts[step])
                    check_finite(
                        video_x0, audio_x0, label=f"H3 AV long rollout chunk={chunk}, step={step}", guard=finite_guard
                    )
                    if step == exit_index:
                        exit_video, exit_audio = video_x0.clone(), audio_x0.clone()
                    if step < relay_steps:
                        video_chunk = _relay(video_chunk, video_x0, video_ts[step], video_ts[step + 1])
                        audio_chunk = _relay(audio_chunk, audio_x0, audio_ts[step], audio_ts[step + 1])
                    elif step < 3:
                        video_chunk = scale_noise(video_x0, fresh(video_x0), video_ts[step + 1])
                        audio_chunk = scale_noise(audio_x0, fresh(audio_x0), audio_ts[step + 1])
                    if step < 3:
                        check_finite(
                            video_chunk, audio_chunk,
                            label=f"H3 AV long rollout chunk={chunk}, next input={step + 1}", guard=finite_guard,
                        )
                committed.append(exit_video)
                committed_audio.append(exit_audio)
                commit_video, commit_audio = av_rollout_forward(
                    core.model, inputs, chunk, exit_video, exit_audio, one, one, cache, commit=True
                )
                check_finite(
                    commit_video, commit_audio, label=f"H3 AV long rollout chunk={chunk}, commit", guard=finite_guard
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


def long_replay_av(student: Any, inputs: SparkARSGFInputsAV, rollout: SparkARSGFRolloutAV, *, use_rola: bool = True):
    import torch

    plan = inputs.plan
    count = int(rollout.cache_target.shape[2])
    times, indices = build_stage1_av_row_timesteps_from(plan, rollout, inputs)
    prediction, audio_prediction = student(
        hidden_states=torch.cat(
            (inputs.anchor_rows, patchify_video(rollout.cache_target.detach()), patchify_video(rollout.noisy_at_exit)),
            dim=1,
        ),
        audio_hidden_states=torch.cat(
            (pack_audio(rollout.audio_target.detach(), plan), pack_audio(rollout.audio_noisy_at_exit, plan)), dim=1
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
        prediction[:, plan.noisy_video_output_slice], count, inputs.latent_height, inputs.latent_width
    )
    audio_velocity = unpack_audio(audio_prediction[:, plan.noisy_audio_output_slice], plan)
    return (
        predict_clean_sample(rollout.noisy_at_exit, video_velocity, rollout.native_exit_timestep),
        predict_clean_sample(rollout.audio_noisy_at_exit, audio_velocity, rollout.audio_exit_timestep),
    )


def build_stage1_av_row_timesteps_from(plan: Any, rollout: SparkARSGFRolloutAV, inputs: SparkARSGFInputsAV):
    from .av_layout import build_stage1_av_row_timesteps

    return build_stage1_av_row_timesteps(
        plan,
        rollout.native_exit_timestep,
        rollout.audio_exit_timestep,
        keyframe_timestep=inputs.keyframe_timestep,
        device=rollout.noisy_at_exit.device,
    )


def pcm_rollout_slice(rollout: SparkARSGFRolloutAV, *, lag_latents: int) -> SparkARSGFRolloutAV:
    audio_count = audio_latents_for_chunks(ROLLOUT_LATENTS // 5, lag_latents=lag_latents)
    return replace(
        rollout,
        cache_target=rollout.cache_target[:, :, :ROLLOUT_LATENTS],
        noisy_at_exit=rollout.noisy_at_exit[:, :, :ROLLOUT_LATENTS],
        audio_target=rollout.audio_target[..., :audio_count],
        audio_noisy_at_exit=rollout.audio_noisy_at_exit[..., :audio_count],
        initial_noise=None if rollout.initial_noise is None else rollout.initial_noise[:, :, :ROLLOUT_LATENTS],
        audio_initial_noise=(
            None if rollout.audio_initial_noise is None else rollout.audio_initial_noise[..., :audio_count]
        ),
    )


def window_score_layout(text_tags: Any, height: int, width: int, *, first_chunk: int) -> Any:
    layout = build_stage0p5_layout(text_tags, DECODED_LATENTS, height, width, DECODED_AUDIO_LATENTS)
    start = 5 * int(first_chunk)
    num_text = len(layout.text_indices)
    grid_full = temporal_position_grid(start + DECODED_LATENTS, float(num_text))
    grid_local = temporal_position_grid(DECODED_LATENTS, float(num_text))
    per_latent = np.asarray(grid_full)[start : start + DECODED_LATENTS] - np.asarray(grid_local)[:DECODED_LATENTS]
    rows_per_frame = layout.num_noisy_video_rows // DECODED_LATENTS
    layout.position_ids[layout.noisy_video_indices, 0] += np.repeat(per_latent, rows_per_frame)
    layout.position_ids[layout.audio_indices, 0] += audio_window_start(first_chunk)
    return layout


def window_score_forward(
    core: Any,
    model: Any,
    inputs: SparkARSGFInputsAV,
    noisy: Any,
    video_time: Any,
    audio_rows: Any,
    audio_time: Any,
    *,
    first_chunk: int,
    return_audio: bool = False,
):
    import torch

    start = 5 * int(first_chunk)
    layout = window_score_layout(
        inputs.text_tags.cpu(), inputs.latent_height, inputs.latent_width, first_chunk=first_chunk
    ).to(core.device)
    times, indices = build_row_timesteps(
        layout, video_time, audio_time, condition_video_timestep=0.999, device=core.device
    )
    frame_ids = layout.camera_frame_ids.clone()
    frame_ids[layout.num_condition_video_rows :] += 1
    viewmats = torch.cat((inputs.camera_viewmats[:, :1], inputs.camera_viewmats[:, 1 + start : 1 + start + 47]), dim=1)
    intrinsics = torch.cat((inputs.camera_K[:, :1], inputs.camera_K[:, 1 + start : 1 + start + 47]), dim=1)
    velocity, audio_velocity = model(
        hidden_states=torch.cat((inputs.anchor_rows, patchify_video(noisy)), 1),
        audio_hidden_states=audio_rows,
        encoder_hidden_states=inputs.prompt,
        timestep=times,
        timestep_indices=indices,
        fused_prope=True,
        prope_token_indices=layout.camera_video_indices,
        prope_frame_ids=frame_ids,
        cam_viewmats=viewmats,
        cam_K=intrinsics,
        packed_sequence_parallel=is_sequence_parallel_enabled(),
        return_dict=False,
        **layout.transformer_kwargs(),
    )
    video_velocity = unpatchify_video(
        velocity[:, layout.noisy_video_output_slice], DECODED_LATENTS, inputs.latent_height, inputs.latent_width
    )
    return (video_velocity, audio_velocity) if return_audio else video_velocity


def pack_audio_rows(audio: Any, num_latents: int) -> Any:
    if audio.shape[3] < num_latents:
        raise ValueError(f"length extrapolation audio has {audio.shape[3]} latents, needs {num_latents}")
    clipped = audio[..., :num_latents]
    return clipped.permute(0, 1, 3, 2).reshape(audio.shape[0], -1, 32)


def unpack_audio_rows(rows: Any, num_latents: int) -> Any:
    return rows.reshape(rows.shape[0], 2, num_latents, 32).permute(0, 1, 3, 2)


def windowed_dmd_gradients(
    *,
    core: Any,
    teacher: Any,
    critic_model: Any,
    inputs: SparkARSGFInputsAV,
    output: Any,
    audio: Any,
    independent_fraction: float,
    stride: int,
    check_finite_fn: Any,
) -> tuple[Any, Any, int, dict[str, float]]:
    import torch

    num_latents = int(output.shape[2])
    if num_latents != 5 * int(inputs.num_chunks):
        raise ValueError(
            f"windowed DMD takes the whole {5 * int(inputs.num_chunks)}-latent replay, got {num_latents} latents"
        )
    supervised = num_latents - 3
    windows = score_windows(num_latents, stride=stride)
    video_gradient = torch.zeros(
        (1, 24, supervised, inputs.latent_height, inputs.latent_width), device=output.device, dtype=torch.float32
    )
    video_counts = torch.zeros(supervised, device=output.device, dtype=torch.float32)
    audio_gradient = torch.zeros_like(audio, dtype=torch.float32)
    audio_counts = torch.zeros(audio.shape[3], device=output.device, dtype=torch.float32)
    totals = {"video_gap": 0.0, "audio_gap": 0.0, "video_normalizer": 0.0, "audio_normalizer": 0.0}
    last_audio_start = 0
    for start in windows:
        first_chunk = start // 5
        audio_start = audio_window_start(first_chunk)
        last_audio_start = max(last_audio_start, audio_start)
        clean_window = output[:, :, start : start + DECODED_LATENTS]
        audio_window = audio[..., audio_start : audio_start + DECODED_AUDIO_LATENTS]
        score = core.score_inputs_av(clean_window, audio_window, independent_fraction=independent_fraction)
        check_finite_fn(
            score.noisy, score.noise, score.video_time, score.audio, score.audio_noise, score.audio_time,
            label="H3 SGF window score inputs",
        )
        estimates = {}
        for name, model in (("fake", critic_model), ("real", teacher)):
            video_velocity, audio_velocity = window_score_forward(
                core, model, inputs, score.noisy, score.video_time, score.audio, score.audio_time,
                first_chunk=first_chunk, return_audio=True,
            )
            video = predict_clean_sample(score.noisy, video_velocity, score.video_time)
            audio_estimate = predict_clean_sample(score.audio, audio_velocity, score.audio_time)
            check_finite_fn(video_velocity, audio_velocity, video, audio_estimate, label=f"H3 SGF {name} window score")
            estimates[name] = (video, audio_estimate)
        (fake, fake_audio), (real, real_audio) = estimates["fake"], estimates["real"]
        gradient = compute_sgf_kl_gradient(fake_x0=fake, real_x0=real, student_output=clean_window)
        audio_grad = compute_sgf_kl_gradient(
            fake_x0=fake_audio, real_x0=real_audio, student_output=score.audio_clean
        )
        check_finite_fn(gradient, audio_grad, label="H3 SGF window DMD gradient")
        video_gradient[:, :, start : start + DECODED_LATENTS] += gradient
        video_counts[start : start + DECODED_LATENTS] += 1.0
        audio_gradient[..., audio_start : audio_start + DECODED_AUDIO_LATENTS] += unpack_audio_rows(
            audio_grad, DECODED_AUDIO_LATENTS
        )
        audio_counts[audio_start : audio_start + DECODED_AUDIO_LATENTS] += 1.0
        totals["video_gap"] += float((fake - real).abs().mean())
        totals["audio_gap"] += float((fake_audio - real_audio).abs().mean())
        totals["video_normalizer"] += float((clean_window - real).abs().mean())
        totals["audio_normalizer"] += float((score.audio_clean - real_audio).abs().mean())
    video_gradient /= video_counts.clamp(min=1.0).view(1, 1, supervised, 1, 1)
    audio_gradient /= audio_counts.clamp(min=1.0).view(1, 1, 1, -1)
    audio_covered = last_audio_start + DECODED_AUDIO_LATENTS
    count = float(len(windows))
    scores = {
        "dmd_video_gap": totals["video_gap"] / count,
        "dmd_audio_gap": totals["audio_gap"] / count,
        "dmd_video_normalizer": totals["video_normalizer"] / count,
        "dmd_audio_normalizer": totals["audio_normalizer"] / count,
        "student_audio_rms": float(audio[..., :audio_covered].square().mean().sqrt()),
        "extrap_rollout_latents": float(num_latents),
        "extrap_score_windows": count,
    }
    return video_gradient, pack_audio_rows(audio_gradient, audio_covered), audio_covered, scores


def windowed_critic_backward(
    *,
    core: Any,
    critic_model: Any,
    inputs: SparkARSGFInputsAV,
    clean: Any,
    clean_audio: Any,
    independent_fraction: float,
    stride: int,
    critic_weight: float,
    accumulation: int,
    check_finite_fn: Any,
    phase: Any,
) -> dict[str, float]:
    num_latents = int(clean.shape[2])
    windows = score_windows(num_latents, stride=stride)
    divisor = float(len(windows) * accumulation * get_sp_size())
    totals = {"video": 0.0, "audio": 0.0}
    for start in windows:
        first_chunk = start // 5
        audio_start = audio_window_start(first_chunk)
        clean_window = clean[:, :, start : start + DECODED_LATENTS]
        audio_window = clean_audio[..., audio_start : audio_start + DECODED_AUDIO_LATENTS]
        score = core.score_inputs_av(clean_window, audio_window, independent_fraction=independent_fraction)
        check_finite_fn(
            score.noisy, score.noise, score.video_time, score.audio, score.audio_noise, score.audio_time,
            label="H3 SGF critic window score inputs",
        )
        phase(f"critic_forward_window={first_chunk}")
        velocity, audio_velocity = window_score_forward(
            core, critic_model, inputs, score.noisy, score.video_time, score.audio, score.audio_time,
            first_chunk=first_chunk, return_audio=True,
        )
        video_loss = h3_sgf_critic_loss(velocity, noise=score.noise, clean=clean_window)
        audio_loss = h3_sgf_critic_loss(audio_velocity, noise=score.audio_noise, clean=score.audio_clean)
        loss = video_loss + critic_weight * audio_loss
        check_finite_fn(velocity, audio_velocity, loss, label="H3 SGF critic window loss")
        phase(f"critic_backward_window={first_chunk}")
        (loss / divisor).backward()
        totals["video"] += float(video_loss.detach())
        totals["audio"] += float(audio_loss.detach())
    count = float(len(windows))
    return {
        "loss_critic": totals["video"] / count + critic_weight * totals["audio"] / count,
        "loss_critic_video": totals["video"] / count,
        "loss_critic_audio": totals["audio"] / count,
    }


__all__ = [
    "H3_LENGTH_EXTRAPOLATION_VERSION",
    "LengthExtrapolation",
    "length_extrapolation_config",
    "score_windows",
    "extend_cameras",
    "prepare_long_inputs",
    "long_rollout_av",
    "long_replay_av",
    "pcm_rollout_slice",
    "window_score_layout",
    "window_score_forward",
    "pack_audio_rows",
    "unpack_audio_rows",
    "windowed_dmd_gradients",
    "windowed_critic_backward",
]