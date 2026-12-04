# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import functools
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from sparkstreamer.errors import BackendContractError

H3_EVAL_SAMPLER_KEY = "eval_sampler"
H3_CHUNK_EULER = "chunk_euler"
H3_CHUNK_EULER_DEFAULT_STEPS = 29
H3_CHUNK_EULER_MAX_STEPS = 64
H3_CHUNK_FLOWMAP = "chunk_flowmap"
H3_CHUNK_FLOWMAP_DEFAULT_STEPS = 4
H3_CHUNK_FLOWMAP_MAX_STEPS = 16
_VIDEO_SHIFT = 12.0
_AUDIO_SHIFT = 3.0
H3_HISTORY_KEY = "history"
H3_HISTORY_MODES = ("self", "gt", "gt_video", "gt_audio")


def check_history(value: Any) -> str:
    if not isinstance(value, str) or value not in H3_HISTORY_MODES:
        raise ValueError(f"validation.history must be one of {list(H3_HISTORY_MODES)}, got {value!r}")
    return value


def parse_histories(config: Mapping[str, Any]) -> tuple[str, ...]:
    value = (config.get("validation") or {}).get(H3_HISTORY_KEY, "self")
    if isinstance(value, str):
        return (check_history(value),)
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"validation.history must be one of {list(H3_HISTORY_MODES)} or a non-empty list of them")
    modes = tuple(check_history(item) for item in value)
    if len(set(modes)) != len(modes):
        raise ValueError("validation.history lists a mode twice")
    return modes


def parse_history(config: Mapping[str, Any]) -> str:
    modes = parse_histories(config)
    if len(modes) != 1:
        raise ValueError(
            "validation.history lists several modes; `sparkstreamer infer` samples one "
            "(use scripts/sparkstreamer/eval_checkpoints.py for several)"
        )
    return modes[0]


def validation_pass_label(weights: str, history: str, histories: tuple[str, ...]) -> str:
    return weights if len(histories) == 1 else f"{weights}-{history}"


def resolve_history(history: str, batch: Any, *, device: Any, broadcast: Any = None) -> tuple[Any, Any]:
    import torch

    if history not in H3_HISTORY_MODES:
        raise ValueError(f"history must be one of {list(H3_HISTORY_MODES)}, got {history!r}")
    history_video = history_audio = None
    if history in ("gt", "gt_video"):
        history_video = batch.target_latents.unsqueeze(0).to(device, torch.float32)
    if history in ("gt", "gt_audio"):
        latents, present = getattr(batch, "audio_latents", None), getattr(batch, "audio_present", None)
        if latents is not None and present is not None and bool(present):
            history_audio = latents.unsqueeze(0).to(device, torch.float32)
    if broadcast is not None:
        broadcast(*(v for v in (history_video, history_audio) if v is not None))
    return history_video, history_audio


def _commit_inputs(inputs: Any, chunk: int, video: Any, audio: Any, history_video: Any, history_audio: Any) -> tuple[Any, Any]:
    if history_video is not None and history_video.shape[2] >= 5 * chunk + 5:
        video = history_video[:, :, 5 * chunk : 5 * chunk + 5].to(device=video.device, dtype=video.dtype)
    if history_audio is not None:
        rows = inputs.chunk_latents(chunk)
        if int(rows.max()) < history_audio.shape[-1]:
            audio = history_audio.index_select(3, rows.to(history_audio.device)).to(device=audio.device, dtype=audio.dtype)
    return video, audio


@dataclass(frozen=True)
class SparkARChunkEuler:

    num_steps: int

    def schedules(self, device: Any = None) -> tuple[Any, Any]:
        from .torch_flow import make_shifted_schedule

        video = make_shifted_schedule(self.num_steps + 1, shift=_VIDEO_SHIFT, device=device)
        audio = make_shifted_schedule(self.num_steps + 1, shift=_AUDIO_SHIFT, device=device)
        if video.timesteps.numel() != self.num_steps or audio.timesteps.numel() != self.num_steps:
            raise ValueError("H3 chunk Euler grid collapsed (repeated sigmas)")
        return video, audio

    def details(self) -> dict[str, Any]:
        video, audio = self.schedules()
        return {
            "name": H3_CHUNK_EULER,
            "num_steps": self.num_steps,
            "commit_forwards_per_chunk": 1,
            "sigma_points": self.num_steps + 1,
            "video_shift": _VIDEO_SHIFT,
            "audio_shift": _AUDIO_SHIFT,
            "video_sigmas": [float(value) for value in video.sigmas],
            "audio_sigmas": [float(value) for value in audio.sigmas],
            "video_last_eval_sigma": float(video.sigmas[-2]),
            "audio_last_eval_sigma": float(audio.sigmas[-2]),
            "fresh_noise": False,
            "commit": "euler x0 at sigma 0, cached at t=1",
        }


@dataclass(frozen=True)
class SparkARChunkFlowMap:

    num_steps: int = H3_CHUNK_FLOWMAP_DEFAULT_STEPS
    grid: str = "video_uniform"

    def sigmas(self) -> tuple[list[float], list[float]]:
        from .anyflow_av_config import check_progress_grid, flowmap_progress_grid, paired_audio_sigma, shift_sigma

        progress = flowmap_progress_grid(self.grid, self.num_steps)
        check_progress_grid(progress)
        if self.grid == "video_uniform":
            video = [1.0 - k / self.num_steps for k in range(self.num_steps + 1)]
            audio = [paired_audio_sigma(sigma) for sigma in video]
        else:
            video = [shift_sigma(u, _VIDEO_SHIFT) for u in progress]
            audio = [shift_sigma(u, _AUDIO_SHIFT) for u in progress]
        return video, audio

    def details(self) -> dict[str, Any]:
        video, audio = self.sigmas()
        return {
            "name": H3_CHUNK_FLOWMAP,
            "num_steps": self.num_steps,
            "grid": self.grid,
            "commit_forwards_per_chunk": 1,
            "video_shift": _VIDEO_SHIFT,
            "audio_shift": _AUDIO_SHIFT,
            "video_sigmas": video,
            "audio_sigmas": audio,
            "fresh_noise": False,
            "commit": "flow-map jump to sigma 0, cached at t=1",
        }


def _parse_flowmap(block: Mapping[str, Any], section: str = "inference") -> SparkARChunkFlowMap:
    from .anyflow_av_config import H3_FLOWMAP_GRIDS

    unknown = sorted(set(block) - {"name", "num_steps", "grid"})
    if unknown:
        raise ValueError(f"{section}.eval_sampler has unknown keys {unknown}")
    steps = block.get("num_steps", H3_CHUNK_FLOWMAP_DEFAULT_STEPS)
    if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= H3_CHUNK_FLOWMAP_MAX_STEPS:
        raise ValueError(
            f"{section}.eval_sampler.num_steps must be an integer in [1,{H3_CHUNK_FLOWMAP_MAX_STEPS}] for chunk_flowmap"
        )
    grid = block.get("grid", "video_uniform")
    if grid not in H3_FLOWMAP_GRIDS:
        raise ValueError(f"{section}.eval_sampler.grid must be one of {list(H3_FLOWMAP_GRIDS)}")
    return SparkARChunkFlowMap(steps, grid)


def parse_eval_sampler(
    config: Mapping[str, Any], section: str = "inference"
) -> SparkARChunkEuler | SparkARChunkFlowMap | None:
    holder = config.get(section) or {}
    if not isinstance(holder, Mapping) or H3_EVAL_SAMPLER_KEY not in holder:
        return None
    block = holder[H3_EVAL_SAMPLER_KEY]
    if not isinstance(block, Mapping):
        raise ValueError(f"{section}.eval_sampler must be a mapping {{name: chunk_euler, num_steps: N}}")
    if block.get("name") == H3_CHUNK_FLOWMAP:
        return _parse_flowmap(block, section)
    unknown = sorted(set(block) - {"name", "num_steps"})
    if unknown:
        raise ValueError(f"{section}.eval_sampler has unknown keys {unknown}")
    if block.get("name") != H3_CHUNK_EULER:
        raise ValueError(f"{section}.eval_sampler.name must be chunk_euler or chunk_flowmap")
    steps = block.get("num_steps", H3_CHUNK_EULER_DEFAULT_STEPS)
    if isinstance(steps, bool) or not isinstance(steps, int) or not 2 <= steps <= H3_CHUNK_EULER_MAX_STEPS:
        raise ValueError(
            f"{section}.eval_sampler.num_steps must be an integer in [2,{H3_CHUNK_EULER_MAX_STEPS}]"
        )
    return SparkARChunkEuler(steps)


@dataclass(frozen=True)
class SparkARGenerationSettings:

    num_inference_steps: int
    case_metadata: Mapping[str, Any] = field(default_factory=dict)
    sampler: SparkARChunkEuler | SparkARChunkFlowMap | None = None
    history: str = "self"

    def bind(self, core: Any, generate: Any) -> Any:
        if self.sampler is None and self.history == "self":
            return generate
        kwargs: dict[str, Any] = {}
        if self.sampler is not None:
            if not getattr(core, "supports_eval_sampler", False):
                raise BackendContractError(
                    f"{type(core).__name__} cannot sample with inference.eval_sampler"
                )
            kwargs["sampler"] = self.sampler
        if self.history != "self":
            if not getattr(core, "supports_real_history", False):
                raise BackendContractError(f"{type(core).__name__} cannot sample with validation.history")
            kwargs["history"] = self.history
        return functools.partial(generate, **kwargs)


def h3_generation_settings(
    config: Mapping[str, Any], section: str = "inference", *, history: str | None = None
) -> SparkARGenerationSettings:
    sampler = parse_eval_sampler(config, section)
    history = parse_history(config) if history is None else check_history(history)
    metadata: dict[str, Any] = {}
    if sampler is not None:
        metadata = {
            "sample_solver": H3_CHUNK_FLOWMAP if isinstance(sampler, SparkARChunkFlowMap) else H3_CHUNK_EULER,
            "num_inference_steps": sampler.num_steps,
            "eval_sampler": sampler.details(),
        }
    if history != "self":
        metadata["diag_history"] = history
    steps = sampler.num_steps if sampler is not None else int(config["validation"]["num_inference_steps"])
    return SparkARGenerationSettings(steps, metadata, sampler, history)


def validation_generation_settings(config: Mapping[str, Any], *, history: str | None = None) -> SparkARGenerationSettings:
    return h3_generation_settings(config, "validation", history=history)


def h3_chunk_euler_rollout_av(
    *,
    student: Any,
    inputs: Any,
    video_noise: Any,
    audio_noise: Any,
    sampler: SparkARChunkEuler,
    finite_guard: Any = None,
    history_video: Any = None,
    history_audio: Any = None,
) -> tuple[Any, Any]:
    import torch

    from .sgf_attention_av import SparkARRawAVKVCache
    from .sgf_rollout_av import ROLLOUT_LATENTS, av_rollout_forward
    from .torch_flow import check_finite, euler_step

    if video_noise.shape[2] != ROLLOUT_LATENTS or audio_noise.shape[-1] != inputs.plan.num_audio_latents:
        raise ValueError("H3 AV rollout noise differs from the 50-latent rollout plan")
    device = video_noise.device
    video_grid, audio_grid = sampler.schedules(device=device)
    one = torch.ones((), device=device)
    cache = SparkARRawAVKVCache()
    videos, audios = [], []
    try:
        with torch.no_grad():
            for chunk in range(inputs.num_chunks):
                video = video_noise[:, :, 5 * chunk : 5 * chunk + 5]
                audio = audio_noise.index_select(3, inputs.chunk_latents(chunk))
                for step in range(sampler.num_steps):
                    video_t, audio_t = video_grid.timesteps[step], audio_grid.timesteps[step]
                    video_velocity, audio_velocity = av_rollout_forward(
                        student, inputs, chunk, video, audio, video_t, audio_t, cache
                    )
                    video = euler_step(
                        video, video_velocity, video_t, video_grid.sigmas[step], video_grid.sigmas[step + 1]
                    )
                    audio = euler_step(
                        audio, audio_velocity, audio_t, audio_grid.sigmas[step], audio_grid.sigmas[step + 1]
                    )
                    check_finite(
                        video, audio, label=f"H3 chunk Euler chunk={chunk}, step={step}", guard=finite_guard
                    )
                videos.append(video)
                audios.append(audio)
                video, audio = _commit_inputs(inputs, chunk, video, audio, history_video, history_audio)
                commit_video, commit_audio = av_rollout_forward(
                    student, inputs, chunk, video, audio, one, one, cache, commit=True
                )
                check_finite(
                    commit_video, commit_audio, label=f"H3 chunk Euler chunk={chunk}, commit", guard=finite_guard
                )
        return torch.cat(videos, dim=2), torch.cat(audios, dim=3)
    finally:
        cache.clear()


def h3_chunk_flowmap_rollout_av(
    *,
    student: Any,
    inputs: Any,
    video_noise: Any,
    audio_noise: Any,
    sampler: SparkARChunkFlowMap,
    finite_guard: Any = None,
    history_video: Any = None,
    history_audio: Any = None,
) -> tuple[Any, Any]:
    import torch

    from .sgf_attention_av import SparkARRawAVKVCache
    from .sgf_rollout_av import ROLLOUT_LATENTS, av_rollout_forward
    from .torch_flow import check_finite

    if video_noise.shape[2] != ROLLOUT_LATENTS or audio_noise.shape[-1] != inputs.plan.num_audio_latents:
        raise ValueError("H3 AV rollout noise differs from the 50-latent rollout plan")
    device = video_noise.device
    video_sigmas, audio_sigmas = sampler.sigmas()

    def time(sigma: float) -> Any:
        return torch.tensor(1.0 - sigma, device=device, dtype=torch.float32)

    one = torch.ones((), device=device)
    cache = SparkARRawAVKVCache()
    videos, audios = [], []
    try:
        with torch.no_grad():
            for chunk in range(inputs.num_chunks):
                video = video_noise[:, :, 5 * chunk : 5 * chunk + 5]
                audio = audio_noise.index_select(3, inputs.chunk_latents(chunk))
                for step in range(sampler.num_steps):
                    sv, sv_next = video_sigmas[step], video_sigmas[step + 1]
                    sa, sa_next = audio_sigmas[step], audio_sigmas[step + 1]
                    video_velocity, audio_velocity = av_rollout_forward(
                        student,
                        inputs,
                        chunk,
                        video,
                        audio,
                        time(sv),
                        time(sa),
                        cache,
                        video_r=time(sv_next),
                        audio_r=time(sa_next),
                    )
                    video = video + (sv - sv_next) * video_velocity.float()
                    audio = audio + (sa - sa_next) * audio_velocity.float()
                    check_finite(
                        video, audio, label=f"H3 chunk flow map chunk={chunk}, step={step}", guard=finite_guard
                    )
                videos.append(video)
                audios.append(audio)
                video, audio = _commit_inputs(inputs, chunk, video, audio, history_video, history_audio)
                commit_video, commit_audio = av_rollout_forward(
                    student, inputs, chunk, video, audio, one, one, cache, commit=True, video_r=one, audio_r=one
                )
                check_finite(
                    commit_video, commit_audio, label=f"H3 chunk flow map chunk={chunk}, commit", guard=finite_guard
                )
        return torch.cat(videos, dim=2), torch.cat(audios, dim=3)
    finally:
        cache.clear()


__all__ = [
    "H3_HISTORY_MODES",
    "check_history",
    "parse_histories",
    "parse_history",
    "validation_pass_label",
    "resolve_history",
    "SparkARChunkEuler",
    "SparkARChunkFlowMap",
    "h3_chunk_flowmap_rollout_av",
    "SparkARGenerationSettings",
    "h3_chunk_euler_rollout_av",
    "h3_generation_settings",
    "parse_eval_sampler",
    "validation_generation_settings",
]
