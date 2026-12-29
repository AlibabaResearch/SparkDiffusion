# Copyright 2026 SolarWM Contributors.
# Copyright (c) 2026 Alibaba Group Holding Limited. (modifications)
# SPDX-License-Identifier: Apache-2.0
# Modified from SolarWM: https://github.com/Junchao-cs/SolarWM (ce1da4e7705391eda8eeda6016c0fd3f614b975e).


from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from sparkstreamer.data import resolve_index_path
from sparkstreamer.errors import ConfigurationError

from .camera import h3_fused_prope_contract
from .codec import (
    H3_AUDIO_CONDITIONS,
    H3_AV_PREENCODE_VERSION,
    H3_PREENCODE_VERSION,
    H3_PREENCODE_VERSIONS,
)
from .geometry import validate_stage0p5_geometry
from .lora import H3_LORA_PARAMETERS_PER_RANK, H3_STAGE1R_SMOKE_LORA_RANK


H3_TRAINING_EXECUTION_PROFILE = "training_cpu_state_v1"
H3_STAGE1_INPUT_OFFLOAD_PROFILE = "stage1_cpu_input_offload_v1"
H3_CPU_STATE_PROFILES = (H3_TRAINING_EXECUTION_PROFILE, H3_STAGE1_INPUT_OFFLOAD_PROFILE)
H3_SGF_CPU_OFFLOAD_ROLES = ("teacher", "pcm_teacher")


def _execution_profile(train: Mapping[str, Any]) -> str:
    fsdp = train.get("fsdp", {})
    if not isinstance(fsdp, Mapping):
        raise ConfigurationError("train.fsdp must be a mapping")
    profile = fsdp.get("execution_profile", "released")
    if profile not in ("released", *H3_CPU_STATE_PROFILES):
        raise ConfigurationError("Unknown H3 training execution profile")
    if profile == H3_TRAINING_EXECUTION_PROFILE and train.get("stage") not in {"stage0p5", "stage1", "stage2"}:
        raise ConfigurationError("training_cpu_state_v1 is restricted to Stage0.5/1/2 training")
    if profile == H3_STAGE1_INPUT_OFFLOAD_PROFILE and train.get("stage") != "stage1":
        raise ConfigurationError("stage1_cpu_input_offload_v1 is restricted to Stage1 training")
    return profile


@dataclass(frozen=True)
class SparkARRunContract:

    action: str
    stage: str
    pixel_frames: int
    encoded_latents: int
    sequence_parallel_size: int
    adapter_rank: int
    camera_translation_transform: str
    data_input_mode: str


def _mapping(config: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = config.get(key)
    if not isinstance(value, Mapping):
        raise ConfigurationError(f"{key} must be a mapping")
    return value


def _required(mapping: Mapping[str, Any], key: str, path: str) -> Any:
    if key not in mapping:
        raise ConfigurationError(f"{path}.{key} is required")
    return mapping[key]


def _equal(mapping: Mapping[str, Any], key: str, expected: Any, path: str) -> None:
    observed = _required(mapping, key, path)
    if isinstance(expected, bool):
        matches = observed is expected
    elif isinstance(expected, int):
        matches = (
            isinstance(observed, int) and not isinstance(observed, bool) and observed == expected
        )
    elif isinstance(expected, float):
        matches = (
            isinstance(observed, (int, float))
            and not isinstance(observed, bool)
            and float(observed) == expected
        )
    else:
        matches = observed == expected
    if not matches:
        raise ConfigurationError(f"{path}.{key} must be {expected!r}, got {observed!r}")


def _positive_int(mapping: Mapping[str, Any], key: str, path: str) -> int:
    value = _required(mapping, key, path)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigurationError(f"{path}.{key} must be a positive integer")
    return value


def _number(mapping: Mapping[str, Any], key: str, path: str) -> float:
    value = _required(mapping, key, path)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{path}.{key} must be numeric")
    return float(value)


def _close(mapping: Mapping[str, Any], key: str, expected: float, path: str) -> None:
    observed = _number(mapping, key, path)
    if abs(observed - expected) > 1e-12:
        raise ConfigurationError(f"{path}.{key} must be {expected}, got {observed}")


def _nonempty_path(mapping: Mapping[str, Any], key: str, path: str) -> str:
    value = _required(mapping, key, path)
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"{path}.{key} must be a non-empty path")
    return value


def _validate_model(
    model: Mapping[str, Any],
    *,
    action: str,
    input_mode: str,
    stage: str = "stage0p5",
    stage1r: bool = False,
) -> None:
    if "checkpoint_digest" in model:
        raise ConfigurationError(
            "model does not support removed content-digest fields: ['checkpoint_digest']"
        )
    family = str(_required(model, "family", "model")).strip().lower()
    if family not in {"minimax_h3", "minimax-h3"}:
        raise ConfigurationError(f"model.family must select MiniMax-H3, got {family!r}")
    _nonempty_path(model, "checkpoint_path", "model")
    if action == "preencode":
        codec_identity = str(_required(model, "codec_identity", "model")).strip()
        if not codec_identity:
            raise ConfigurationError("model.codec_identity must be non-empty")
    for key, expected in (
        ("architecture", "minimax-h3-33b"),
        ("torch_dtype", "bfloat16"),
        ("camera_attention_mode", "fused_prope"),
        ("camera_translation_transform", "logd4"),
        ("camera_intrinsics_mode", "wan_fixed"),
    ):
        _equal(model, key, expected, "model")
    for key, expected in (
        ("attention_head_dim", 128),
        ("camera_prope_head_dim_start", 96),
        ("camera_prope_head_dim_end", 128),
        ("latent_channels", 24),
        ("latent_height", 48),
        ("latent_width", 84),
        ("rows_per_latent", 1008),
        ("num_frames_per_block", 5),
        ("max_prior_clean_chunks", 5),
    ):
        _equal(model, key, expected, "model")
    if action == "preencode":
        return
    for key, expected in (
        ("training_mode", "lora"),
        ("transformer_subfolder", "transformer"),
        ("transformer_device_map", None),
        ("attention_backend", "flex" if stage in {"stage1", "stage2"} else "flash"),
        ("load_conditioners", False),
    ):
        _equal(model, key, expected, "model")
    adapter = _mapping(model, "adapter")
    rank = 384
    if stage1r and adapter.get("rank") == H3_STAGE1R_SMOKE_LORA_RANK:
        rank = H3_STAGE1R_SMOKE_LORA_RANK
    for key, expected in (
        ("type", "lora"),
        ("target", "block_qkvo_ffn"),
        ("rank", rank),
        ("alpha", rank),
        ("dropout", 0.0),
        ("bias", "none"),
        ("dtype", "bfloat16"),
        ("expected_target_linear_modules", 312),
        ("expected_trainable_parameters", H3_LORA_PARAMETERS_PER_RANK * rank),
    ):
        _equal(adapter, key, expected, "model.adapter")


def _chunk_causal_audio(train: Mapping[str, Any], stage: str) -> bool:

    return stage in ("stage1", "stage2") and train.get("audio_layout", "prefix") == "chunk_causal"


H3_STAGE0P5_AV_FINETUNE_VERSION = "h3-stage0p5-av-finetune.v1"
H3_STAGE0P5_AV_SCRATCH_VERSION = "h3-stage0p5-av-scratch.v1"
H3_STAGE0P5_AV_MODES = ("stage0p5_av_finetune", "stage0p5_av_scratch")
H3_STAGE0P5_AV_MAX_LEARNING_RATE = 1e-4
H3_STAGE0P5_AV_MAX_ACCUMULATION = 64
H3_STAGE0P5_AV_DECAY_RANGE = (0.5, 0.9999)
H3_STAGE0P5_AV_MAX_EMA_RESIDUAL = 0.05


def h3_stage0p5_av_mode(train: Mapping[str, Any]) -> str | None:

    enabled = [key for key in H3_STAGE0P5_AV_MODES if train.get(key, False) is True]
    return enabled[0] if enabled else None


def _stage0p5_av_mode(config: Mapping[str, Any], *, action: str, stage: str) -> str | None:
    train = _mapping(config, "train")
    present = [key for key in H3_STAGE0P5_AV_MODES if key in train]
    if not present:
        return None
    if action != "train" or stage != "stage0p5":
        raise ConfigurationError(
            f"train.{present[0]} is a Stage0.5 training key; remove it from this config"
        )
    for key in present:
        if not isinstance(train[key], bool):
            raise ConfigurationError(f"train.{key} must be a boolean")
    enabled = [key for key in present if train[key]]
    if not enabled:
        return None
    if len(enabled) > 1:
        raise ConfigurationError("train.stage0p5_av_finetune and train.stage0p5_av_scratch exclude each other")
    key = enabled[0]
    version = str(_mapping(config, "data").get("preencode_version"))
    if version != H3_AV_PREENCODE_VERSION:
        raise ConfigurationError(f"train.{key} requires data.preencode_version={H3_AV_PREENCODE_VERSION}")
    if h3_audio_condition(train, preencode_version=version) != "data":
        raise ConfigurationError(f"train.{key} requires train.audio_condition=data")
    weight = _number(train, "audio_loss_weight", "train")
    if not math.isfinite(weight) or weight <= 0:
        raise ConfigurationError(f"train.{key} requires a positive train.audio_loss_weight")
    initialization = _mapping(config, "checkpoint").get("initialization")
    if key == "stage0p5_av_finetune":
        if not isinstance(initialization, Mapping) or "student" not in initialization:
            raise ConfigurationError(
                "train.stage0p5_av_finetune continues a Stage0.5 adapter: set checkpoint.initialization.student"
            )
    elif initialization:
        raise ConfigurationError(
            "train.stage0p5_av_scratch trains a fresh LoRA on the H3 base: remove checkpoint.initialization"
        )
    return key


def _validate_data(
    data: Mapping[str, Any], *, action: str, stage: str = "stage0p5", chunk_causal_audio: bool = False
) -> str:
    input_mode = str(_required(data, "input_mode", "data")).strip().lower()
    allowed = {"raw"} if action == "preencode" else {"preencoded"}
    if input_mode not in allowed:
        raise ConfigurationError(
            f"MiniMax-H3 {action} data.input_mode must be one of {sorted(allowed)!r}; "
            f"got {input_mode!r}"
        )
    transport = _mapping(data, "transport")
    kind = str(_required(transport, "kind", "data.transport")).strip().lower()
    if kind not in {"local", "gcs"}:
        raise ConfigurationError("data.transport.kind must be local or gcs")
    root = _nonempty_path(transport, "root", "data.transport")
    if kind == "local":
        if not root.startswith("/"):
            raise ConfigurationError("local data.transport.root must be absolute")
        if data.get("index_root") is not None:
            index_root = _nonempty_path(data, "index_root", "data")
            if not index_root.startswith("/"):
                raise ConfigurationError("data.index_root must be absolute")
    else:
        if not root.startswith("gs://"):
            raise ConfigurationError("gcs data.transport.root must be a gs:// URI")
        cache_dir = _nonempty_path(transport, "cache_dir", "data.transport")
        if not cache_dir.startswith("/"):
            raise ConfigurationError("data.transport.cache_dir must be absolute")
        if _number(transport, "cache_max_gib", "data.transport") <= 0:
            raise ConfigurationError("data.transport.cache_max_gib must be positive")
        index_root = _nonempty_path(data, "index_root", "data")
        if not index_root.startswith("/"):
            raise ConfigurationError(
                "gcs transport requires absolute data.index_root for staged controls"
            )
    index_fields = ("index",) if action == "preencode" else ("train_index", "test_index")
    for field in index_fields:
        _nonempty_path(data, field, "data")
        try:
            resolve_index_path(data, field)
        except Exception as exc:
            raise ConfigurationError(f"cannot resolve data.{field}: {exc}") from exc
    for key, expected in (
        ("pixel_frames", 158),
        ("encoded_latents", 47),
        ("train_target_latents", 45 if stage == "stage1" else 47),
        ("height", 768),
        ("width", 1344),
        ("latent_channels", 24),
        ("latent_height", 48),
        ("latent_width", 84),
        ("frame_sampling", "contiguous"),
        ("source_fps_policy", "audit_only"),
        ("random_start", False),
        ("resolution_label", "default"),
    ):
        _equal(data, key, expected, "data")
    _close(data, "max_relative_translation", 20.0, "data")
    _close(data, "max_camera_absolute_value", 20.0, "data")
    validate_stage0p5_geometry(
        pixel_frames=int(data["pixel_frames"]),
        encoded_latents=int(data["encoded_latents"]),
        height=int(data["height"]),
        width=int(data["width"]),
        latent_channels=int(data["latent_channels"]),
        latent_height=int(data["latent_height"]),
        latent_width=int(data["latent_width"]),
    )
    if action == "train":
        workers = data.get("num_workers", 1)
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
            raise ConfigurationError("data.num_workers must be a positive integer")
        if data.get("prefetch_factor") is not None:
            prefetch = data["prefetch_factor"]
            if isinstance(prefetch, bool) or not isinstance(prefetch, int) or prefetch < 1:
                raise ConfigurationError("data.prefetch_factor must be a positive integer")
        shard_prefetch = data.get("gcs_prefetch_shards", 0)
        if (
            isinstance(shard_prefetch, bool)
            or not isinstance(shard_prefetch, int)
            or shard_prefetch < 0
        ):
            raise ConfigurationError("data.gcs_prefetch_shards must be a non-negative integer")
    if input_mode == "preencoded":
        version = _required(data, "preencode_version", "data")
        if version not in H3_PREENCODE_VERSIONS:
            raise ConfigurationError(
                f"data.preencode_version must be one of {list(H3_PREENCODE_VERSIONS)!r}, "
                f"got {version!r}"
            )
        if version == H3_AV_PREENCODE_VERSION and stage != "stage0p5" and not chunk_causal_audio:
            raise ConfigurationError(
                f"data.preencode_version={H3_AV_PREENCODE_VERSION} (per-sample audio) is "
                "currently supported only for H3 Stage0.5 and Stage1-R with "
                "train.audio_layout=chunk_causal"
            )
        silent_v1_rows = data.get("silent_v1_rows", False)
        if not isinstance(silent_v1_rows, bool):
            raise ConfigurationError("data.silent_v1_rows must be a boolean")
        if silent_v1_rows and version != H3_AV_PREENCODE_VERSION:
            raise ConfigurationError(
                f"data.silent_v1_rows reads h3.158f.v1 rows inside an {H3_AV_PREENCODE_VERSION} run"
            )
        _equal(data, "dataset_name", "h3_preencoded_wds", "data")
        _nonempty_path(data, "silence_latents_path", "data")
        _nonempty_path(data, "encoder_contract_path", "data")
    else:
        _equal(data, "fixed_start_from_index", True, "data")
    return input_mode


def _validate_route(train: Mapping[str, Any]) -> None:
    from sparkstreamer.config.routes import Route, supported_routes

    route = Route(
        "minimax_h3",
        str(train.get("stage", "")),
        str(train.get("causal_mode", "")),
        str(train.get("objective", "")),
        str(train.get("objective_variant", "")),
    )
    if route not in supported_routes():
        raise ConfigurationError(f"unsupported H3 training route {route.key}")
    if "crossdistill" in train and route.stage != "stage2":
        raise ConfigurationError("train.crossdistill is Stage2-only")
    if "causal_cd" in train and route.objective != "causal_cd":
        raise ConfigurationError("train.causal_cd requires train.objective=causal_cd")
    if "audio_dmd" in train and route.stage != "stage2":
        raise ConfigurationError("train.audio_dmd is Stage2-only")
    if "qat" in train:
        from .qat import SparkARQATConfig

        if route.stage == "stage0p5":
            raise ConfigurationError("train.qat is Stage1/Stage2-only")
        try:
            SparkARQATConfig.from_mapping(train["qat"])
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(str(exc)) from exc
        if "crossdistill" in train and train.get("fsdp", {}).get("pcm_teacher_placement") == "shared_base":
            raise ConfigurationError("train.qat does not support pcm_teacher_placement=shared_base")
    if route.stage == "stage1" and route.objective == "flow_matching":
        from .flow_matching_loss import SparkARFlowMatchingConfig

        for key in (
            "anyflow_gate",
            "deltatime_type",
            "finite_difference_epsilon",
            "diffusion_ratio",
            "consistency_ratio",
            "weight_type",
        ):
            if key in train:
                raise ConfigurationError(f"train.{key} is AnyFlow-only; Stage1-R flow matching has no r input")
        flow_matching = train.get("flow_matching", {})
        if not isinstance(flow_matching, Mapping):
            raise ConfigurationError("train.flow_matching must be a mapping")
        try:
            SparkARFlowMatchingConfig.from_mapping(flow_matching)
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(str(exc)) from exc
    elif route.stage == "stage1" and route.objective == "causal_cd":
        from .causal_cd_config import SparkARCausalCDConfig

        for key in (
            "anyflow_gate",
            "deltatime_type",
            "finite_difference_epsilon",
            "diffusion_ratio",
            "consistency_ratio",
            "weight_type",
            "flow_matching",
            "anyflow_av",
        ):
            if key in train:
                raise ConfigurationError(f"train.{key} does not apply to train.objective=causal_cd")
        try:
            SparkARCausalCDConfig.from_mapping(train.get("causal_cd"))
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(str(exc)) from exc
    elif route.stage == "stage1":
        if "flow_matching" in train:
            raise ConfigurationError("train.flow_matching is the flow_matching objective's; AnyFlow ignores it")
        for key, expected in (
            ("anyflow_gate", 0.25),
            ("deltatime_type", "r"),
            ("finite_difference_epsilon", 5.0),
            ("diffusion_ratio", 0.5),
            ("consistency_ratio", 0.25),
            ("weight_type", "gaussian"),
        ):
            _equal(train, key, expected, "train")
    elif route.stage == "stage2":
        if "crossdistill" in train:
            from .crossdistill_config import SparkARCrossDistillConfig

            if not isinstance(train["crossdistill"], Mapping):
                raise ConfigurationError("train.crossdistill must be a mapping")
            try:
                SparkARCrossDistillConfig.from_mapping(train["crossdistill"])
            except (TypeError, ValueError) as exc:
                raise ConfigurationError(str(exc)) from exc
        from .audio_dmd import H3_SILENCE_SCORE_POLICY, H3_STUDENT_AUDIO_SCORE_POLICY, SparkARAudioDMDConfig

        if "audio_dmd" in train:
            try:
                SparkARAudioDMDConfig.from_mapping(train["audio_dmd"])
            except (TypeError, ValueError) as exc:
                raise ConfigurationError(str(exc)) from exc
        policy = H3_STUDENT_AUDIO_SCORE_POLICY if "audio_dmd" in train else H3_SILENCE_SCORE_POLICY
        for key, expected in (
            ("num_denoising_steps", 4),
            ("per_rank_exit_step", True),
            ("last_step_only", False),
            ("match_context", True),
            ("cache_mode", "exit"),
            ("tail_camera_policy", "repeat_last_latent"),
            ("audio_condition_policy", policy),
            ("score_min_sigma", 0.02),
            ("score_max_sigma", 0.98),
        ):
            _equal(train, key, expected, "train")
        ratio = _required(train, "critic_updates_per_student", "train")
        if isinstance(ratio, bool) or not isinstance(ratio, int) or ratio < 1:
            raise ConfigurationError("train.critic_updates_per_student must be an integer >= 1")


def h3_audio_condition(train: Mapping[str, Any], *, preencode_version: str) -> str:

    default = "data" if preencode_version == H3_AV_PREENCODE_VERSION else "silence"
    return train.get("audio_condition", default)


def _validate_audio_loss_weight(
    train: Mapping[str, Any], *, stage: str, preencode_version: str
) -> None:

    audio_visual = preencode_version == H3_AV_PREENCODE_VERSION and (
        stage == "stage0p5" or _chunk_causal_audio(train, stage)
    )
    condition = h3_audio_condition(train, preencode_version=preencode_version)
    if condition not in H3_AUDIO_CONDITIONS:
        raise ConfigurationError(
            f"train.audio_condition must be one of {list(H3_AUDIO_CONDITIONS)!r}, got {condition!r}"
        )
    if condition == "data" and not audio_visual:
        raise ConfigurationError(
            "train.audio_condition=data requires Stage0.5 with "
            f"data.preencode_version={H3_AV_PREENCODE_VERSION}"
        )
    if audio_visual:
        weight = _number(train, "audio_loss_weight", "train")
        if not math.isfinite(weight) or weight < 0:
            raise ConfigurationError("train.audio_loss_weight must be finite and non-negative")
        if weight > 0 and condition != "data":
            raise ConfigurationError(
                "a non-zero train.audio_loss_weight requires train.audio_condition=data"
            )
        return
    try:
        _equal(train, "audio_loss_weight", 0.0, "train")
    except ConfigurationError as exc:
        raise ConfigurationError(
            f"{exc}; a non-zero audio loss requires Stage0.5 with "
            f"data.preencode_version={H3_AV_PREENCODE_VERSION}"
        ) from exc


def _validate_training(
    train: Mapping[str, Any],
    distributed: Mapping[str, Any],
    *,
    preencode_version: str = H3_PREENCODE_VERSION,
    stage0p5_av: bool = False,
) -> None:
    stage = str(train["stage"])
    sgf = stage == "stage2"
    cpu_state = _execution_profile(train) in H3_CPU_STATE_PROFILES
    fsdp = _mapping(train, "fsdp")
    offload_blocks = fsdp.get("activation_input_offload_blocks", 0)
    stage2_input_offload = sgf and "activation_input_offload_blocks" in fsdp
    if _execution_profile(train) == H3_STAGE1_INPUT_OFFLOAD_PROFILE or stage2_input_offload:
        if isinstance(offload_blocks, bool) or not isinstance(offload_blocks, int) or not 1 <= offload_blocks <= 50:
            raise ConfigurationError("Stage1 input offload requires 1–50 explicit transformer blocks")
        _equal(fsdp, "activation_checkpointing", True, "train.fsdp")
    elif offload_blocks != 0 or isinstance(offload_blocks, bool):
        raise ConfigurationError(
            "activation input offload requires stage1_cpu_input_offload_v1 or Stage2 training_cpu_state_v1"
        )
    pin = fsdp.get("activation_input_pin_memory", True)
    if not isinstance(pin, bool) or ("activation_input_pin_memory" in fsdp and not offload_blocks):
        raise ConfigurationError("train.fsdp.activation_input_pin_memory is a boolean for activation input offload")
    if cpu_state:
        _equal(distributed, "world_size", 4, "distributed")
        if not sgf:
            _equal(train, "global_batch_size", 2, "train")
        _equal(_mapping(train, "optimizer"), "state_device", "cpu", "train.optimizer")
        _equal(_mapping(train, "fsdp"), "prefetch", False, "train.fsdp")
    else:
        if _mapping(train, "optimizer").get("state_device", "cuda") not in {"cuda", "cpu"}:
            raise ConfigurationError("train.optimizer.state_device must be 'cuda' or 'cpu'")
        if "prefetch" in _mapping(train, "fsdp"):
            _equal(_mapping(train, "fsdp"), "prefetch", True, "train.fsdp")
    stage1r = stage == "stage1" and train.get("stage1_attention", "mask") == "segmented"
    node_shards = stage1r and "frozen_base_shard_size" in fsdp
    if node_shards:
        _positive_int(fsdp, "frozen_base_shard_size", "train.fsdp")
    if stage in {"stage0p5", "stage1"}:
        if "frozen_base_shard_size" in fsdp and not node_shards:
            raise ConfigurationError("Stage0.5/1 must retain native logical-DP FULL_SHARD")
        for key, expected in (("cpu_offload", False), ("cpu_offload_roles", [])):
            if key in fsdp:
                _equal(fsdp, key, expected, "train.fsdp")
    if sgf:
        if "cpu_offload" in fsdp:
            _equal(fsdp, "cpu_offload", False, "train.fsdp")
        roles = fsdp.get("cpu_offload_roles", [])
        if (
            not isinstance(roles, list)
            or len(set(roles)) != len(roles)
            or not set(roles) <= set(H3_SGF_CPU_OFFLOAD_ROLES)
        ):
            raise ConfigurationError(
                f"train.fsdp.cpu_offload_roles must list distinct frozen roles from {list(H3_SGF_CPU_OFFLOAD_ROLES)}"
            )
        if "pcm_teacher" in roles and "crossdistill" not in train:
            raise ConfigurationError("train.fsdp.cpu_offload_roles names pcm_teacher without train.crossdistill")
        placement = fsdp.get("pcm_teacher_placement", "separate")
        if placement not in {"separate", "shared_base"} or (
            "pcm_teacher_placement" in fsdp and "crossdistill" not in train
        ):
            raise ConfigurationError(
                "train.fsdp.pcm_teacher_placement must be separate or shared_base, with train.crossdistill"
            )
        if placement == "shared_base" and "pcm_teacher" in roles:
            raise ConfigurationError("a shared-base pcm_teacher has no base of its own to offload")
    if stage1r or sgf or stage0p5_av:
        _positive_int(train, "gradient_accumulation_steps", "train")
    if stage0p5_av and int(train["gradient_accumulation_steps"]) > H3_STAGE0P5_AV_MAX_ACCUMULATION:
        raise ConfigurationError(
            f"train.gradient_accumulation_steps must be at most {H3_STAGE0P5_AV_MAX_ACCUMULATION}"
        )
    for key, expected in (
        ("precision", "bfloat16"),
        ("micro_batch_size", 1),
        *(() if stage1r or sgf or stage0p5_av else (("gradient_accumulation_steps", 1),)),
        ("video_timestep_shift", 12.0),
        ("audio_timestep_shift", 3.0),
        ("keyframe_noise_augmentation", 0.999),
    ):
        _equal(train, key, expected, "train")
    _validate_audio_loss_weight(train, stage=stage, preencode_version=preencode_version)
    optimizer = _mapping(train, "optimizer")
    for key, expected in (
        ("name", "fp32_master_adamw"),
        *(() if stage0p5_av else (("learning_rate", {"stage0p5": 1e-4, "stage1": 3e-5, "stage2": 2e-6}[stage]),)),
        *(
            ()
            if stage1r or stage0p5_av
            else (("warmup_steps", {"stage0p5": 500, "stage1": 1000, "stage2": 0}[stage]),)
        ),
    ):
        _equal(optimizer, key, expected, "train.optimizer")
    if stage0p5_av:
        for key, expected in (("epsilon", 1.0e-8), ("weight_decay", 0.01), ("gradient_clip", 1.0)):
            _close(optimizer, key, expected, "train.optimizer")
        if optimizer.get("betas") != [0.9, 0.95]:
            raise ConfigurationError("train.optimizer.betas must be [0.9, 0.95]")
        learning_rate = _number(optimizer, "learning_rate", "train.optimizer")
        if not math.isfinite(learning_rate) or not 0 < learning_rate <= H3_STAGE0P5_AV_MAX_LEARNING_RATE:
            raise ConfigurationError(
                "train.optimizer.learning_rate must be in (0, 1e-4] for Stage0.5-AV"
            )
        steps = _positive_int(train, "max_steps", "train")
        warmup = optimizer.get("warmup_steps")
        if isinstance(warmup, bool) or not isinstance(warmup, int) or not 0 <= warmup < steps:
            raise ConfigurationError("train.optimizer.warmup_steps must be an integer in [0, max_steps)")
        ratio = _number(optimizer, "min_lr_ratio", "train.optimizer")
        if not 0 <= ratio <= 1:
            raise ConfigurationError("train.optimizer.min_lr_ratio must be in [0, 1]")
    if stage1r:
        warmup = optimizer.get("warmup_steps")
        if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
            raise ConfigurationError("train.optimizer.warmup_steps must be a non-negative integer")
    if stage != "stage0p5":
        for key, expected in (
            ("betas", [0.0, 0.999] if sgf else [0.9, 0.95]),
            ("epsilon", 1e-8),
            ("weight_decay", 0.0 if sgf else 0.01),
            ("gradient_clip", 10.0 if sgf else 1.0),
            ("min_lr_ratio", 1.0 if sgf else 0.1),
        ):
            _equal(optimizer, key, expected, "train.optimizer")
    if sgf:
        critic = _mapping(train, "critic_optimizer")
        for key, value in optimizer.items():
            _equal(critic, key, 4e-7 if key == "learning_rate" else value, "train.critic_optimizer")
    fsdp = _mapping(train, "fsdp")
    for key, expected in (
        ("sharding_strategy", "HYBRID_SHARD" if sgf or node_shards else "FULL_SHARD"),
        ("activation_checkpointing", True),
        ("preserve_checkpoint_dtype", True),
        ("param_dtype", None),
        ("reduce_dtype", "float32"),
        ("buffer_dtype", None),
    ):
        _equal(fsdp, key, expected, "train.fsdp")

    world_size = _positive_int(distributed, "world_size", "distributed")
    sequence_parallel = _positive_int(distributed, "sequence_parallel_size", "distributed")
    _equal(distributed, "rank_partition", "node_shard", "distributed")
    _equal(distributed, "context_parallel_size", 1, "distributed")
    _equal(distributed, "sp_peers_share_sample", True, "distributed")
    _equal(distributed, "sp_peers_share_rng", True, "distributed")
    if stage1r:
        if sequence_parallel not in (2, 4):
            raise ConfigurationError("H3 Stage1-R requires sequence_parallel_size 2 or 4")
    elif sequence_parallel != (4 if sgf else 2):
        raise ConfigurationError(f"H3 {stage} requires sequence_parallel_size={4 if sgf else 2}")
    if sgf:
        if _positive_int(fsdp, "frozen_base_shard_size", "train.fsdp") not in {4, 8}:
            raise ConfigurationError("H3 Stage2 train.fsdp.frozen_base_shard_size must be 4 or 8 (GPUs per node)")
    if world_size % sequence_parallel:
        raise ConfigurationError("distributed.world_size must be divisible by SP size")
    computed_global_batch = (
        world_size
        // sequence_parallel
        * int(train["micro_batch_size"])
        * int(train["gradient_accumulation_steps"])
    )
    if computed_global_batch != int(train["global_batch_size"]):
        raise ConfigurationError(
            "global batch mismatch: (world_size / SP) * micro_batch * grad_accum "
            f"is {computed_global_batch}, configured {train['global_batch_size']}; "
            "adjust train.gradient_accumulation_steps when changing distributed.world_size"
        )


def _validate_validation(
    validation: Mapping[str, Any], *, action: str, stage: str = "stage0p5", chunk_causal_audio: bool = False
) -> None:
    generate_audio = validation.get("generate_audio", False)
    if not isinstance(generate_audio, bool):
        raise ConfigurationError("validation.generate_audio must be boolean")
    if generate_audio and action not in {"infer", "train"}:
        raise ConfigurationError(
            "validation.generate_audio requires H3 inference or training validation"
        )
    if generate_audio and stage != "stage0p5" and not chunk_causal_audio:
        raise ConfigurationError(
            "validation.generate_audio is currently supported only for H3 Stage0.5 "
            "and Stage1-R with train.audio_layout=chunk_causal"
        )
    _positive_int(validation, "sample_count", "validation")
    for name in ("selection_seed", "noise_seed"):
        value = _required(validation, name, "validation")
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ConfigurationError(f"validation.{name} must be a non-negative integer")
    for key, expected in (
        ("pixel_frames", 158),
        ("latent_frames", 47),
        ("fps", 24),
        ("num_inference_steps", 30 if stage == "stage0p5" else 4),
        ("passes", ["live", "ema"]),
    ):
        if key == "num_inference_steps" and "eval_sampler" in validation:
            continue
        if key == "passes" and chunk_causal_audio and validation.get(key) == ["live"]:
            continue
        _equal(validation, key, expected, "validation")
    _validate_validation_eval_sampler(validation, stage=stage, chunk_causal_audio=chunk_causal_audio)
    _validate_validation_history(validation, stage=stage, chunk_causal_audio=chunk_causal_audio, action=action)
    every = validation.get("generate_every_validations", 1)
    if isinstance(every, bool) or not isinstance(every, int) or every < 1:
        raise ConfigurationError("validation.generate_every_validations must be a positive integer")
    smoke_step = _required(validation, "smoke_step", "validation")
    if isinstance(smoke_step, bool) or not isinstance(smoke_step, int) or smoke_step < 0:
        raise ConfigurationError("validation.smoke_step must be a non-negative integer")
    _close(validation, "max_relative_translation", 20.0, "validation")
    _close(validation, "max_camera_absolute_value", 20.0, "validation")


def _validate_loss_camera(
    validation: Mapping[str, Any], train: Mapping[str, Any], *, action: str, stage: str, chunk_causal_audio: bool
) -> None:

    if "loss_camera_conditions" not in validation and "loss_camera_chunks" not in validation:
        return
    if not (
        action == "train"
        and stage == "stage1"
        and chunk_causal_audio
        and train.get("stage1_attention", "mask") == "segmented"
    ):
        raise ConfigurationError(
            "validation.loss_camera_conditions/loss_camera_chunks apply only to training validation of "
            "chunk-causal segmented Stage1-(R-)AV (train.stage1_attention: segmented)"
        )
    from .stage1_camera_validation import parse_loss_camera

    try:
        parse_loss_camera(validation)
    except ValueError as exc:
        raise ConfigurationError(str(exc)) from exc


def _validate_validation_history(
    validation: Mapping[str, Any], *, stage: str, chunk_causal_audio: bool, action: str = "train"
) -> None:

    if "history" not in validation:
        return
    from .eval_sampler import parse_histories

    try:
        modes = parse_histories({"validation": validation})
    except ValueError as exc:
        raise ConfigurationError(str(exc)) from exc
    for value in modes:
        if value != "self" and not (chunk_causal_audio and validation.get("generate_audio", False) is True):
            raise ConfigurationError(
                f"validation.history: {value} applies only to chunk-causal Stage1-(R-)AV / Stage2 "
                "with validation.generate_audio: true"
            )
    if len(modes) > 1 and action != "train":
        raise ConfigurationError(
            "validation.history lists several modes only for training validation; `sparkstreamer infer` samples one "
            "(scripts/sparkstreamer/eval_checkpoints.py samples saved checkpoints in several)"
        )


def _validate_validation_eval_sampler(
    validation: Mapping[str, Any], *, stage: str, chunk_causal_audio: bool
) -> None:

    if "eval_sampler" not in validation:
        return
    if not (stage == "stage1" and chunk_causal_audio and validation.get("generate_audio", False) is True):
        raise ConfigurationError(
            "validation.eval_sampler applies only to chunk-causal Stage1-(R-)AV with validation.generate_audio: true"
        )
    from .eval_sampler import parse_eval_sampler

    block = validation["eval_sampler"]
    if isinstance(block, Mapping) and block.get("name") == "chunk_flowmap":
        raise ConfigurationError("validation.eval_sampler supports chunk_euler only")
    try:
        sampler = parse_eval_sampler({"validation": validation}, "validation")
    except ValueError as exc:
        raise ConfigurationError(str(exc)) from exc
    steps = validation.get("num_inference_steps")
    if steps != sampler.num_steps or isinstance(steps, bool):
        raise ConfigurationError(
            f"validation.num_inference_steps must equal validation.eval_sampler.num_steps ({sampler.num_steps})"
        )


def _validate_eval_sampler(config: Mapping[str, Any], *, action: str, stage: str) -> None:

    inference = config.get("inference", {})
    if "eval_sampler" not in inference:
        return
    train = config.get("train") or {}
    validation = config.get("validation") or {}
    if not (
        action == "infer"
        and stage == "stage1"
        and train.get("stage1_attention", "mask") == "segmented"
        and train.get("audio_layout", "prefix") == "chunk_causal"
        and validation.get("generate_audio", False) is True
    ):
        raise ConfigurationError(
            "inference.eval_sampler applies only to `sparkstreamer infer` of chunk-causal "
            "Stage1-(R-)AV with validation.generate_audio: true"
        )
    from .eval_sampler import SparkARChunkFlowMap, parse_eval_sampler

    try:
        sampler = parse_eval_sampler(config)
    except ValueError as exc:
        raise ConfigurationError(str(exc)) from exc
    if isinstance(sampler, SparkARChunkFlowMap) and not (
        train.get("objective") == "anyflow_forward_map"
        and (train.get("anyflow_av") or {}).get("coupling") == "joint"
    ):
        raise ConfigurationError(
            "inference.eval_sampler chunk_flowmap requires anyflow_forward_map with train.anyflow_av.coupling: joint"
        )


H3_STAGE0P5_LOSS_KEYS = frozenset(
    {
        "noise_levels",
        "audio_noise_levels",
        "audio_conditions",
        "camera_conditions",
        "passes",
        "disable_prope",
        "skip_generation",
    }
)


def _sigma_list(value: Any, name: str) -> list[float]:
    if (
        not isinstance(value, list)
        or not value
        or any(isinstance(s, bool) or not isinstance(s, (int, float)) or not 0 < s < 1 for s in value)
    ):
        raise ConfigurationError(f"validation.stage0p5_loss.{name} must be a non-empty list in (0, 1)")
    if len({float(s) for s in value}) != len(value):
        raise ConfigurationError(f"validation.stage0p5_loss.{name} must not repeat a level")
    return [float(s) for s in value]


def _validate_stage0p5_loss(config: Mapping[str, Any], *, action: str, stage: str) -> None:

    validation = config.get("validation", {})
    if not isinstance(validation, Mapping) or "stage0p5_loss" not in validation:
        return
    if action != "train" or stage != "stage0p5":
        raise ConfigurationError("validation.stage0p5_loss is a Stage0.5 training key")
    loss = validation["stage0p5_loss"]
    if not isinstance(loss, Mapping):
        raise ConfigurationError("validation.stage0p5_loss must be a mapping")
    unknown = sorted(set(loss) - H3_STAGE0P5_LOSS_KEYS)
    if unknown:
        raise ConfigurationError(f"validation.stage0p5_loss.{unknown[0]} is not a known key")
    levels = _sigma_list(loss.get("noise_levels"), "noise_levels")
    if "audio_noise_levels" in loss:
        audio_levels = _sigma_list(loss["audio_noise_levels"], "audio_noise_levels")
        if len(audio_levels) != len(levels):
            raise ConfigurationError(
                "validation.stage0p5_loss.audio_noise_levels must pair with noise_levels"
            )
    version = str(_mapping(config, "data").get("preencode_version", H3_PREENCODE_VERSION))
    default = [h3_audio_condition(_mapping(config, "train"), preencode_version=version)]
    conditions = loss.get("audio_conditions", default)
    if (
        not isinstance(conditions, list)
        or not conditions
        or len(set(map(str, conditions))) != len(conditions)
        or not set(map(str, conditions)) <= {"data", "silence"}
    ):
        raise ConfigurationError(
            "validation.stage0p5_loss.audio_conditions must be distinct values of data, silence"
        )
    if "data" in conditions and version != H3_AV_PREENCODE_VERSION:
        raise ConfigurationError(
            f"validation.stage0p5_loss audio condition data requires {H3_AV_PREENCODE_VERSION}"
        )
    cameras = loss.get("camera_conditions", ["own"])
    if (
        not isinstance(cameras, list)
        or len(set(map(str, cameras))) != len(cameras)
        or "own" not in cameras
        or not set(map(str, cameras)) <= {"own", "static", "reversed"}
    ):
        raise ConfigurationError(
            "validation.stage0p5_loss.camera_conditions must be distinct values of own, static, "
            "reversed and include own"
        )
    passes = loss.get("passes", ["live", "ema"])
    if (
        not isinstance(passes, list)
        or not passes
        or len(set(map(str, passes))) != len(passes)
        or not set(map(str, passes)) <= {"live", "ema"}
    ):
        raise ConfigurationError("validation.stage0p5_loss.passes must be distinct values of live, ema")
    for key in ("disable_prope", "skip_generation"):
        if not isinstance(loss.get(key, False), bool):
            raise ConfigurationError(f"validation.stage0p5_loss.{key} must be boolean")


def _validate_stage0p5_initialization(checkpoint: Mapping[str, Any]) -> None:

    initialization = checkpoint.get("initialization")
    if initialization is None:
        return
    if not isinstance(initialization, Mapping) or set(initialization) != {"student"}:
        raise ConfigurationError("Stage0.5 checkpoint.initialization may only name student")
    item = _mapping(initialization, "student")
    path = "checkpoint.initialization.student"
    _nonempty_path(item, "path", path)
    if item.get("weight_source") not in {"ema", "live"}:
        raise ConfigurationError(f"{path}.weight_source must be ema or live")
    _equal(item, "stage", "stage0p5", path)


def _validate_checkpoint(
    checkpoint: Mapping[str, Any],
    *,
    stage: str = "stage0p5",
    execution_profile: str = "released",
    rola: bool = False,
    stage0p5_av_steps: int | None = None,
) -> None:
    _equal(checkpoint, "save_optimizer", True, "checkpoint")
    ema = _mapping(checkpoint, "ema")
    cpu_state = execution_profile in H3_CPU_STATE_PROFILES
    if cpu_state:
        _equal(ema, "device", "cpu", "checkpoint.ema")
    elif "device" in ema and ema["device"] not in ("cpu", "cuda"):
        raise ConfigurationError("checkpoint.ema.device must be cpu or cuda")
    decay = _required(ema, "decay", "checkpoint.ema")
    expected_decay = {"stage0p5": 0.9999, "stage1": 0.999, "stage2": 0.99}[stage]
    if stage0p5_av_steps is not None:
        low, high = H3_STAGE0P5_AV_DECAY_RANGE
        if isinstance(decay, bool) or not isinstance(decay, (int, float)) or not low <= float(decay) <= high:
            raise ConfigurationError(f"checkpoint.ema.decay must be in [{low}, {high}], got {decay!r}")
        residual = float(decay) ** stage0p5_av_steps
        if residual > H3_STAGE0P5_AV_MAX_EMA_RESIDUAL:
            raise ConfigurationError(
                f"checkpoint.ema.decay={decay!r} keeps {residual:.3f} of the initial adapter after "
                f"{stage0p5_av_steps} updates; at most {H3_STAGE0P5_AV_MAX_EMA_RESIDUAL} is allowed"
            )
    elif not (
        isinstance(decay, (int, float))
        and not isinstance(decay, bool)
        and float(decay) in ({0.98, 0.999} if stage == "stage1" and rola else {expected_decay})
    ):
        expected = "0.98 or 0.999" if stage == "stage1" and rola else repr(expected_decay)
        raise ConfigurationError(f"checkpoint.ema.decay must be {expected}, got {decay!r}")
    for key, expected in (
        ("enabled", True),
        ("dtype", "float32"),
        ("sharded", True),
        ("start_step", 39 if stage == "stage2" else 0),
        ("update_every_steps", 1),
    ):
        _equal(ema, key, expected, "checkpoint.ema")


def _validate_inference_distributed(
    distributed: Mapping[str, Any], *, stage: str = "stage0p5", full_length: bool = False,
    steprelay_stages: int = 1,
) -> None:
    world_size = _positive_int(distributed, "world_size", "distributed")
    sequence_parallel = _positive_int(
        distributed,
        "sequence_parallel_size",
        "distributed",
    )
    if steprelay_stages > 1:
        if sequence_parallel not in (1, 2, 4, 8) or world_size != steprelay_stages * sequence_parallel:
            raise ConfigurationError(
                "StepRelay requires world_size = steprelay_stages x sequence_parallel_size (SP1/SP2/SP4/SP8)"
            )
    elif full_length:
        if sequence_parallel not in (1, 4, 8) or world_size != sequence_parallel:
            raise ConfigurationError(
                "Source-length H3 inference requires one SP1/SP4/SP8 group with world_size = sequence_parallel_size"
            )
    expected_sp = sequence_parallel if full_length else (4 if stage == "stage2" else 2)
    if sequence_parallel != expected_sp or world_size % sequence_parallel:
        raise ConfigurationError(f"H3 inference requires a world divisible by SP{expected_sp}")
    for key, expected in (
        ("context_parallel_size", 1),
        ("sp_peers_share_sample", True),
        ("sp_peers_share_rng", True),
    ):
        _equal(distributed, key, expected, "distributed")


def _validate_stage1_attention(config: Mapping[str, Any], *, stage: str, action: str) -> None:
    from .rola_config import SparkARRoLaConfig

    train = _mapping(config, "train")
    attention = train.get("stage1_attention", "mask")
    if attention not in {"mask", "segmented"}:
        raise ConfigurationError("train.stage1_attention must be 'mask' or 'segmented'")
    if attention == "segmented" and stage != "stage1":
        raise ConfigurationError("train.stage1_attention=segmented is Stage1-only")
    rola = _mapping(config, "model").get("rola")
    if rola is not None:
        if not isinstance(rola, Mapping):
            raise ConfigurationError("model.rola must be a mapping")
        if attention != "segmented" and stage != "stage2":
            raise ConfigurationError("model.rola requires stage1 with train.stage1_attention=segmented (or Stage2)")
        try:
            SparkARRoLaConfig.from_mapping(rola)
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(str(exc)) from exc
    chunk_checkpoint = train.get("rola_chunk_checkpoint", False)
    if not isinstance(chunk_checkpoint, bool):
        raise ConfigurationError("train.rola_chunk_checkpoint must be a boolean")
    if chunk_checkpoint and rola is None:
        raise ConfigurationError("train.rola_chunk_checkpoint requires model.rola")
    deterministic = train.get("deterministic_attention", False)
    if not isinstance(deterministic, bool):
        raise ConfigurationError("train.deterministic_attention must be a boolean")
    if deterministic and attention != "segmented" and stage != "stage2":
        raise ConfigurationError("train.deterministic_attention requires Stage2 or train.stage1_attention=segmented")
    if "diagnostics" in train:
        from .diagnostics import SparkARDiagnosticsConfig

        if action != "train":
            raise ConfigurationError("train.diagnostics applies to training only")
        try:
            diagnostics = SparkARDiagnosticsConfig.from_mapping(train["diagnostics"])
        except ValueError as exc:
            raise ConfigurationError(str(exc)) from exc
        if diagnostics.cd_levels and train.get("objective") != "causal_cd":
            raise ConfigurationError("train.diagnostics.cd_levels requires train.objective=causal_cd")
    validation = config.get("validation", {})
    if "eval_sampler" in validation and train.get("objective") not in ("flow_matching", "causal_cd"):
        raise ConfigurationError("validation.eval_sampler requires train.objective=flow_matching or causal_cd")
    if "loss_noise_levels" in validation:
        if attention != "segmented":
            raise ConfigurationError("validation.loss_noise_levels requires train.stage1_attention=segmented")
        levels = validation["loss_noise_levels"]
        if (
            not isinstance(levels, list)
            or not levels
            or any(isinstance(s, bool) or not isinstance(s, (int, float)) or not 0 < s < 1 for s in levels)
        ):
            raise ConfigurationError("validation.loss_noise_levels must be a non-empty list in (0, 1)")


def _validate_length_extrapolation(config: Mapping[str, Any], *, stage: str, action: str) -> None:
    train = config.get("train") or {}
    if "length_extrapolation" not in train:
        return
    from .length_extrapolation import length_extrapolation_config

    try:
        extrap = length_extrapolation_config(train)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(str(exc)) from exc
    if extrap is None:
        return
    if stage != "stage2" or train.get("causal_mode") != "self_gradient_forcing":
        raise ConfigurationError("train.length_extrapolation is for the Stage2 self_gradient_forcing student only")
    if not _chunk_causal_audio(train, stage) or "audio_dmd" not in train:
        raise ConfigurationError(
            "train.length_extrapolation requires train.audio_layout: chunk_causal with train.audio_dmd"
        )


def _validate_sgf_plus(config: Mapping[str, Any], *, stage: str, action: str) -> None:
    from .sgf_plus import SparkARSGFPlusConfig

    model = _mapping(config, "model")
    if "sgf_plus" not in model:
        return
    try:
        plus = SparkARSGFPlusConfig.from_mapping(model["sgf_plus"])
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(str(exc)) from exc
    if not plus.enabled:
        return
    train = _mapping(config, "train")
    if stage != "stage2" or train.get("causal_mode") != "self_gradient_forcing":
        raise ConfigurationError("model.sgf_plus is for the Stage2 self_gradient_forcing student only")
    if "crossdistill" in train:
        raise ConfigurationError("model.sgf_plus does not support train.crossdistill")
    if plus.split_rola and model.get("rola") is None:
        raise ConfigurationError("model.sgf_plus.split_rola requires model.rola (set split_rola: false without RoLA)")


def _validate_anyflow_av(config: Mapping[str, Any], *, stage: str, action: str) -> None:
    from .anyflow_av_config import SparkARAnyFlowAVConfig

    train = _mapping(config, "train")
    dense_av_anyflow = (
        stage == "stage1"
        and train.get("audio_layout", "prefix") == "chunk_causal"
        and train.get("objective") == "anyflow_forward_map"
    )
    if "anyflow_av" not in train:
        if dense_av_anyflow:
            raise ConfigurationError(
                "chunk-causal anyflow_forward_map requires train.anyflow_av (coupling: joint or frozen)"
            )
        return
    if not dense_av_anyflow:
        raise ConfigurationError("train.anyflow_av applies only to chunk-causal Stage1 with anyflow_forward_map")
    if not isinstance(train["anyflow_av"], Mapping):
        raise ConfigurationError("train.anyflow_av must be a mapping")
    try:
        parsed = SparkARAnyFlowAVConfig.from_mapping(train["anyflow_av"])
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(str(exc)) from exc
    if action == "train" and parsed.frozen_warmup_steps >= int(train["max_steps"]):
        raise ConfigurationError("train.anyflow_av.frozen_warmup_steps must be below train.max_steps")


def _validate_causal_cd(config: Mapping[str, Any], *, stage: str, action: str) -> None:

    train = _mapping(config, "train")
    validation = _mapping(config, "validation")
    if train.get("objective") != "causal_cd":
        if "cd" in validation:
            raise ConfigurationError("validation.cd requires train.objective=causal_cd")
        return
    from .causal_cd_config import SparkARCausalCDConfig, SparkARCDValidation

    if not (
        stage == "stage1"
        and train.get("stage1_attention", "mask") == "segmented"
        and train.get("audio_layout", "prefix") == "chunk_causal"
        and _mapping(config, "data").get("preencode_version") == H3_AV_PREENCODE_VERSION
    ):
        raise ConfigurationError(
            "train.objective=causal_cd requires stage1 with train.stage1_attention=segmented, "
            f"train.audio_layout=chunk_causal and data.preencode_version={H3_AV_PREENCODE_VERSION}"
        )
    for key, expected in (("video_timestep_shift", 12.0), ("audio_timestep_shift", 3.0)):
        if key in train:
            _close(train, key, expected, "train")
    cd = SparkARCausalCDConfig.from_mapping(train.get("causal_cd"))
    if action != "train":
        return
    adapter = _mapping(_mapping(config, "model"), "adapter")
    if adapter.get("dropout", 0.0) != 0:
        raise ConfigurationError("train.objective=causal_cd requires model.adapter.dropout == 0")
    if "qat" in train:
        raise ConfigurationError("train.qat is not supported with train.objective=causal_cd")
    ema = _mapping(_mapping(config, "checkpoint"), "ema")
    if ema.get("enabled") is not True:
        raise ConfigurationError("train.objective=causal_cd needs checkpoint.ema.enabled (target network, handoff)")
    try:
        SparkARCDValidation.from_mapping(
            validation.get("cd") if "cd" in validation else None, cd, int(validation.get("sample_count", 1))
        )
    except ValueError as exc:
        raise ConfigurationError(str(exc)) from exc


def _validate_audio_layout(config: Mapping[str, Any], *, stage: str, action: str) -> None:
    from .av_layout import AUDIO_LAYOUTS, AUDIO_WINDOW_RULES

    train = _mapping(config, "train")
    layout = train.get("audio_layout", "prefix")
    if layout not in AUDIO_LAYOUTS:
        raise ConfigurationError(f"train.audio_layout must be one of {list(AUDIO_LAYOUTS)!r}")
    keys = ("audio_lag_latents", "audio_tail", "audio_window_rule", "audio_pcm_weight", "audio_dmd")
    if layout == "prefix":
        present = [key for key in keys if key in train]
        if present:
            raise ConfigurationError(f"train.{present[0]} requires train.audio_layout=chunk_causal")
        return
    if stage == "stage2":
        weight = train.get("audio_pcm_weight", 1.0)
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight < 0:
            raise ConfigurationError("train.audio_pcm_weight must be a finite non-negative number")
        if "audio_pcm_weight" in train and train.get("crossdistill") is None:
            raise ConfigurationError("train.audio_pcm_weight requires train.crossdistill (the PCM term)")
        if action in ("train", "infer") and not config.get("validation", {}).get("generate_audio", False):
            raise ConfigurationError("chunk-causal Stage2 samples audio: set validation.generate_audio: true")
    elif stage != "stage1" or train.get("stage1_attention", "mask") != "segmented":
        raise ConfigurationError(
            "train.audio_layout=chunk_causal requires stage1 with train.stage1_attention=segmented, or stage2"
        )
    elif train.get("objective") not in ("flow_matching", "anyflow_forward_map", "causal_cd"):
        raise ConfigurationError(
            "train.audio_layout=chunk_causal requires flow_matching (Stage1-R-AV), "
            "anyflow_forward_map (Stage1-AV) or causal_cd"
        )
    elif train.get("objective") == "anyflow_forward_map" and _mapping(config, "model").get("rola") is not None:
        raise ConfigurationError("chunk-causal anyflow_forward_map is the dense Stage1-AV objective; model.rola needs flow_matching")
    elif _mapping(config, "data").get("preencode_version") != H3_AV_PREENCODE_VERSION:
        raise ConfigurationError(
            f"train.audio_layout=chunk_causal requires data.preencode_version={H3_AV_PREENCODE_VERSION}"
        )
    if action == "infer" and not config.get("validation", {}).get("generate_audio", False):
        raise ConfigurationError("chunk-causal audio inference needs validation.generate_audio: true")
    lag = train.get("audio_lag_latents")
    if isinstance(lag, bool) or not isinstance(lag, int) or not 0 <= lag <= 20:
        raise ConfigurationError("train.audio_lag_latents must be an integer in [0, 20]")
    if train.get("audio_tail", "drop") != "drop":
        raise ConfigurationError("train.audio_tail supports only 'drop'")
    if train.get("audio_window_rule", "time_trim") not in AUDIO_WINDOW_RULES:
        raise ConfigurationError(f"train.audio_window_rule must be one of {list(AUDIO_WINDOW_RULES)!r}")


def validate_h3_config(config: Mapping[str, Any]) -> SparkARRunContract:

    if not isinstance(config, Mapping):
        raise ConfigurationError("config must be a mapping")
    action = str(config.get("action", "")).strip().lower()
    if action not in {"train", "infer", "preencode"}:
        raise ConfigurationError("action must be train, infer, or preencode")
    inference = config.get("inference", {})
    if not isinstance(inference, Mapping):
        raise ConfigurationError("inference must be a mapping")
    length_policy = inference.get("length_policy", "fixed")
    if length_policy not in {"fixed", "source"}:
        raise ConfigurationError("inference.length_policy must be fixed or source")
    if "qat" in inference:
        choice = inference["qat"]
        if choice is not False and choice not in ("checkpoint", "off"):
            raise ConfigurationError(
                "inference.qat must be checkpoint (as trained) or off; quantization is trained via train.qat"
            )
    full_length = length_policy == "source"
    steprelay_stages = inference.get("steprelay_stages", 1)
    if type(steprelay_stages) is not int or not 1 <= steprelay_stages <= 4:
        raise ConfigurationError("inference.steprelay_stages must be 1 (off), 2, 3 or 4")
    if steprelay_stages > 1 and not full_length:
        raise ConfigurationError("StepRelay requires inference.length_policy=source")
    if full_length:
        if action != "infer" or config.get("train", {}).get("stage") != "stage2":
            raise ConfigurationError("Source-length inference is only supported for H3 Stage2 SGF")
        for key in ("plan", "work_dir", "dataset_root"):
            _nonempty_path(inference, key, "inference")
        if inference.get("fps_policy") != "source":
            raise ConfigurationError("Source-length inference requires fps_policy=source")
        if inference.get("phase", "all") not in {"all", "prepare", "generate"}:
            raise ConfigurationError("inference.phase must be all, prepare or generate")
        source = config.get("checkpoint", {}).get("weight_source")
        if source not in {"live", "ema"}:
            raise ConfigurationError(
                "Source-length inference requires explicit live or ema weights"
            )
        _positive_int(inference, "expected_step", "inference")
        if bool(config.get("validation", {}).get("generate_audio", False)) and (
            config.get("train", {}).get("audio_layout", "prefix") != "chunk_causal"
        ):
            raise ConfigurationError(
                "Source-length validation.generate_audio needs a Stage2-AV student (train.audio_layout=chunk_causal)"
            )
    model = _mapping(config, "model")
    data = _mapping(config, "data")
    metadata = config.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise ConfigurationError("metadata must be a mapping")
    stage = "preencode" if action == "preencode" else str(_mapping(config, "train")["stage"])
    if stage not in {"preencode", "stage0p5", "stage1", "stage2"}:
        raise ConfigurationError(f"unsupported H3 stage {stage!r}")
    declared_input_mode = str(data.get("input_mode", "")).strip().lower()
    stage1r = (
        stage == "stage1"
        and _mapping(config, "train").get("stage1_attention", "mask") == "segmented"
    )
    _validate_model(
        model, action=action, input_mode=declared_input_mode, stage=stage, stage1r=stage1r
    )
    input_mode = _validate_data(
        data,
        action=action,
        stage=stage,
        chunk_causal_audio=_chunk_causal_audio(config.get("train") or {}, stage),
    )

    if action != "preencode":
        train = _mapping(config, "train")
        profile = _execution_profile(train)
        if profile != "released" and action != "train":
            raise ConfigurationError("training_cpu_state_v1 is restricted to training")
        _validate_route(train)
        _validate_stage1_attention(config, stage=stage, action=action)
        _validate_audio_layout(config, stage=stage, action=action)
        _validate_anyflow_av(config, stage=stage, action=action)
        _validate_causal_cd(config, stage=stage, action=action)
        _validate_sgf_plus(config, stage=stage, action=action)
        _validate_length_extrapolation(config, stage=stage, action=action)
        if stage in {"stage1", "stage2"}:
            validation = _mapping(config, "validation")
            if validation.get("prepared_plan") is not None:
                _nonempty_path(validation, "prepared_plan", "validation")
            elif stage == "stage1":
                _nonempty_path(data, "raw_test_index", "data")
            for key, expected in (
                ("rollout_latents", 50),
                ("decode_latents", 47),
                ("camera_frames", 170 if stage == "stage1" else 158),
            ):
                _equal(validation, key, expected, "validation")
            if stage == "stage2":
                _equal(model, "student_rope_mode", "sliding_local", "model")
                _equal(model, "score_rope_mode", "native_absolute", "model")
            if action == "train":
                initialization = _mapping(_mapping(config, "checkpoint"), "initialization")
                stage1r = stage == "stage1" and train.get("stage1_attention", "mask") == "segmented"
                roles = ("student", "teacher", "critic") if stage == "stage2" else ("student",)
                crossdistill = stage == "stage2" and "crossdistill" in train
                if crossdistill:
                    roles = (*roles, "pcm_teacher")
                elif "pcm_teacher" in initialization:
                    raise ConfigurationError("checkpoint.initialization.pcm_teacher requires train.crossdistill")
                if stage == "stage1":
                    roles = (*roles, "cd_teacher") if train.get("objective") == "causal_cd" else roles
                    unknown = sorted(set(initialization) - set(roles))
                    if unknown:
                        raise ConfigurationError(f"checkpoint.initialization has unknown roles {unknown} for this run")
                for role in roles:
                    item = _mapping(initialization, role)
                    if item.get("stage1_attention", "mask") not in {"mask", "segmented"} or (
                        "stage1_attention" in item and role not in {"student", "pcm_teacher", "cd_teacher"}
                    ):
                        raise ConfigurationError(
                            f"checkpoint.initialization.{role}.stage1_attention must be mask or segmented "
                            "and names only a Stage1-trained source"
                        )
                    _nonempty_path(item, "path", f"checkpoint.initialization.{role}")
                    stage1_source = (stage == "stage2" and role in {"student", "pcm_teacher"}) or stage1r
                    if (
                        stage1r
                        and _chunk_causal_audio(train, stage)
                        and "rola" not in model
                        and item.get("stage") == "stage0p5"
                    ):
                        if "stage1_attention" in item:
                            raise ConfigurationError(
                                "checkpoint.initialization.student.stage1_attention names only a Stage1-trained source"
                            )
                        stage1_source = False
                    if role == "cd_teacher":
                        if item.get("stage1_attention") != "segmented":
                            raise ConfigurationError(
                                "checkpoint.initialization.cd_teacher.stage1_attention must be segmented"
                            )
                        if "weight_source" not in item:
                            item = {**item, "weight_source": "live"}
                    student_continuation = (
                        stage == "stage2" and role == "student" and item.get("stage") == "stage2"
                    )
                    live_ok = stage1_source or student_continuation
                    if item.get("weight_source") not in ({"ema", "live"} if live_ok else {"ema"}):
                        raise ConfigurationError(
                            f"checkpoint.initialization.{role}.weight_source must be "
                            + ("ema or live" if live_ok else "ema")
                        )
                    _equal(
                        item,
                        "stage",
                        "stage2" if student_continuation else ("stage1" if stage1_source else "stage0p5"),
                        f"checkpoint.initialization.{role}",
                    )

        stage0p5_av = _stage0p5_av_mode(config, action=action, stage=stage) is not None
        if action == "train" and stage == "stage0p5":
            _validate_stage0p5_initialization(_mapping(config, "checkpoint"))
        _validate_stage0p5_loss(config, action=action, stage=stage)
        _validate_validation(
            _mapping(config, "validation"),
            action=action,
            stage=stage,
            chunk_causal_audio=_chunk_causal_audio(train, stage),
        )
        _validate_loss_camera(
            _mapping(config, "validation"),
            train,
            action=action,
            stage=stage,
            chunk_causal_audio=_chunk_causal_audio(train, stage),
        )
        if action == "train":
            _validate_training(
                train,
                _mapping(config, "distributed"),
                preencode_version=str(data.get("preencode_version", H3_PREENCODE_VERSION)),
                stage0p5_av=stage0p5_av,
            )
            _validate_checkpoint(
                _mapping(config, "checkpoint"),
                stage=stage,
                execution_profile=profile,
                rola=stage == "stage1" and "rola" in model,
                stage0p5_av_steps=int(train["max_steps"]) if stage0p5_av else None,
            )
        else:
            distributed = _mapping(config, "distributed")
            _validate_inference_distributed(
                distributed, stage=stage, full_length=full_length, steprelay_stages=steprelay_stages
            )
            if steprelay_stages > 1:
                from .eval_sampler import parse_history

                _equal(train, "audio_layout", "chunk_causal", "train")
                _equal(train, "num_denoising_steps", 4, "train")
                try:
                    history = parse_history(config)
                except ValueError as exc:
                    raise ConfigurationError(str(exc)) from exc
                if history != "self":
                    raise ConfigurationError("StepRelay requires validation.history=self")
                fsdp = train.get("fsdp", {})
                if "frozen_base_shard_size" in fsdp:
                    _positive_int(fsdp, "frozen_base_shard_size", "train.fsdp")
                    _equal(fsdp, "frozen_base_shard_size", distributed["sequence_parallel_size"], "train.fsdp")
            _nonempty_path(_mapping(config, "checkpoint"), "resume_from", "checkpoint")
            cross = _mapping(config, "checkpoint").get("cross_generation_eval", False)
            if not isinstance(cross, bool):
                raise ConfigurationError("checkpoint.cross_generation_eval must be boolean")
    else:
        preencode = _mapping(config, "preencode")
        _equal(preencode, "codec_protocol", "sparkstreamer.minimax_h3.codec.v1", "preencode")
        _nonempty_path(preencode, "output_root", "preencode")
        if preencode.get("encoder_residency", "resident") not in ("resident", "swap"):
            raise ConfigurationError("preencode.encoder_residency must be 'resident' or 'swap'")
        output_version = preencode.get("format_version", H3_PREENCODE_VERSION)
        if output_version not in H3_PREENCODE_VERSIONS:
            raise ConfigurationError(
                f"preencode.format_version must be one of {list(H3_PREENCODE_VERSIONS)!r}, "
                f"got {output_version!r}"
            )
        if not isinstance(preencode.get("allow_silent_corpus", False), bool):
            raise ConfigurationError("preencode.allow_silent_corpus must be boolean")

    _validate_eval_sampler(config, action=action, stage=stage)
    runtime = _mapping(config, "runtime")
    _nonempty_path(runtime, "output_dir", "runtime")
    if "block_memory_trace" in runtime:
        if not isinstance(runtime["block_memory_trace"], bool) or action != "train" or _execution_profile(_mapping(config, "train")) not in H3_CPU_STATE_PROFILES:
            raise ConfigurationError("block_memory_trace is a boolean diagnostic for CPU storage training profiles")
    if "validation_output_dir" in runtime:
        if action != "train":
            raise ConfigurationError("runtime.validation_output_dir is a training setting")
        _nonempty_path(runtime, "validation_output_dir", "runtime")
    contract = h3_fused_prope_contract()
    if contract["camera_prope_head_slice"] != [96, 128]:
        raise ConfigurationError("internal H3 camera suffix contract is inconsistent")
    return SparkARRunContract(
        action=action,
        stage=stage,
        pixel_frames=158,
        encoded_latents=47,
        sequence_parallel_size=(
            0
            if action == "preencode"
            else int(_mapping(config, "distributed")["sequence_parallel_size"])
        ),
        adapter_rank=0 if action == "preencode" else int(model["adapter"]["rank"]),
        camera_translation_transform="logd4",
        data_input_mode=input_mode,
    )


__all__ = ["SparkARRunContract", "h3_audio_condition", "validate_h3_config"]
