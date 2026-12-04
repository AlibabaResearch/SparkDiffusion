# Copyright 2026 SolarWM Contributors.
# Copyright (c) 2026 Alibaba Group Holding Limited. (modifications)
# SPDX-License-Identifier: Apache-2.0
# Modified from SolarWM: https://github.com/Junchao-cs/SolarWM (ce1da4e7705391eda8eeda6016c0fd3f614b975e).


from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from sparkstreamer.checkpoint import (
    CheckpointContract,
    CheckpointTransaction,
    assert_resume_compatible,
    verify_checkpoint,
)
from sparkstreamer.data import resolve_index_path
from sparkstreamer.errors import BackendContractError, ConfigurationError
from sparkstreamer.inference import (
    InferenceCase,
    InferenceEngine,
    publish_comparison_complete,
    publish_comparison_partition,
    run_validation,
)
from sparkstreamer.inference.validation_plan import (
    load_validation_plan,
    publish_validation_plan,
    validation_plan_key,
    validation_plan_payload,
)
from sparkstreamer.runtime import Topology, rng_identity
from sparkstreamer.runtime.distributed import gather_and_assert_sp_identity
from sparkstreamer.runtime.output_layout import (
    checkpoint_model_dir,
    cleanup_validation_staging,
    public_validation_dir,
    validation_staging_root,
)
from sparkstreamer.runtime.randomness import seed_process
from sparkstreamer.runtime.safe_state import (
    decode_numpy_rng_state,
    decode_python_rng_state,
    encode_numpy_rng_state,
    encode_python_rng_state,
)
from sparkstreamer.training import (
    BatchIdentity,
    GradientStatus,
    JsonlEventSink,
    MicrobatchResult,
    StepPolicy,
    TrainingEngine,
)

from .artifacts import (
    H3_AUDIO_TENSORS,
    H3_READER_SAMPLING_VERSION,
    SparkARPreencodedStream,
    h3_audio_profile,
    h3_silence_digest,
    h3_silence_profile,
    load_silence_latents,
)
from .codec import H3_AV_PREENCODE_VERSION, H3_PREENCODE_VERSION
from .config import h3_audio_condition
from .distributed import get_error_group, get_sp_group, get_sp_rank, get_sp_size, sync_lora_gradients
from .inference import camera_fingerprint, package_generated
from .lora import H3_LORA_PARAMETERS_PER_RANK
from .optional import load_conditioners, load_transformer, require_h3_runtime
from .stage0p5 import SparkARStage0p5Core
from .weight_swap import assert_no_weight_swap_active


def _base_model_profile(model_cfg: Mapping[str, Any]) -> dict[str, Any]:

    profile = {
        "schema": "sparkstreamer.minimax-h3-base-profile.v1",
        "family": "minimax_h3",
        "architecture": str(model_cfg.get("architecture", "minimax-h3-33b")),
        "component": str(model_cfg.get("transformer_subfolder", "transformer")),
        "parameter_dtype_profile": "bfloat16-blocks+float32-io-timestep-v1",
    }
    revision = str(model_cfg.get("revision") or "").strip()
    if revision:
        profile["revision"] = revision
    return profile


def _base_model_load_receipt(model_cfg: Mapping[str, Any], model: Any) -> dict[str, Any]:

    parameters = tuple(model.named_parameters())
    if not parameters or len({name for name, _ in parameters}) != len(parameters):
        raise BackendContractError("H3 base model parameter inventory is empty or duplicated")
    dtype_inventory: dict[str, dict[str, int]] = {}
    for _name, parameter in parameters:
        dtype = str(parameter.dtype).removeprefix("torch.")
        entry = dtype_inventory.setdefault(dtype, {"tensors": 0, "parameters": 0})
        entry["tensors"] += 1
        entry["parameters"] += int(parameter.numel())
    return {
        "schema": "sparkstreamer.minimax-h3-base-load.v1",
        "profile": _base_model_profile(model_cfg),
        "strict_state_load": {
            "missing_keys": 0,
            "unexpected_keys": 0,
            "mismatched_shapes": 0,
            "load_errors": 0,
        },
        "parameter_inventory": {
            "tensors": len(parameters),
            "parameters": sum(int(parameter.numel()) for _, parameter in parameters),
            "dtypes": dict(sorted(dtype_inventory.items())),
        },
    }


def _base_weights_label(model_cfg: Mapping[str, Any]) -> str:
    profile = _base_model_profile(model_cfg)
    revision = f"@{profile['revision']}" if profile.get("revision") else ""
    return f"{profile['architecture']}/{profile['component']}{revision}"


def _student_initialization(config: Mapping[str, Any]) -> Mapping[str, Any] | None:

    checkpoint = config["checkpoint"]
    if str(config["train"]["stage"]) != "stage0p5":
        return checkpoint["initialization"]["student"]
    initialization = checkpoint.get("initialization") or {}
    return initialization.get("student")


def _topology(*, sp_size: int, require_torchrun: bool) -> Topology:
    required = {"WORLD_SIZE", "RANK", "LOCAL_WORLD_SIZE", "LOCAL_RANK"}
    if required <= set(os.environ):
        return Topology.from_environ(sp_size)
    if require_torchrun:
        raise BackendContractError("H3 SP2 training must be launched with torchrun rank variables")
    return Topology(1, 0, 1, 0, sp_size=1)


def _reader(
    config: Mapping[str, Any],
    topology: Topology,
    *,
    index_field: str = "train_index",
    fixed_validation: bool = False,
    fixed_validation_sample_count: int | None = None,
    fixed_validation_sample_ids: Sequence[str] | None = None,
) -> Any:
    if fixed_validation and config["validation"].get("prepared_plan"):
        from .validation_inputs import SparkARPreparedValidationStream

        return SparkARPreparedValidationStream(config, topology)
    if fixed_validation and config["train"]["stage"] in {"stage1", "stage2"}:
        from .validation_stream import SparkARIndexedValidationStream

        return SparkARIndexedValidationStream(config, topology, frozen_ids=fixed_validation_sample_ids)
    data = config["data"]
    transport = data["transport"]
    common = {
        "root": str(transport["root"]),
        "index": str(resolve_index_path(data, index_field)),
        "topology": topology,
        "seed": int(data.get("seed", 42)),
        "cache_dir": transport.get("cache_dir"),
        "cache_max_gib": float(transport.get("cache_max_gib", 256)),
        "gcs_prefetch_shards": (0 if fixed_validation else data.get("gcs_prefetch_shards", 0)),
        "shuffle_buffer": int(data.get("shuffle_buffer", 4096)),
        "num_workers": 1 if fixed_validation else int(data.get("num_workers", 1)),
    }
    if fixed_validation:
        validation = config["validation"]
        common.update(
            fixed_validation_selection_seed=int(validation["selection_seed"]),
            fixed_validation_noise_seed=int(validation["noise_seed"]),
        )
    return SparkARPreencodedStream(
        **common,
        encoder_contract_path=str(data["encoder_contract_path"]),
        fixed_validation=fixed_validation,
        fixed_validation_sample_count=fixed_validation_sample_count,
        fixed_validation_sample_ids=fixed_validation_sample_ids,
        camera_audit_latents=47 if fixed_validation else int(data["train_target_latents"]),
        **({"silent_v1_rows": True} if data.get("silent_v1_rows", False) else {}),
    )


def _validation_schedule(
    validation: Mapping[str, Any],
    topology: Topology,
) -> tuple[int, int]:
    raw_count = validation.get("sample_count")
    if isinstance(raw_count, bool) or not isinstance(raw_count, int) or raw_count <= 0:
        raise BackendContractError("H3 validation.sample_count must be a positive integer")
    dp_world_size = int(topology.dp_world_size)
    if raw_count % dp_world_size:
        raise BackendContractError(
            "H3 validation.sample_count must form complete logical-DP waves: "
            f"sample_count={raw_count} dp_world_size={dp_world_size}"
        )
    return raw_count, raw_count // dp_world_size


def _publish_h3_validation_complete(
    destination: Path,
    *,
    step: int,
    pass_name: str,
    expected_local_slots: Sequence[int],
    global_slots: int,
) -> None:
    compare_paths = tuple(sorted((destination / "compare").glob("rank*.mp4")))
    manifest_paths = tuple(sorted((destination / "manifests").glob("rank_*.json")))
    local_slots = tuple(sorted(int(slot) for slot in expected_local_slots))
    if len(compare_paths) != len(local_slots) or len(manifest_paths) != len(local_slots):
        raise BackendContractError(
            "H3 validation output count differs before completion: "
            f"compare={len(compare_paths)} manifests={len(manifest_paths)} "
            f"expected_local={len(local_slots)} global={global_slots}"
        )
    slots: list[int] = []
    for path in manifest_paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            slots.append(int(payload["logical_validation_rank"]))
        except (
            OSError,
            UnicodeError,
            json.JSONDecodeError,
            KeyError,
            TypeError,
            ValueError,
        ) as exc:
            raise BackendContractError(
                f"H3 validation manifest has no usable logical slot: {path}"
            ) from exc
    if sorted(slots) != list(local_slots):
        raise BackendContractError(
            "H3 validation completion requires each node-local logical slot exactly once"
        )
    publish_comparison_complete(
        destination,
        step=int(step),
        pass_name=pass_name,
        local_slots=len(local_slots),
        global_slots=int(global_slots),
    )


def _install_block_memory_trace(model: Any, block_cls: type, *, rank: int, device: Any) -> None:
    import torch
    blocks = [module for module in model.modules() if isinstance(module, block_cls)]
    if len(blocks) != 50:
        raise BackendContractError("H3 block memory trace requires exactly 50 main blocks")
    seen: set[tuple[int, bool]] = set()
    for index, block in enumerate(blocks):
        def entry(module, args, index=index):
            del module, args
            grad = torch.is_grad_enabled()
            identity = (index, grad)
            if identity in seen:
                return
            seen.add(identity)
            print(json.dumps({"event": "h3_block_memory_entry", "rank": rank,
                              "block_index": index, "grad_enabled": grad,
                              "allocated_bytes": torch.cuda.memory_allocated(device),
                              "reserved_bytes": torch.cuda.memory_reserved(device),
                              "monotonic_s": time.monotonic()}, sort_keys=True), flush=True)
        block.register_forward_pre_hook(entry)


def _attach_rola(model_cfg: Mapping[str, Any], transformer: Any) -> Any:
    values = model_cfg.get("rola")
    if values is None:
        return None
    from .rola import SparkARRoLaConfig, attach_h3_rola

    config = SparkARRoLaConfig.from_mapping(values)
    for module in attach_h3_rola(transformer, config):
        module.requires_grad_(False)
    from .sgf_plus import attach_context_rola, sgf_plus_config

    plus = sgf_plus_config(model_cfg)
    if plus is not None and plus.split_rola:
        for module in attach_context_rola(transformer):
            module.requires_grad_(False)
    return config


def _register_rola(lora: Any, config: Any) -> None:
    if config is None:
        return
    from .lora import register_h3_rola
    from .rola_config import H3_ROLA_VERSION

    register_h3_rola(lora, config.as_dict(), H3_ROLA_VERSION)


def _enable_sgf_plus(model_cfg: Mapping[str, Any], transformer: Any, lora: Any) -> Any:
    from .sgf_plus import enable_h3_sgf_plus, sgf_plus_config

    config = sgf_plus_config(model_cfg)
    if config is not None:
        enable_h3_sgf_plus(lora, transformer, config)
    return config


def _uses_anyflow(train: Mapping[str, Any]) -> bool:
    return str(train["stage"]) == "stage1" and train.get("objective", "anyflow_forward_map") == "anyflow_forward_map"


def _joint_anyflow(train: Mapping[str, Any]) -> bool:
    return (
        _uses_anyflow(train)
        and train.get("audio_layout", "prefix") == "chunk_causal"
        and (train.get("anyflow_av") or {}).get("coupling", "joint") == "joint"
    )


_ANYFLOW_SAMPLE_TYPES = ("diffusion", "consistency", "flow_map")


def _stage1_core_class(train: Mapping[str, Any]) -> Any:
    if train.get("audio_layout", "prefix") == "chunk_causal":
        from .stage1_av import SparkARStage1SegmentedAVCore

        return SparkARStage1SegmentedAVCore
    if train.get("stage1_attention", "mask") == "segmented":
        from .stage1_segmented import SparkARStage1SegmentedCore

        return SparkARStage1SegmentedCore
    from .stage1 import SparkARStage1Core

    return SparkARStage1Core


def _checkpoint_contract(
    *,
    encoder_profile: Mapping[str, Any],
    silence_profile: Mapping[str, Any],
    base_model: Mapping[str, Any],
    config: Mapping[str, Any] | None = None,
    initialization: Mapping[str, str] | None = None,
) -> CheckpointContract:
    train = json.loads(json.dumps(config["train"])) if config is not None else {}
    execution_profile = train.get("fsdp", {}).get("execution_profile", "released")
    if execution_profile == "released":
        for key in (
            "execution_profile",
            "prefetch",
            "cpu_offload",
            "cpu_offload_roles",
            "activation_input_offload_blocks",
            "activation_input_pin_memory",
        ):
            train.get("fsdp", {}).pop(key, None)
        for key in ("optimizer", "critic_optimizer"):
            train.get(key, {}).pop("state_device", None)
    stage = str(train.get("stage", "stage0p5"))
    rank = int((config or {}).get("model", {}).get("adapter", {}).get("rank", 384))
    data_generation = str(encoder_profile.get("format_version") or H3_PREENCODE_VERSION)
    stage_extras = {}
    if stage != "stage0p5":
        stage_extras = {
            "chunk_latents": 5,
            "window_chunks": 6,
            "target_latents": 45 if stage == "stage1" else 47,
            "rollout_latents": 50,
            "student_rope_mode": "sliding_local" if stage == "stage2" else "native_absolute",
            "training_profile": {
                key: value
                for key, value in train.items()
                if key not in {"max_steps", "global_batch_size", "diagnostics"}
            },
        }
    if stage == "stage1" and train.get("stage1_attention", "mask") == "segmented":
        stage_extras["stage1_attention"] = "segmented"
        stage_extras["student_rope_mode"] = "sliding_local"
    rola = (config or {}).get("model", {}).get("rola")
    if rola is not None:
        from .rola_config import H3_ROLA_VERSION, SparkARRoLaConfig

        stage_extras["rola"] = {
            "version": H3_ROLA_VERSION,
            "config": SparkARRoLaConfig.from_mapping(rola).as_dict(),
        }
    from .sgf_plus import H3_SGF_PLUS_VERSION, sgf_plus_config

    sgf_plus = sgf_plus_config((config or {}).get("model", {}))
    if sgf_plus is not None:
        stage_extras["sgf_plus"] = {"version": H3_SGF_PLUS_VERSION, "config": sgf_plus.as_dict()}
    if stage == "stage2" and train.get("crossdistill") is not None:
        from .crossdistill_config import H3_CROSSDISTILL_VERSION, SparkARCrossDistillConfig

        crossdistill = SparkARCrossDistillConfig.from_mapping(train["crossdistill"])
        stage_extras["crossdistill"] = {"version": H3_CROSSDISTILL_VERSION, "config": crossdistill.as_dict()}
        stage_extras["stage2_sampler"] = crossdistill.sampler()
    if stage == "stage1" and train.get("objective") == "causal_cd":
        from .causal_cd_config import H3_CAUSAL_CD_VERSION, SparkARCausalCDConfig

        stage_extras["causal_cd"] = {
            "version": H3_CAUSAL_CD_VERSION,
            "config": SparkARCausalCDConfig.from_mapping(train.get("causal_cd")).as_dict(),
        }
        if initialization is not None:
            stage_extras["initialization"] = dict(initialization)
    if train.get("qat") is not None:
        from .qat import H3_QAT_VERSION, SparkARQATConfig

        stage_extras["qat"] = {"version": H3_QAT_VERSION, "config": SparkARQATConfig.from_mapping(train["qat"]).as_dict()}
    if train.get("length_extrapolation") is not None:
        from .length_extrapolation import H3_LENGTH_EXTRAPOLATION_VERSION, length_extrapolation_config

        extrap = length_extrapolation_config(train)
        if extrap is not None:
            stage_extras["length_extrapolation"] = {
                "version": H3_LENGTH_EXTRAPOLATION_VERSION,
                "config": extrap.as_dict(),
            }
    if execution_profile != "released":
        stage_extras["execution_profile"] = execution_profile
        if execution_profile == "stage1_cpu_input_offload_v1" or train["fsdp"].get("activation_input_offload_blocks"):
            stage_extras["activation_input_storage"] = "cpu_pinned_checkpoint_input"
            stage_extras["activation_input_offload_blocks"] = train["fsdp"]["activation_input_offload_blocks"]
        stage_extras["ema_storage_device"] = config["checkpoint"]["ema"]["device"]
    if data_generation == H3_AV_PREENCODE_VERSION:
        stage_extras["audio_profile"] = {
            "data_generation": data_generation,
            "encoding": h3_audio_profile(),
            "absent_audio_condition": "shared_encoded_silence",
            "audio_loss_mask": "per_sample_audio_present",
            "audio_loss_weight": float(train.get("audio_loss_weight", 0.0)),
            "audio_condition": h3_audio_condition(train, preencode_version=data_generation),
        }
        if (config or {}).get("data", {}).get("silent_v1_rows", False):
            stage_extras["audio_profile"]["silent_v1_rows"] = True
    scheduler = {}
    if "optimizer" in train:
        optimizer = train["optimizer"]
        scheduler["student"] = {
            "rule": "linear-warmup-cosine.v1",
            "horizon": int(train["max_steps"]),
            "warmup_steps": int(optimizer["warmup_steps"]),
            "min_lr_ratio": float(optimizer.get("min_lr_ratio", 0.1)),
            "base_lr": float(optimizer["learning_rate"]),
            "clock": "student_update" if stage == "stage2" else "global_step",
        }
    if "critic_optimizer" in train:
        scheduler["critic"] = {
            "rule": "constant.v1",
            "base_lr": float(train["critic_optimizer"]["learning_rate"]),
            "clock": "global_step",
        }
    stage_extras["resume_semantics"] = {
        "version": "h3-exact-resume.v2",
        "sampling": H3_READER_SAMPLING_VERSION,
        "scheduler": scheduler,
    }
    from .config import (
        H3_STAGE0P5_AV_FINETUNE_VERSION,
        H3_STAGE0P5_AV_SCRATCH_VERSION,
        h3_stage0p5_av_mode,
    )

    stage0p5_av = h3_stage0p5_av_mode(train) if stage == "stage0p5" else None
    if stage0p5_av is not None:
        ema = (config or {}).get("checkpoint", {}).get("ema", {})
        stage_extras["resume_semantics"][stage0p5_av] = {
            "version": H3_STAGE0P5_AV_FINETUNE_VERSION
            if stage0p5_av == "stage0p5_av_finetune"
            else H3_STAGE0P5_AV_SCRATCH_VERSION,
            "gradient_accumulation_steps": int(train["gradient_accumulation_steps"]),
            "ema_decay": float(ema["decay"]),
            "ema_start_step": int(ema.get("start_step", 0)),
        }
    return CheckpointContract(
        family="minimax_h3",
        stage=stage,
        causal_mode=str(train.get("causal_mode", "bidirectional")),
        objective=str(train.get("objective", "flow_matching")),
        objective_variant="v1_5"
        if stage == "stage1" and train.get("objective") not in ("flow_matching", "causal_cd")
        else "data_ward_velocity",
        camera_translation_transform="logd4",
        parameterization=f"peft-lora-r{rank}-alpha{rank}",
        sp_size=int((config or {}).get("distributed", {}).get(
            "sequence_parallel_size", 4 if stage == "stage2" else 2
        )),
        data_generation=data_generation,
        extras={
            "encoder_profile": json.loads(json.dumps(dict(encoder_profile), sort_keys=True)),
            "silence_profile": json.loads(json.dumps(dict(silence_profile), sort_keys=True)),
            "base_model": json.loads(json.dumps(dict(base_model), sort_keys=True)),
            "lora_target_count": 312,
            "lora_trainable_parameters": H3_LORA_PARAMETERS_PER_RANK * rank,
            "optimizer": "fp32_master_adamw",
            "ema": "rank_local_fp32_student_start39"
            if stage == "stage2"
            else "rank_local_fp32_start0",
            **stage_extras,
        },
    )


def _assert_encoder_silence_identity(
    encoder_values: Mapping[str, Any], silence_profile: Mapping[str, Any]
) -> None:

    encoder_extras = encoder_values.get("extras", {})
    expected_silence = (
        encoder_extras.get("silence_artifact_profile")
        if isinstance(encoder_extras, Mapping)
        else None
    )
    compatible_duration = expected_silence == h3_silence_profile() and any(
        dict(silence_profile) == h3_silence_profile(pixel_frames=frames)
        for frames in (153, 158, 170)
    )
    if (
        expected_silence is not None
        and expected_silence != dict(silence_profile)
        and not compatible_duration
    ):
        raise BackendContractError(
            "H3 encoder contract was produced with a different silence artifact"
        )


def _assert_encoder_audio_identity(
    encoder_values: Mapping[str, Any],
    silence_profile: Mapping[str, Any],
    *,
    preencode_version: str,
    silence_latents: Any = None,
) -> None:

    version = str(encoder_values.get("format_version") or "")
    if version != str(preencode_version):
        raise BackendContractError(
            f"data.preencode_version={preencode_version!r} differs from the encoder contract "
            f"format_version={version!r}"
        )
    extras = encoder_values.get("extras", {})
    audio_profile = extras.get("audio_encoding_profile") if isinstance(extras, Mapping) else None
    if version == H3_PREENCODE_VERSION:
        if audio_profile is not None:
            raise BackendContractError(
                f"{H3_PREENCODE_VERSION} encoder contract must not declare per-sample audio"
            )
        return
    if version != H3_AV_PREENCODE_VERSION:
        raise BackendContractError(f"unsupported H3 preencode format_version {version!r}")
    if audio_profile != h3_audio_profile():
        raise BackendContractError(
            "H3 encoder contract was produced with a different audio encoding profile"
        )
    silence = dict(silence_profile)
    bound_silence = extras.get("silence_artifact_profile")
    if bound_silence != h3_silence_profile() or silence != h3_silence_profile():
        raise BackendContractError(
            f"{H3_AV_PREENCODE_VERSION} requires the bound 158f encoded silence that fills "
            "audio_present=0 rows"
        )
    for key in ("audio_sampling_rate", "audio_hop_length", "normalization", "posterior"):
        if audio_profile[key] != silence[key]:
            raise BackendContractError(
                f"H3 audio encoding profile and silence artifact disagree on {key}"
            )
    if silence_latents is None or h3_silence_digest(silence_latents) != extras.get(
        "silence_latents_digest"
    ):
        raise BackendContractError(
            "data.silence_latents_path does not hold the silence this h3.158f.av1 corpus was "
            "encoded with; use the preencode output's silence/h3-silence-158f.safetensors"
        )


def _collective_failures(
    dist: Any,
    topology: Topology,
    local_error: str,
) -> list[str]:
    errors = [local_error]
    if dist.is_initialized():
        errors = [""] * topology.raw_world_size
        group = get_error_group()
        if group is not None:
            dist.all_gather_object(errors, local_error, group=group)
        else:
            dist.all_gather_object(errors, local_error)
    return [error for error in errors if error]


def _collective_call(
    call: Any,
    *,
    dist: Any,
    topology: Topology,
    label: str,
) -> Any:

    result = None
    local_error = ""
    try:
        result = call()
    except Exception as exc:
        local_error = f"rank {topology.raw_rank}: {type(exc).__name__}: {exc}"
        print(f"[h3] {label} failed on {local_error}", file=sys.stderr, flush=True)
        traceback.print_exc()
    failures = _collective_failures(dist, topology, local_error)
    if failures:
        raise BackendContractError(f"H3 distributed {label} failed: " + " | ".join(failures))
    if result is None:
        raise BackendContractError(f"H3 distributed {label} produced no result")
    return result


def _load_h3_validation_plan(
    config: Mapping[str, Any],
    *,
    dist: Any,
    topology: Topology,
    sample_count: int,
) -> tuple[tuple[InferenceCase, ...] | None, Path, str, str]:
    path = (
        Path(str(config["runtime"]["output_dir"])).expanduser().resolve()
        / "validation"
        / "frozen-plan.json"
    )
    key = validation_plan_key("minimax_h3", config)

    def read_local() -> tuple[tuple[InferenceCase, ...] | None, str | None]:
        cases = load_validation_plan(
            path,
            backend="minimax_h3",
            plan_key=key,
            expected_count=sample_count,
        )
        digest = hashlib.sha256(path.read_bytes()).hexdigest() if cases is not None else None
        return cases, digest

    cases, digest = _collective_call(
        read_local,
        dist=dist,
        topology=topology,
        label="validation plan read",
    )
    states = [digest]
    if dist.is_initialized():
        states = [None] * topology.raw_world_size
        dist.all_gather_object(states, digest)
    present = [value for value in states if value is not None]
    if present and len(present) != len(states):
        raise BackendContractError(
            "frozen H3 validation plan exists on only part of the distributed world"
        )
    if len(set(present)) > 1:
        raise BackendContractError("frozen H3 validation plan differs between nodes")
    return cases, path, key, str(digest or "")


def _gather_h3_validation_cases(
    cases: Sequence[InferenceCase],
    *,
    dist: Any,
    topology: Topology,
) -> tuple[InferenceCase, ...]:
    partitions: list[Any] = [tuple(cases)]
    if dist.is_initialized():
        partitions = [None] * topology.raw_world_size
        dist.all_gather_object(partitions, tuple(cases))
    by_slot: dict[int, InferenceCase] = {}
    for partition in partitions:
        if not isinstance(partition, tuple):
            raise BackendContractError("H3 gathered an invalid validation case partition")
        for case in partition:
            if not isinstance(case, InferenceCase):
                raise BackendContractError("H3 gathered a non-InferenceCase validation value")
            previous = by_slot.setdefault(case.slot, case)
            if previous != case:
                raise BackendContractError(f"H3 SP peers disagree on validation slot {case.slot}")
    ordered = tuple(by_slot[slot] for slot in sorted(by_slot))
    if [case.slot for case in ordered] != list(range(len(ordered))):
        raise BackendContractError("H3 gathered validation slots are not complete")
    return ordered


def _publish_h3_validation_plan(
    path: Path,
    *,
    key: str,
    cases: Sequence[InferenceCase],
    dist: Any,
    topology: Topology,
) -> str:
    payload = validation_plan_payload(backend="minimax_h3", plan_key=key, cases=cases)
    digest = hashlib.sha256(payload).hexdigest()
    digests = [digest]
    if dist.is_initialized():
        digests = [None] * topology.raw_world_size
        dist.all_gather_object(digests, digest)
    if len(set(digests)) != 1:
        raise BackendContractError("H3 ranks disagree before freezing validation plan")
    local_error = ""
    if int(topology.local_rank) == 0:
        try:
            publish_validation_plan(
                path,
                backend="minimax_h3",
                plan_key=key,
                cases=cases,
            )
        except Exception as exc:
            local_error = f"rank {topology.raw_rank}: {type(exc).__name__}: {exc}"
    failures = _collective_failures(dist, topology, local_error)
    if failures:
        raise BackendContractError(
            "H3 validation plan publication failed collectively: " + " | ".join(failures)
        )
    if dist.is_initialized():
        dist.barrier()
    return digest


class SparkARTrainingRuntime:

    diagnostics: Any = None

    def __init__(self, config: Mapping[str, Any], *, defer_resume: bool = False) -> None:
        torch, _diffusers, _transformers = require_h3_runtime()
        import torch.distributed as dist

        from .ema import SparkARShardedEMA
        from .fsdp import finite_clip_norm, initialize_distributed, wrap_h3_fsdp
        from .lora import inject_h3_lora
        from .optimizer import FP32MasterAdamW

        self.torch = torch
        self.dist = dist
        self.config = config
        self.model_cfg = config["model"]
        self.train_cfg = config["train"]
        self.stage = str(self.train_cfg["stage"])
        self.audio_loss_weight = float(self.train_cfg.get("audio_loss_weight", 0.0))
        self.audio_visual = str(config["data"].get("preencode_version")) == H3_AV_PREENCODE_VERSION
        self.audio_condition = h3_audio_condition(
            self.train_cfg, preencode_version=str(config["data"].get("preencode_version"))
        )
        self.extra_roles: dict[str, Any] = {}
        self.student_step = 0
        self.checkpoint_cfg = config["checkpoint"]
        self.runtime_cfg = config["runtime"]
        sp_size = int(config["distributed"]["sequence_parallel_size"])
        provisional = _topology(sp_size=sp_size, require_torchrun=True)
        configured_world = int(config["distributed"]["world_size"])
        if provisional.raw_world_size != configured_world:
            raise BackendContractError(
                f"torchrun WORLD_SIZE={provisional.raw_world_size} differs from "
                f"configured H3 world_size={configured_world}"
            )
        initialize_distributed(sp_size=sp_size, local_rank=provisional.local_rank)
        self.topology = Topology.from_environ(sp_size)
        self.rank = self.topology.raw_rank
        self.device = torch.device("cuda", self.topology.local_rank)
        self.is_main = self.rank == 0
        identity = rng_identity("minimax_h3", int(config["data"].get("seed", 42)), self.topology)
        seed_process(identity.model_init_seed)
        self.cpu_state_profile = self.train_cfg["fsdp"].get("execution_profile") in {"training_cpu_state_v1", "stage1_cpu_input_offload_v1"}
        modules = load_transformer(
            self.model_cfg, device=torch.device("cpu") if self.cpu_state_profile else self.device
        )
        if _uses_anyflow(self.train_cfg):
            modules.transformer.enable_anyflow(float(self.train_cfg["anyflow_gate"]))
            modules.fp32_fsdp_units = (
                *modules.fp32_fsdp_units,
                modules.transformer.delta_embedding.linear_1,
                modules.transformer.delta_embedding.linear_2,
            )
        modules.transformer.train().requires_grad_(False)
        base_model = _base_model_load_receipt(self.model_cfg, modules.transformer)
        if self.train_cfg.get("deterministic_attention", False):
            modules.transformer.use_deterministic_refiner_attention()
        rola_config = _attach_rola(self.model_cfg, modules.transformer)
        wrapped, self.lora = inject_h3_lora(
            modules.transformer,
            self.model_cfg["adapter"],
            base_identity=base_model,
        )
        _register_rola(self.lora, rola_config)
        self.sgf_plus = _enable_sgf_plus(self.model_cfg, modules.transformer, self.lora)
        from .qat import install_h3_qat, qat_config

        self.qat = install_h3_qat(wrapped, self.lora, qat_config(self.train_cfg))
        if self.qat is not None and self.rank == 0:
            print(f"[h3-qat] {self.qat.metadata()}", flush=True)
        if config["runtime"].get("block_memory_trace", False):
            _install_block_memory_trace(wrapped, modules.transformer_block_cls, rank=self.rank, device=self.device)
        self.model = wrap_h3_fsdp(
            wrapped,
            local_rank=self.topology.local_rank,
            transformer_block_cls=modules.transformer_block_cls,
            fp32_units=modules.fp32_fsdp_units,
            ignored_parameters=self.lora.parameters,
            activation_checkpointing=bool(self.train_cfg["fsdp"]["activation_checkpointing"]),
            frozen_base_shard_size=self.train_cfg["fsdp"].get("frozen_base_shard_size"),
            prefetch=not self.cpu_state_profile,
            activation_input_offload_blocks=int(self.train_cfg["fsdp"].get("activation_input_offload_blocks", 0)),
            activation_input_pin_memory=bool(self.train_cfg["fsdp"].get("activation_input_pin_memory", True)),
        )
        self._weights_id = _base_weights_label(self.model_cfg)
        initialization = _student_initialization(config)
        if initialization is not None:
            from .weights import load_initial_weights

            self._weights_id = load_initial_weights(initialization, self.lora)
            from .qat import checkpoint_qat

            if self.qat is None and checkpoint_qat(str(initialization["path"])) is not None:
                raise BackendContractError(
                    "H3 initialization checkpoint was trained with train.qat; set train.qat to keep it quantized"
                )
        self.objective_seed = int(identity.objective_seed)
        optimizer_cfg = self.train_cfg["optimizer"]
        self.optimizer = FP32MasterAdamW(
            self.lora.parameters,
            lr=float(optimizer_cfg["learning_rate"]),
            betas=tuple(float(value) for value in optimizer_cfg.get("betas", (0.9, 0.95))),
            eps=float(optimizer_cfg.get("epsilon", 1.0e-8)),
            weight_decay=float(optimizer_cfg.get("weight_decay", 0.01)),
            state_device="cpu" if self.cpu_state_profile or optimizer_cfg.get("state_device") == "cpu" else None,
        )
        warmup = int(optimizer_cfg["warmup_steps"])
        total = int(self.train_cfg["max_steps"])

        def lr_scale(step: int) -> float:
            if step < warmup:
                return float(step) / max(1, warmup)
            progress = min(1.0, (step - warmup) / max(1, total - warmup))
            minimum = float(optimizer_cfg.get("min_lr_ratio", 0.1))
            return minimum + (1.0 - minimum) * 0.5 * (1.0 + math.cos(math.pi * progress))

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_scale)
        self.ema = (
            None
            if self.stage == "stage2"
            else SparkARShardedEMA(
                self.model,
                decay=float(self.checkpoint_cfg["ema"]["decay"]),
                device=self.checkpoint_cfg["ema"].get("device", self.device),
                trainable_only=True,
            )
        )
        self.reader = _reader(config, self.topology)
        self.silence, silence_profile = load_silence_latents(
            str(config["data"]["silence_latents_path"]),
            pixel_frames=153
            if self.stage == "stage1" and self.train_cfg.get("audio_layout", "prefix") != "chunk_causal"
            else 158,
        )
        _assert_encoder_silence_identity(self.reader.encoder_profile, silence_profile)
        _assert_encoder_audio_identity(
            self.reader.encoder_profile,
            silence_profile,
            preencode_version=str(config["data"]["preencode_version"]),
            silence_latents=self.silence,
        )
        if self.audio_visual:
            self.reader.bind_silence_latents(self.silence)
        torch.manual_seed(self.objective_seed)
        torch.cuda.manual_seed_all(self.objective_seed)
        self.cd_teacher = None
        self._cd_reference: dict[tuple[str, int], Any] = {}
        self._cd_first: dict[str, Any] = {}
        causal_cd = self.stage == "stage1" and self.train_cfg.get("objective") == "causal_cd"
        if causal_cd:
            self.cd_teacher = self._load_cd_teacher()
        self.core = self._make_core()
        if causal_cd:
            self.core.cd_teacher = self.cd_teacher
            self.core.cd_target = lambda: self.ema.swapped_into(self.model)
            self.core.finite_guard = lambda *values, label: self._check_finite(*values, label=label)
        self.contract = _checkpoint_contract(
            encoder_profile=self.reader.encoder_profile,
            silence_profile=silence_profile,
            base_model=base_model,
            config=config,
            initialization=(
                {"student": self._weights_id, "cd_teacher": f"{self.cd_teacher.identity}:shared_base"}
                if causal_cd
                else None
            ),
        )
        self._global_step = 0
        self._finite_clip_norm = finite_clip_norm
        if "diagnostics" in self.train_cfg:
            from .diagnostics import SparkARDiagnosticsConfig, SparkARStepDiagnostics

            diagnostics_cfg = SparkARDiagnosticsConfig.from_mapping(self.train_cfg["diagnostics"])
            if diagnostics_cfg.enabled:
                self.diagnostics = SparkARStepDiagnostics(
                    diagnostics_cfg,
                    torch=self.torch,
                    dist=self.dist,
                    device=self.device,
                    raw_world_size=self.topology.raw_world_size,
                )
        resume = str(self.checkpoint_cfg.get("resume_from") or "").strip()
        if resume and not defer_resume:
            self.load_checkpoint(resume)

    def _load_cd_teacher(self) -> Any:

        from .causal_cd import assert_ema_source_departed, assert_teacher_profile_matches
        from .config import H3_STAGE0P5_AV_MAX_EMA_RESIDUAL
        from .crossdistill import SparkARSharedBasePCMTeacher

        spec = dict(self.checkpoint_cfg["initialization"]["cd_teacher"])
        spec.setdefault("weight_source", "live")
        assert_teacher_profile_matches(spec["path"], self.train_cfg)
        if spec["weight_source"] == "ema":
            assert_ema_source_departed(spec["path"], max_residual=H3_STAGE0P5_AV_MAX_EMA_RESIDUAL)
        torch = self.torch
        cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state(self.device)
        try:
            teacher = SparkARSharedBasePCMTeacher(self.lora, spec)
        finally:
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(cuda_rng, self.device)
        if self.is_main:
            print(f"[h3-cd-init] cd_teacher={teacher.identity}:shared_base", flush=True)
        return teacher

    def _make_core(self) -> Any:
        if self.stage == "stage1":
            core_class = _stage1_core_class(self.train_cfg)

            validation_silence = None
            if self.train_cfg.get("audio_layout", "prefix") != "chunk_causal":
                validation_silence, _ = load_silence_latents(
                    str(self.config["data"]["silence_latents_path"]),
                    pixel_frames=170,
                )
            return core_class(
                self.model,
                self.silence,
                self.device,
                self.train_cfg,
                validation_silence=validation_silence,
            )
        return SparkARStage0p5Core(self.model, self.silence, self.device)

    @property
    def global_step(self) -> int:
        return self._global_step

    def zero_grad(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)

    def _next_batch(self, stream: Any | None = None) -> Any:
        source = self.reader if stream is None else stream
        return source.next()

    def _next_batch_collective(self, stream: Any | None = None) -> Any:

        return _collective_call(
            lambda: self._next_batch(stream),
            dist=self.dist,
            topology=self.topology,
            label="data preflight",
        )

    def _check_finite(self, *values: Any, label: str) -> None:
        from .torch_flow import check_finite

        def check() -> bool:
            check_finite(*values, label=label)
            return True

        _collective_call(check, dist=self.dist, topology=self.topology, label=label)

    def _noise_identity(self) -> tuple[int, str]:
        state = self.torch.cuda.get_rng_state(self.device).cpu().numpy().tobytes()
        digest = hashlib.blake2s(state).digest()
        return int.from_bytes(digest[:8], "little") & 0x7FFFFFFF, digest.hex()

    def train_microbatch(self, micro_index: int, grad_accum: int) -> MicrobatchResult:
        if micro_index == 0:
            self._step_started = time.monotonic()
            self.torch.cuda.reset_peak_memory_stats(self.device)
            if self.diagnostics is not None:
                self.diagnostics.step_begin()
        batch = self._next_batch_collective()
        if hasattr(self.core, "set_training_step"):
            self.core.set_training_step(self._global_step)
        noise_seed, _ = self._noise_identity()
        identity = BatchIdentity(
            sample_ids=(batch.sample_id,),
            start_frames=(batch.start_frame,),
            noise_seeds=(noise_seed,),
            checkpoint_id=self._weights_id,
            plan_fingerprint=batch.plan_fingerprint,
        )
        should_sync = micro_index == grad_accum - 1
        context = (
            nullcontext()
            if should_sync or not hasattr(self.model, "no_sync")
            else self.model.no_sync()
        )
        parts = None
        with context:
            if self.audio_visual:
                parts = self.core.forward_losses(
                    batch,
                    noise_seed=None,
                    audio_loss_weight=self.audio_loss_weight,
                    audio_condition=self.audio_condition,
                )
                loss = parts.total
            else:
                loss = self.core.forward_loss(batch, noise_seed=None)
            scaled_loss = loss / (int(grad_accum) * get_sp_size())
            self._check_finite(loss, scaled_loss, label=f"{self.stage} loss")
            assert_no_weight_swap_active("before backward")
            scaled_loss.backward()
            assert_no_weight_swap_active("after backward")
        loss_value = float(loss.item())
        losses = {str(self.train_cfg["objective"]): loss_value}
        if parts is not None and parts.audio is not None:
            audio_sum, present_sum, samples = self._reduce_audio_terms(
                float(parts.audio.item()), bool(parts.audio_present)
            )
            name = "cd" if self.train_cfg["objective"] == "causal_cd" else "flow_matching"
            losses.update(
                {
                    f"video_{name}": float(parts.video.item()),
                    f"audio_{name}": audio_sum / present_sum if present_sum else 0.0,
                    "audio_present_fraction": present_sum / samples,
                }
            )
        if parts is not None and getattr(parts, "diagnostics", None) is not None:
            if "cd_level" in parts.diagnostics:
                if self.diagnostics is not None:
                    self.diagnostics.note_cd_level(int(parts.diagnostics["cd_level"]))
                losses.update(self._reduce_cd_diagnostics(parts.diagnostics))
            else:
                losses.update(self._reduce_anyflow_diagnostics(parts.diagnostics))
        if parts is not None and parts.audio is not None and self._audio_loss_probe_due():
            losses.update(self._audio_loss_gradient_probe(batch, noise_seed))
        return MicrobatchResult(identity=identity, losses=losses)

    def _audio_loss_probe_due(self) -> bool:

        value = os.environ.get("SPARKSTREAMER_H3_AUDIO_LOSS_PROBE", "").strip()
        if not value:
            return False
        if not value.isdigit() or int(value) < 1:
            raise ConfigurationError("SPARKSTREAMER_H3_AUDIO_LOSS_PROBE must be a positive step interval")
        return self._global_step % int(value) == 0

    def _audio_loss_gradient_probe(self, batch: Any, seed: int) -> dict[str, float]:

        params = tuple(self.lora.parameters)
        stash = [None if p.grad is None else p.grad.detach().to("cpu", copy=True) for p in params]
        for p in params:
            p.grad = None
        grads = {}
        for name in ("video", "audio"):
            parts = self.core.forward_losses(
                batch, noise_seed=seed, audio_loss_weight=1.0, audio_condition=self.audio_condition
            )
            term = parts.video if name == "video" else parts.audio
            self._check_finite(term, label=f"{self.stage} audio-loss probe {name}")
            (term / get_sp_size()).backward()
            del parts, term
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

    def _reduce_cd_diagnostics(self, diagnostics: Mapping[str, Any]) -> dict[str, float]:

        intervals = int(self.core.cd.num_intervals)
        values = self.torch.zeros((4, 7), dtype=self.torch.float64, device=self.device)
        level = int(diagnostics["cd_level"])
        present = 1.0 if diagnostics["audio_present"] else 0.0
        dv, da = float(diagnostics["cd_dsigma_v"]) ** 2, float(diagnostics["cd_dsigma_a"]) ** 2
        video, audio = float(diagnostics["cd_video"]), float(diagnostics["cd_audio"])
        values[min(3, level * 4 // intervals)] = self.torch.tensor(
            [1.0, video, video / dv if dv else 0.0, present * audio, present * audio / da if da else 0.0, present, level],
            dtype=self.torch.float64,
            device=self.device,
        )
        if self.dist.is_initialized():
            self.dist.all_reduce(values)
        out = {}
        width = intervals // 4
        for k, (count, video_sum, video_rel, audio_sum, audio_rel, audio_count, level_sum) in enumerate(values.tolist()):
            tag = f"{k * width}_{(k + 1) * width}"
            out[f"cd_samples_{tag}"] = count
            out[f"cd_audio_samples_{tag}"] = audio_count
            out[f"cd_video_sum_{tag}"] = video_sum
            out[f"cd_video_over_dsigma2_sum_{tag}"] = video_rel
            out[f"cd_audio_sum_{tag}"] = audio_sum
            out[f"cd_audio_over_dsigma2_sum_{tag}"] = audio_rel
        return out

    def _reduce_anyflow_diagnostics(self, diagnostics: Mapping[str, Any]) -> dict[str, float]:

        values = self.torch.zeros((len(_ANYFLOW_SAMPLE_TYPES), 4), dtype=self.torch.float64, device=self.device)
        row = int(diagnostics["sample_type"])
        present = 1.0 if diagnostics["audio_present"] else 0.0
        values[row] = self.torch.tensor(
            [float(diagnostics["video_residual"]), 1.0, present * float(diagnostics["audio_residual"]), present],
            dtype=self.torch.float64,
            device=self.device,
        )
        if self.dist.is_initialized():
            self.dist.all_reduce(values)
        out = {}
        for name, (video, count, audio, audio_count) in zip(_ANYFLOW_SAMPLE_TYPES, values.tolist()):
            if count:
                out[f"anyflow_video_residual_{name}"] = video / count
            if audio_count:
                out[f"anyflow_audio_residual_{name}"] = audio / audio_count
        return out

    def _reduce_audio_terms(self, masked_audio: float, present: bool) -> tuple[float, float, float]:

        values = self.torch.tensor(
            [masked_audio, 1.0 if present else 0.0, 1.0],
            dtype=self.torch.float64,
            device=self.device,
        )
        if self.dist.is_initialized():
            self.dist.all_reduce(values)
        audio_sum, present_sum, samples = (float(value) for value in values.tolist())
        return audio_sum, present_sum, samples

    def assert_sp_peer_identity(self, identity: BatchIdentity) -> None:
        del identity

    def prepare_optimizer_step(self) -> GradientStatus:
        sync_lora_gradients(self.lora.parameters)
        if self.diagnostics is not None:
            self.diagnostics.record_gradients(self.lora.parameter_by_key, self.model.parameters())
        finite, norm = self._finite_clip_norm(
            (parameter for parameter in self.model.parameters() if parameter.requires_grad),
            float(self.train_cfg["optimizer"].get("gradient_clip", 1.0)),
        )
        return GradientStatus(finite=finite, norm=norm)

    def optimizer_step(self) -> None:
        assert_no_weight_swap_active("the optimizer step")
        self._optimizer_step_lr = float(self.optimizer.param_groups[0]["lr"])
        if self.diagnostics is not None:
            self.diagnostics.before_update(
                self._global_step + 1, self.lora.parameter_by_key, self.model.parameters(), self.optimizer
            )
        self.optimizer.step()
        if self.diagnostics is not None:
            self.diagnostics.after_update(self.lora.parameter_by_key, self.model.parameters(), self.optimizer)

    def scheduler_step(self) -> None:
        self.scheduler.step()

    def ema_update(self, step: int) -> None:
        ema_cfg = self.checkpoint_cfg["ema"]
        if step >= int(ema_cfg["start_step"]) and step % int(ema_cfg["update_every_steps"]) == 0:
            self.ema.update(self.model)

    def set_global_step(self, step: int) -> None:
        self._global_step = int(step)

    def _rank_state(self) -> dict[str, Any]:
        return {
            "reader": self.reader.state_dict(),
            "python_rng": encode_python_rng_state(random.getstate()),
            "numpy_rng": encode_numpy_rng_state(np.random.get_state()),
            "torch_rng": self.torch.get_rng_state(),
            "cuda_rng": self.torch.cuda.get_rng_state(self.device).cpu(),
        }

    def save_checkpoint(self, step: int) -> str:
        torch, dist = self.torch, self.dist
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        local_state = self._rank_state()
        if dist.is_initialized():
            rank_states: list[Any] = [None] * self.topology.raw_world_size
            dist.all_gather_object(rank_states, local_state)
        else:
            rank_states = [local_state]
        checkpoint_id = ""
        save_error = ""
        if self.is_main:
            try:
                target = checkpoint_model_dir(
                    str(self.runtime_cfg["output_dir"]),
                    step=int(step),
                    width=6,
                )
                with CheckpointTransaction(target) as transaction:
                    torch.save(
                        {
                            "metadata": self.lora.metadata(),
                            "state": {
                                key: value.detach().cpu()
                                for key, value in self.lora.state_dict().items()
                            },
                        },
                        transaction.path / "adapter.pt",
                    )
                    torch.save(self.optimizer.state_dict(), transaction.path / "optimizer.pt")
                    torch.save(self.scheduler.state_dict(), transaction.path / "scheduler.pt")
                    torch.save(
                        self.ema.state_dict() if self.ema is not None else None,
                        transaction.path / "ema.pt",
                    )
                    for role, state in self.extra_roles.items():
                        torch.save(
                            {
                                "adapter": {
                                    key: value.detach().cpu()
                                    for key, value in state["lora"].state_dict().items()
                                },
                                "optimizer": state["optimizer"].state_dict(),
                                "scheduler": state["scheduler"].state_dict(),
                                "parameter_keys": list(state["lora"].parameter_by_key),
                                "global_step": int(step),
                                "student_step": self.student_step,
                            },
                            transaction.path / f"{role}.pt",
                        )
                    torch.save(rank_states, transaction.path / "rank-state.pt")
                    torch.save(
                        {
                            "global_step": int(step),
                            "weights_id": self._weights_id,
                            "student_step": self.student_step,
                        },
                        transaction.path / "runtime.pt",
                    )
                    verified = transaction.commit(
                        step=int(step),
                        contract=self.contract,
                        required_components=(
                            "adapter.pt",
                            "optimizer.pt",
                            "scheduler.pt",
                            "ema.pt",
                            "rank-state.pt",
                            "runtime.pt",
                            *(f"{role}.pt" for role in self.extra_roles),
                        ),
                        metadata={
                            "roles": {
                                "adapter.pt": "trainable_model",
                                "optimizer.pt": "fp32_master_optimizer",
                                "scheduler.pt": "lr_scheduler",
                                "ema.pt": "fp32_rank_local_ema",
                                "rank-state.pt": "per_raw_rank_rng_and_reader",
                                "runtime.pt": "optimizer_step_and_weight_parent",
                            },
                            "base_model_saved": False,
                            "base_model_reason": "immutable official checkpoint identity",
                        },
                    )
                    checkpoint_id = verified.manifest_digest
            except Exception as exc:
                save_error = f"rank 0: {type(exc).__name__}: {exc}"
        if dist.is_initialized():
            values = [save_error, checkpoint_id]
            dist.broadcast_object_list(values, src=0)
            save_error, checkpoint_id = str(values[0]), str(values[1])
            if save_error:
                raise BackendContractError(f"H3 distributed checkpoint commit failed: {save_error}")
            dist.barrier()
        elif save_error:
            raise BackendContractError(f"H3 checkpoint commit failed: {save_error}")
        self._weights_id = checkpoint_id
        return checkpoint_id

    def load_checkpoint(self, path: str) -> None:
        torch = self.torch
        verified = _collective_call(
            lambda: self._verify_resume_checkpoint(path),
            dist=self.dist,
            topology=self.topology,
            label="checkpoint verification",
        )

        def validate_reader_state() -> Mapping[str, Any]:
            rank_states = torch.load(
                verified.path / "rank-state.pt", map_location="cpu", weights_only=True
            )
            if len(rank_states) != self.topology.raw_world_size:
                raise BackendContractError("H3 checkpoint raw-rank state count differs")
            rank_state = rank_states[self.rank]
            self.reader.validate_state_dict(rank_state["reader"])
            return rank_state

        rank_state = _collective_call(
            validate_reader_state,
            dist=self.dist,
            topology=self.topology,
            label="checkpoint reader verification",
        )

        def restore_local_state() -> Mapping[str, Any]:
            root = verified.path
            train_cfg = getattr(self, "train_cfg", {}) or {}
            fsdp_cfg = train_cfg.get("fsdp", {}) or {}
            cpu_placement = (
                getattr(self, "cpu_state_profile", False)
                or train_cfg.get("optimizer", {}).get("state_device") == "cpu"
                or train_cfg.get("critic_optimizer", {}).get("state_device") == "cpu"
                or bool(fsdp_cfg.get("cpu_offload_roles"))
            )
            large_load_kwargs = {"mmap": True} if cpu_placement else {}
            runtime = torch.load(root / "runtime.pt", map_location="cpu", weights_only=True)
            if int(runtime["global_step"]) != verified.step:
                raise BackendContractError("H3 checkpoint runtime step differs from manifest")
            if self.stage == "stage2":
                profile = verified.contract.extras.get("training_profile", {})
                ratio = int(profile.get("critic_updates_per_student", 5))
                if int(runtime.get("student_step", -1)) != max(0, (verified.step - 1) // ratio):
                    raise BackendContractError("H3 SGF checkpoint student update count differs")
            self.scheduler.load_state_dict(
                torch.load(root / "scheduler.pt", map_location="cpu", weights_only=True)
            )
            local_world = int(getattr(self.topology, "local_world_size", 1))
            local_rank = int(getattr(self.topology, "local_rank", 0))
            error_group = get_error_group()
            load_error = None
            for local in range(local_world):
                if local_rank == local and load_error is None:
                    try:
                        adapter = torch.load(
                            root / "adapter.pt", map_location="cpu", weights_only=True, **large_load_kwargs
                        )
                        if adapter.get("metadata") != self.lora.metadata():
                            raise BackendContractError("H3 LoRA metadata differs at resume")
                        self.lora.load_state_dict(adapter["state"], broadcast=False)
                        del adapter
                        self.optimizer.load_state_dict(
                            torch.load(root / "optimizer.pt", map_location="cpu", weights_only=True, **large_load_kwargs)
                        )
                        ema_state = torch.load(root / "ema.pt", map_location="cpu", weights_only=True, **large_load_kwargs)
                        if ema_state is None:
                            if self.stage != "stage2":
                                raise BackendContractError("H3 checkpoint is missing EMA state")
                            self.ema = None
                        else:
                            if self.ema is None:
                                from .ema import SparkARShardedEMA

                                self.ema = SparkARShardedEMA(
                                    self.model,
                                    decay=float(ema_state["decay"]),
                                    device=self.checkpoint_cfg["ema"].get("device", self.device),
                                )
                            self.ema.load_state_dict(ema_state, self.model)
                        del ema_state
                        for role, state in self.extra_roles.items():
                            saved = torch.load(root / f"{role}.pt", map_location="cpu", weights_only=True, **large_load_kwargs)
                            if (
                                saved["parameter_keys"] != list(state["lora"].parameter_by_key)
                                or saved["global_step"] != verified.step
                                or saved["student_step"] != runtime["student_step"]
                            ):
                                raise BackendContractError(f"H3 {role} checkpoint identity differs")
                            state["lora"].load_state_dict(saved["adapter"], broadcast=False)
                            state["optimizer"].load_state_dict(saved["optimizer"])
                            state["scheduler"].load_state_dict(saved["scheduler"])
                            del saved
                    except Exception as exc:
                        load_error = exc
                if self.dist.is_initialized():
                    if error_group is not None:
                        self.dist.barrier(group=error_group)
                    else:
                        self.dist.barrier()
            if load_error is not None:
                raise load_error
            self.reader.load_state_dict(rank_state["reader"])
            random.setstate(decode_python_rng_state(rank_state["python_rng"]))
            np.random.set_state(decode_numpy_rng_state(rank_state["numpy_rng"]))
            torch.set_rng_state(rank_state["torch_rng"])
            torch.cuda.set_rng_state(rank_state["cuda_rng"], self.device)
            return runtime

        runtime = _collective_call(
            restore_local_state,
            dist=self.dist,
            topology=self.topology,
            label="checkpoint restore",
        )
        if int(runtime["global_step"]) != verified.step:
            raise BackendContractError("H3 checkpoint runtime step differs from manifest")
        self._global_step = verified.step
        self.student_step = int(runtime.get("student_step", 0))
        self._weights_id = verified.manifest_digest
        torch.cuda.empty_cache()

    def _verify_resume_checkpoint(self, path: str) -> Any:
        verified = verify_checkpoint(path)
        semantics = verified.contract.extras.get("resume_semantics", {})
        if semantics.get("version") != "h3-exact-resume.v2":
            raise BackendContractError(
                "H3 checkpoint lacks compatible exact-resume evidence; use its weights "
                "for explicit initialization of a new run instead"
            )
        assert_resume_compatible(self.contract, verified.contract)
        return verified

    def _validation_generator(
        self, generate_audio: bool, settings: Any = None
    ) -> tuple[Any, str | None]:

        if generate_audio:
            joint = self.core.generate_joint
            if settings is not None:
                joint = settings.bind(self.core, joint)
            return joint, "generated" if self.audio_visual else None
        if not self.audio_visual:
            return self.core.generate, None
        condition = self.audio_condition

        def generate(batch: Any, *, noise_seed: int, num_inference_steps: int) -> Any:
            return self.core.generate(
                batch,
                noise_seed=noise_seed,
                num_inference_steps=num_inference_steps,
                audio_condition=condition,
            )

        return generate, condition

    def validate(self, step: int) -> Mapping[str, Any]:
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
        python_rng, numpy_rng = random.getstate(), np.random.get_state()
        cpu_rng = self.torch.get_rng_state()
        cuda_rng = self.torch.cuda.get_rng_state(self.device)
        try:
            return self._validate(step)
        finally:
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)
            self.torch.set_rng_state(cpu_rng)
            self.torch.cuda.set_rng_state(cuda_rng, self.device)

    def _gather_validation_case_records(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        parts: list[Any] = [records]
        if self.dist.is_initialized():
            parts = [None] * self.topology.raw_world_size
            self.dist.all_gather_object(parts, records)
        merged = [record for part in parts for record in part]
        return sorted(merged, key=lambda record: (record["sample_id"], record["seed"]))

    def _validation_loss(self) -> Mapping[str, Any]:
        from .flow_matching_loss import H3_VALIDATION_NOISE_LEVELS, h3_flow_matching_weight

        torch = self.torch
        validation = self.config["validation"]
        levels = tuple(float(s) for s in validation.get("loss_noise_levels", H3_VALIDATION_NOISE_LEVELS))
        sample_count, num_waves = _validation_schedule(validation, self.topology)

        def open_stream() -> Any:
            opened = _reader(
                self.config,
                self.topology,
                index_field="test_index",
                fixed_validation=True,
                fixed_validation_sample_count=sample_count,
            )
            if self.audio_visual:
                opened.bind_silence_latents(self.silence)
            return opened

        stream = _collective_call(
            open_stream,
            dist=self.dist,
            topology=self.topology,
            label="validation reader setup",
        )
        batches = []
        try:
            if hasattr(stream, "prepare"):
                stream.prepare(self.dist)
            for _ in range(num_waves):
                batch = self._next_batch_collective(stream)
                seed = int(batch.validation_noise_seed)
                self.assert_sp_peer_identity(
                    BatchIdentity(
                        (batch.sample_id,), (batch.start_frame,), (seed,), self._weights_id, batch.plan_fingerprint
                    )
                )
                batches.append((batch, seed))
        finally:
            stream.close()
        report: dict[str, Any] = {"noise_levels": list(levels), "cases": sample_count}
        camera_conditions, camera_chunks = ("own",), ()
        if "loss_camera_conditions" in validation:
            from .stage1_camera_validation import parse_loss_camera

            camera_conditions, camera_chunks = parse_loss_camera(validation)
        camera_extra = [c for c in camera_conditions if c != "own"]
        was_training = self.model.training
        self.model.eval()
        try:
            for name in map(str, validation["passes"]):
                if name == "ema" and self.ema is None:
                    continue
                context = self.ema.swapped_into(self.model) if name == "ema" else nullcontext()
                totals = torch.zeros(len(levels), device=self.device, dtype=torch.float64)
                chunk_audio = self.train_cfg.get("audio_layout", "prefix") == "chunk_causal"
                audio_totals = torch.zeros(len(levels) + 1, device=self.device, dtype=torch.float64)
                local_cases: list[dict[str, Any]] = []
                with context, torch.no_grad():
                    for batch, seed in batches:
                        case_raw: list[Any] = []
                        for index, level in enumerate(levels):
                            if not chunk_audio:
                                totals[index] += self.core.forward_loss(batch, noise_seed=seed, noise_level=level).double()
                                continue
                            parts = self.core.forward_losses(
                                batch,
                                noise_seed=seed,
                                noise_level=level,
                                audio_loss_weight=1.0,
                                audio_condition=self.audio_condition,
                            )
                            totals[index] += parts.video.double()
                            audio_totals[index] += parts.audio.double()
                            if parts.raw_mse is not None:
                                case_raw.append(parts.raw_mse)
                        if chunk_audio and parts.audio_present:
                            audio_totals[-1] += 1.0
                        if case_raw:
                            record = {
                                "sample_id": str(batch.sample_id),
                                "seed": int(seed),
                                "audio_present": bool(case_raw[0]["audio_present"]),
                                "video_raw_mse": [float(r["video"]) for r in case_raw],
                                "video_block_raw_mse": [r["video_blocks"].tolist() for r in case_raw],
                                "audio_raw_mse": [float(r["audio"]) for r in case_raw],
                                "audio_sigma": [float(r["audio_sigma"]) for r in case_raw],
                            }
                            if camera_extra:
                                record["camera"] = self._camera_counterfactual_raw(
                                    batch, seed, levels, camera_extra, camera_chunks
                                )
                            local_cases.append(record)
                if get_sp_rank() != 0:
                    totals.zero_()
                    audio_totals.zero_()
                if self.dist.is_initialized():
                    self.dist.all_reduce(totals)
                    if chunk_audio:
                        self.dist.all_reduce(audio_totals)
                means = (totals / sample_count).tolist()
                report[name] = {"mean": sum(means) / len(means), "by_noise_level": dict(zip(map(str, levels), means))}
                if local_cases or chunk_audio:
                    per_case = self._gather_validation_case_records(local_cases if get_sp_rank() == 0 else [])
                    if per_case:
                        report[name]["per_case"] = per_case
                        report.setdefault("case_ids", [c["sample_id"] for c in per_case])
                        if camera_extra:
                            from .stage1_camera_validation import camera_delta_report

                            report[name]["camera"] = camera_delta_report(
                                per_case, levels, camera_conditions, camera_chunks
                            )
                if chunk_audio:
                    present = float(audio_totals[-1])
                    audio_means = [float(value) / present if present else 0.0 for value in audio_totals[:-1]]
                    report[name]["audio"] = {
                        "cases_with_audio": int(present),
                        "mean": sum(audio_means) / len(audio_means),
                        "by_video_noise_level": dict(zip(map(str, levels), audio_means)),
                    }
                if self.core.flow_matching is not None:
                    weights = h3_flow_matching_weight(
                        torch.tensor(levels, dtype=torch.float64), self.core.flow_matching.weighting
                    ).tolist()
                    report[name]["raw_mse_by_noise_level"] = {
                        str(level): mean / weight for level, mean, weight in zip(levels, means, weights)
                    }
                elif chunk_audio:
                    report[name]["raw_mse_by_noise_level"] = dict(report[name]["by_noise_level"])
            if getattr(self.core, "cd", None) is not None:
                report["cd"] = self._validation_cd(batches, sample_count)
        finally:
            self.model.train(was_training)
        return report

    def _validation_cd(self, batches: Sequence[Any], sample_count: int) -> dict[str, Any]:

        from .causal_cd_config import SparkARCDValidation

        torch = self.torch
        core = self.core
        spec = SparkARCDValidation.from_mapping(self.config["validation"].get("cd"), core.cd, sample_count)
        dp = int(self.topology.dp_world_size)
        waves = min(len(batches), max(1, -(-spec.reference_cases // dp)))
        cases = []
        with torch.no_grad():
            for batch, seed in batches[:waves]:
                draw = core.cd_case(batch, noise_seed=seed, audio_condition=self.audio_condition)
                key = (str(batch.sample_id), int(seed))
                if key not in self._cd_reference:
                    self._cd_reference[key] = core.cd_reference(draw, spec.node_levels)
                cases.append((draw, self._cd_reference[key], core.cd_consistency_pairs(draw, spec.pair_levels)))
        report: dict[str, Any] = {
            "node_levels": list(spec.node_levels),
            "pair_levels": list(spec.pair_levels),
            "cases": min(sample_count, waves * dp),
            "reference": "teacher Euler trajectory over the whole grid, from the case's fixed noise",
        }

        def reduce(values: Any) -> Any:
            if get_sp_rank() != 0:
                values.zero_()
            if self.dist.is_initialized():
                self.dist.all_reduce(values)
            return values.tolist()

        for name in map(str, self.config["validation"]["passes"]):
            if name == "ema" and self.ema is None:
                continue
            context = self.ema.swapped_into(self.model) if name == "ema" else nullcontext()
            nodes = torch.zeros((len(spec.node_levels), 4), dtype=torch.float64, device=self.device)
            pairs = torch.zeros((len(spec.pair_levels), 6), dtype=torch.float64, device=self.device)
            with context, torch.no_grad():
                for draw, states, consistency in cases:
                    present = float(draw.present)
                    for row, (n, (video, audio)) in enumerate(core.cd_node_errors(draw, states, spec.node_levels).items()):
                        nodes[row] += torch.tensor(
                            [float(video), float(audio), 1.0, present], dtype=torch.float64, device=self.device
                        )
                    for row, (n, (video, audio, dv, da)) in enumerate(core.cd_self_consistency(draw, consistency).items()):
                        pairs[row] += torch.tensor(
                            [float(video), float(audio), 1.0, present, dv * dv, da * da],
                            dtype=torch.float64,
                            device=self.device,
                        )
            node_sums, pair_sums = reduce(nodes), reduce(pairs)
            node_report, pair_report = {}, {}
            first = self._cd_first.setdefault(name, {})
            for n, (video, audio, count, present) in zip(spec.node_levels, node_sums):
                entry = {"video": video / count if count else None, "audio": audio / present if present else None}
                base = first.setdefault(n, dict(entry))
                for modality in ("video", "audio"):
                    if entry[modality] is not None and base[modality]:
                        entry[f"{modality}_over_first"] = entry[modality] / base[modality]
                node_report[str(n)] = entry
            for n, (video, audio, count, present, dsigma_v2, dsigma_a2) in zip(spec.pair_levels, pair_sums):
                entry = {"video": video / count if count else None, "audio": audio / present if present else None}
                if count and dsigma_v2:
                    entry["video_over_dsigma2"] = entry["video"] / (dsigma_v2 / count)
                if present and dsigma_a2:
                    entry["audio_over_dsigma2"] = entry["audio"] / (dsigma_a2 / count)
                pair_report[str(n)] = entry
            report[name] = {"node_error": node_report, "self_consistency": pair_report}
        return report

    def _camera_counterfactual_raw(
        self, batch: Any, seed: int, levels: Sequence[float], conditions: Sequence[str], chunks: Sequence[int]
    ) -> dict[str, Any]:

        from .stage1_camera_validation import camera_counterfactual

        def raw_at(moved: Any, level: float) -> Mapping[str, Any]:
            return self.core.forward_losses(
                moved,
                noise_seed=seed,
                noise_level=level,
                audio_loss_weight=1.0,
                audio_condition=self.audio_condition,
            ).raw_mse

        out: dict[str, Any] = {}
        for condition in conditions:
            if condition == "stop":
                stops = {}
                for k in chunks:
                    moved = camera_counterfactual(batch, "stop", k)
                    raws = [raw_at(moved, level) for level in levels]
                    stops[str(k)] = {
                        "video_block_raw_mse": [float(r["video_blocks"][k]) for r in raws],
                        "audio_raw_mse": [float(r["audio"]) for r in raws],
                    }
                out["stop"] = stops
                continue
            moved = camera_counterfactual(batch, condition)
            raws = [raw_at(moved, level) for level in levels]
            out[condition] = {
                "video_block_raw_mse": [r["video_blocks"].tolist() for r in raws],
                "audio_raw_mse": [float(r["audio"]) for r in raws],
            }
        return out

    def _generates_at(self, step: int) -> bool:
        validation = self.config["validation"]
        every = int(validation.get("generate_every_validations", 1))
        interval = int(validation.get("validate_every_steps", 0))
        if every <= 1 or interval <= 0 or int(step) == int(self.train_cfg["max_steps"]):
            return True
        return (int(step) // interval) % every == 0

    def _validate(self, step: int) -> Mapping[str, Any]:
        if self.train_cfg.get("stage1_attention", "mask") == "segmented":
            report = dict(self._validation_loss())
            if self.config["validation"].get("generate_audio", False) and self._generates_at(step):
                report["generation"] = self._validation_generation(step)
            return report
        if "stage0p5_loss" in self.config["validation"]:
            from .stage0p5_validation import stage0p5_validation_report

            return stage0p5_validation_report(self, step)
        return self._validation_generation(step)

    def _validation_generation(self, step: int) -> Mapping[str, Any]:
        generation = {
            "generation_mode": "bidirectional" if self.stage == "stage0p5" else "autoregressive",
            "sample_solver": {
                "stage0p5": "shifted-euler-data-ward",
                "stage1": getattr(self.core, "sample_solver", "self_forcing")
                if self.train_cfg.get("stage1_attention") == "segmented"
                else "flowmap",
                "stage2": "self_forcing",
            }[self.stage],
            "train_latent_frames": 45 if self.stage == "stage1" else 47,
            "rollout_latent_frames": 47 if self.stage == "stage0p5" else 50,
            "decode_latent_frames": 47,
        }
        from .eval_sampler import parse_histories, validation_generation_settings, validation_pass_label

        histories = parse_histories(self.config)
        settings_by_history = {mode: validation_generation_settings(self.config, history=mode) for mode in histories}
        val_settings = settings_by_history[histories[0]]
        sampler_record: dict[str, Any] = {}
        if val_settings.sampler is not None:
            generation["sample_solver"] = val_settings.case_metadata["sample_solver"]
            sampler_record = {"eval_sampler": val_settings.case_metadata["eval_sampler"]}
        if len(histories) == 1 and "diag_history" in val_settings.case_metadata:
            generation["diag_history"] = val_settings.case_metadata["diag_history"]
        sample_count, num_waves = _validation_schedule(
            self.config["validation"],
            self.topology,
        )
        frozen_plan, plan_path, plan_key, plan_digest = _load_h3_validation_plan(
            self.config,
            dist=self.dist,
            topology=self.topology,
            sample_count=sample_count,
        )
        plan_source = "loaded" if frozen_plan is not None else "created"

        def open_validation_stream() -> Any:
            opened = _reader(
                self.config,
                self.topology,
                index_field="test_index",
                fixed_validation=True,
                fixed_validation_sample_count=sample_count,
                fixed_validation_sample_ids=(
                    tuple(case.sample_id for case in frozen_plan)
                    if frozen_plan is not None
                    else None
                ),
            )
            if self.audio_visual:
                try:
                    opened.bind_silence_latents(self.silence)
                except Exception:
                    opened.close()
                    raise
            return opened

        stream = _collective_call(
            open_validation_stream,
            dist=self.dist,
            topology=self.topology,
            label="validation reader setup",
        )
        fixed_cases: list[tuple[int, Any, InferenceCase]] = []
        try:
            if hasattr(stream, "prepare"):
                stream.prepare(self.dist)
            for wave_index in range(num_waves):
                batch = self._next_batch_collective(stream)
                expected_slot = wave_index * int(self.topology.dp_world_size) + int(
                    self.topology.dp_rank
                )
                identity_error = ""
                if batch.validation_noise_seed is None or batch.validation_slot is None:
                    identity_error = (
                        f"rank {self.rank}: H3 validation batch lacks its selected slot/noise"
                    )
                elif batch.validation_slot != expected_slot:
                    identity_error = (
                        f"rank {self.rank}: H3 validation wave {wave_index} expected slot "
                        f"{expected_slot}, got {batch.validation_slot}"
                    )
                identity_failures = _collective_failures(
                    self.dist,
                    self.topology,
                    identity_error,
                )
                if identity_failures:
                    raise BackendContractError(
                        "H3 validation fixed-plan identity failed: " + " | ".join(identity_failures)
                    )
                seed = int(batch.validation_noise_seed)
                case = InferenceCase(
                    slot=int(batch.validation_slot),
                    sample_id=batch.sample_id,
                    prompt="",
                    start_frame=batch.start_frame,
                    noise_seed=seed,
                    camera_fingerprint=camera_fingerprint(batch),
                    metadata={
                        "key": batch.sample_id,
                        "plan_fingerprint": batch.plan_fingerprint,
                        "source_pixel_frames": 158,
                        "output_pixel_frames": 158,
                        **generation,
                        "dataset_source": batch.dataset_source,
                        "dataset": batch.dataset_source or batch.sample_id.split("/")[0],
                        "student_step": self.student_step,
                        "camera_translation_transform": "logd4",
                        "artifact_valid": True,
                    },
                )
                if frozen_plan is not None:
                    expected_case = frozen_plan[expected_slot]
                    if (
                        case.slot != expected_case.slot
                        or case.sample_id != expected_case.sample_id
                        or case.start_frame != expected_case.start_frame
                        or case.noise_seed != expected_case.noise_seed
                        or case.camera_fingerprint != expected_case.camera_fingerprint
                    ):
                        raise BackendContractError(
                            f"H3 frozen validation slot {expected_slot} materialization drifted"
                        )
                    case = expected_case
                self.assert_sp_peer_identity(
                    BatchIdentity(
                        (batch.sample_id,),
                        (batch.start_frame,),
                        (seed,),
                        self._weights_id,
                        batch.plan_fingerprint,
                    )
                )
                fixed_cases.append((wave_index, batch, case))
        finally:
            stream.close()
        if frozen_plan is None:
            gathered_cases = _gather_h3_validation_cases(
                tuple(case for _, _, case in fixed_cases),
                dist=self.dist,
                topology=self.topology,
            )
            if len(gathered_cases) != sample_count:
                raise BackendContractError(
                    "H3 frozen validation plan has the wrong global case count"
                )
            plan_digest = _publish_h3_validation_plan(
                plan_path,
                key=plan_key,
                cases=gathered_cases,
                dist=self.dist,
                topology=self.topology,
            )
        was_training = self.model.training
        self.model.eval()
        reports: dict[str, Any] = {}
        try:
            runs = [(str(pass_name), mode) for pass_name in self.config["validation"]["passes"] for mode in histories]
            for name, history in runs:
                if name == "ema" and self.ema is None:
                    continue
                label = validation_pass_label(name, history, histories)
                val_settings = settings_by_history[history]
                val_sampler_record = dict(sampler_record)
                if "diag_history" in val_settings.case_metadata:
                    val_sampler_record["diag_history"] = val_settings.case_metadata["diag_history"]
                comparison_destination = public_validation_dir(
                    str(self.runtime_cfg.get("validation_output_dir", self.runtime_cfg["output_dir"])),
                    step=int(step),
                    pass_name=label,
                )
                context = self.ema.swapped_into(self.model) if name == "ema" else nullcontext()
                entered = False
                enter_error = ""
                try:
                    context.__enter__()
                    entered = True
                except Exception as exc:
                    enter_error = f"rank {self.rank}: {type(exc).__name__}: {exc}"
                enter_failures = _collective_failures(
                    self.dist,
                    self.topology,
                    enter_error,
                )
                if enter_failures:
                    if entered:
                        context.__exit__(None, None, None)
                    raise BackendContractError(
                        "H3 distributed validation weight swap failed: "
                        + " | ".join(enter_failures)
                    )
                output_directories: list[str] = []
                ordered_manifest_digests: list[str] = []
                conditioners = None
                generate_audio = bool(self.config["validation"].get("generate_audio", False))
                try:
                    for wave_index, batch, case in fixed_cases:
                        generate, validation_condition = self._validation_generator(generate_audio, val_settings)
                        generated = _collective_call(
                            lambda batch=batch, case=case, generate=generate: generate(
                                batch,
                                noise_seed=case.noise_seed,
                                num_inference_steps=val_settings.num_inference_steps,
                            ),
                            dist=self.dist,
                            topology=self.topology,
                            label=f"validation {label} wave {wave_index} generation",
                        )
                        if generate_audio:
                            generated_latents, generated_audio_latents = generated
                        else:
                            generated_latents, generated_audio_latents = generated, None

                        output_error = ""
                        if get_sp_rank() == 0:
                            try:
                                active_case = replace(
                                    case,
                                    metadata={
                                        **dict(case.metadata),
                                        "student_step": self.student_step,
                                        **val_sampler_record,
                                        "num_inference_steps": val_settings.num_inference_steps,
                                        "generation_pass": {
                                            "name": label,
                                            "weights": name,
                                            "mode": generation["generation_mode"],
                                            "solver": generation["sample_solver"],
                                            **val_sampler_record,
                                            "num_inference_steps": val_settings.num_inference_steps,
                                            "rollout_latent_frames": int(
                                                case.metadata["rollout_latent_frames"]
                                            ),
                                            "output_rollout_latent_frames": int(
                                                case.metadata["rollout_latent_frames"]
                                            ),
                                        },
                                    },
                                )
                                if conditioners is None:
                                    import gc

                                    gc.collect()
                                    self.torch.cuda.empty_cache()
                                    conditioners = load_conditioners(
                                        self.model_cfg,
                                        device=self.device,
                                        qwen=False,
                                        video_vae=True,
                                        audio_vae=generate_audio,
                                        schedulers=False,
                                    )
                                packaged = package_generated(
                                    generated_latents,
                                    video_vae=conditioners.video_vae,
                                    device=self.device,
                                    weights_id=f"{self._weights_id}:{name}:{step}",
                                    num_inference_steps=val_settings.num_inference_steps,
                                    reference_latents=batch.target_latents,
                                    sample_solver=generation["sample_solver"],
                                    audio_latents=generated_audio_latents,
                                    audio_vae=conditioners.audio_vae,
                                    audio_condition=validation_condition,
                                    preencode_version=str(
                                        self.reader.encoder_profile["format_version"]
                                    ),
                                )

                                class CachedAdapter:
                                    family = "minimax_h3"

                                    def __init__(self, sample: Any) -> None:
                                        self.sample = sample

                                    def generate(self, _case: Any, *, weights_id: str) -> Any:
                                        del _case, weights_id
                                        return self.sample

                                destination = (
                                    validation_staging_root(str(self.runtime_cfg.get("validation_output_dir", self.runtime_cfg["output_dir"])))
                                    / f"step-{int(step):08d}"
                                    / label
                                    / f"wave-{wave_index:03d}"
                                    / f"dp-rank-{self.topology.dp_rank:05d}"
                                )
                                summary = run_validation(
                                    CachedAdapter(packaged),
                                    [active_case],
                                    weights_id=f"{self._weights_id}:{name}:{step}",
                                    output_dir=destination,
                                )
                                publish_comparison_partition(
                                    summary.output_dir,
                                    comparison_destination,
                                    step=int(step),
                                    pass_name=label,
                                    cases=sample_count,
                                    dp_world_size=int(self.topology.dp_world_size),
                                    sp_size=int(self.topology.sp_size),
                                    run_root=Path(str(self.runtime_cfg.get("validation_output_dir", self.runtime_cfg["output_dir"]))),
                                    logical_world_size_per_round=int(self.topology.dp_world_size),
                                )
                                ordered_manifest_digests.append(summary.ordered_manifest_digest)
                            except Exception as exc:
                                output_error = (
                                    f"rank {self.rank}/dp {self.topology.dp_rank} wave "
                                    f"{wave_index}: {type(exc).__name__}: {exc}"
                                )
                        output_failures = _collective_failures(
                            self.dist,
                            self.topology,
                            output_error,
                        )
                        if output_failures:
                            raise BackendContractError(
                                "H3 distributed validation output failed: "
                                + " | ".join(output_failures)
                            )
                finally:
                    conditioners = None
                    self.torch.cuda.empty_cache()
                    restore_error = ""
                    if entered:
                        try:
                            context.__exit__(None, None, None)
                        except Exception as exc:
                            restore_error = f"rank {self.rank}: {type(exc).__name__}: {exc}"
                    restore_failures = _collective_failures(
                        self.dist,
                        self.topology,
                        restore_error,
                    )
                    if restore_failures:
                        raise BackendContractError(
                            "H3 distributed validation weight restore failed: "
                            + " | ".join(restore_failures)
                        )
                complete_error = ""
                if int(self.topology.local_rank) == 0:
                    try:
                        expected_local_slots = tuple(
                            wave_index * int(self.topology.dp_world_size)
                            + int(self.topology.node_id) * int(self.topology.local_dp_world_size)
                            + local_dp_rank
                            for wave_index in range(num_waves)
                            for local_dp_rank in range(int(self.topology.local_dp_world_size))
                        )
                        _publish_h3_validation_complete(
                            comparison_destination,
                            step=int(step),
                            pass_name=label,
                            expected_local_slots=expected_local_slots,
                            global_slots=sample_count,
                        )
                    except Exception as exc:
                        complete_error = f"rank {self.rank}: {type(exc).__name__}: {exc}"
                complete_failures = _collective_failures(
                    self.dist,
                    self.topology,
                    complete_error,
                )
                if complete_failures:
                    raise BackendContractError(
                        "H3 validation commit failed: " + " | ".join(complete_failures)
                    )
                cleanup_error = ""
                if int(self.topology.local_rank) == 0:
                    try:
                        cleanup_validation_staging(
                            validation_staging_root(str(self.runtime_cfg.get("validation_output_dir", self.runtime_cfg["output_dir"])))
                            / f"step-{int(step):08d}"
                            / label,
                            output_dir=str(self.runtime_cfg.get("validation_output_dir", self.runtime_cfg["output_dir"])),
                        )
                    except Exception as exc:
                        cleanup_error = f"rank {self.rank}: {type(exc).__name__}: {exc}"
                cleanup_failures = _collective_failures(
                    self.dist,
                    self.topology,
                    cleanup_error,
                )
                if cleanup_failures:
                    raise BackendContractError(
                        "H3 validation staging cleanup failed: " + " | ".join(cleanup_failures)
                    )
                output_directories.append(str(comparison_destination))
                reports[label] = {
                    "writer": get_sp_rank() == 0,
                    "sample_count": sample_count,
                    "local_cases": len(fixed_cases),
                    "slots": [case.slot for _, _, case in fixed_cases],
                    "sample_ids": [case.sample_id for _, _, case in fixed_cases],
                    "ordered_manifest_digests": ordered_manifest_digests,
                    "output_dirs": output_directories,
                }
        finally:
            self.model.train(was_training)
        reports["validation_plan"] = {
            "path": str(plan_path),
            "source": plan_source,
            "digest": plan_digest,
        }
        return reports


def run_training(config: Mapping[str, Any]) -> int:
    if config["train"]["stage"] == "stage2":
        from .stage2_runtime import run_sgf_training

        return run_sgf_training(config)
    runtime = SparkARTrainingRuntime(config)
    train = config["train"]
    checkpoint = config["checkpoint"]
    validation = config["validation"]
    policy = StepPolicy(
        max_steps=int(train["max_steps"]),
        grad_accum=int(train["gradient_accumulation_steps"]),
        save_every=int(checkpoint.get("save_every_steps", 0)),
        save_steps=tuple(int(step) for step in checkpoint.get("save_steps", ())),
        validate_every=int(validation.get("validate_every_steps", 0)),
        validation_steps=tuple(
            step
            for step in (
                int(validation["smoke_step"]),
                int(train["max_steps"]) if int(validation.get("validate_every_steps", 0)) > 0 else 0,
            )
            if step > 0
        ),
    )
    writer = (
        JsonlEventSink(Path(str(config["runtime"]["output_dir"])) / "training-events.jsonl")
        if runtime.is_main
        else None
    )

    def sink(event: Mapping[str, Any]) -> None:
        if runtime.diagnostics is not None and event["event"] == "optimizer_step":
            event = {**event, "diagnostics": runtime.diagnostics.collect()}
        if writer is None:
            return
        if event["event"] == "optimizer_step":
            runtime.torch.cuda.synchronize(runtime.device)
            event = {
                **event,
                "compute_time_s": time.monotonic() - runtime._step_started,
                "lr": runtime._optimizer_step_lr,
                "next_lr": float(runtime.optimizer.param_groups[0]["lr"]),
                "peak_allocated_gib": runtime.torch.cuda.max_memory_allocated(runtime.device)
                / (1024**3),
            }
            loss = event["losses"][str(train["objective"])]
            print(
                f"[h3-{runtime.stage}] step={event['step']} loss={loss:.8f} "
                f"lr={event['lr']:.3e} next_lr={event['next_lr']:.3e} "
                f"compute_time_s={event['compute_time_s']:.2f}",
                flush=True,
            )
        writer(event)

    try:
        TrainingEngine(runtime, policy, event_sink=sink).run()
    finally:
        runtime.reader.close()
    return 0


_AUDIO_OBJECTIVE_KEYS = ("audio_loss_weight", "audio_condition", "silent_v1_rows")


def _inference_contract_view(
    contract: CheckpointContract, *, ignore_generation: bool = False
) -> CheckpointContract:

    values = json.loads(json.dumps(contract.as_dict()))
    extras = values["extras"]
    extras.pop("resume_semantics", None)
    extras.pop("initialization_identity_version", None)
    profile = extras.get("audio_profile")
    if isinstance(profile, dict):
        for key in _AUDIO_OBJECTIVE_KEYS:
            profile.pop(key, None)
    if ignore_generation:
        values["data_generation"] = "cross-generation"
        extras.pop("audio_profile", None)
        encoder = extras.get("encoder_profile")
        if isinstance(encoder, dict):
            encoder["format_version"] = "cross-generation"
            encoder["tensors"] = [
                spec
                for spec in encoder.get("tensors", [])
                if not (isinstance(spec, dict) and spec.get("name") in H3_AUDIO_TENSORS)
            ]
            encoder_extras = encoder.get("extras")
            if isinstance(encoder_extras, dict):
                encoder_extras.pop("audio_encoding_profile", None)
                encoder_extras.pop("silence_latents_digest", None)
    return CheckpointContract.from_dict(values)


def _load_adapter_checkpoint(
    path: str,
    lora: Any,
    *,
    torch: Any,
    expected_contract: CheckpointContract,
    broadcast: bool = True,
    ignore_generation: bool = False,
) -> str:
    verified = verify_checkpoint(path)
    assert_resume_compatible(
        _inference_contract_view(expected_contract, ignore_generation=ignore_generation),
        _inference_contract_view(verified.contract, ignore_generation=ignore_generation),
    )
    adapter = torch.load(verified.path / "adapter.pt", map_location="cpu", weights_only=True)
    if adapter.get("metadata") != lora.metadata():
        raise BackendContractError("inference LoRA metadata differs")
    lora.load_state_dict(adapter["state"], broadcast=broadcast)
    return verified.manifest_digest


def _load_lora_checkpoint(
    path: str,
    lora: Any,
    *,
    weight_source: str,
    broadcast: bool = False,
) -> str:

    source = str(weight_source).strip().lower()
    if source not in {"live", "ema"}:
        raise BackendContractError("H3 inference weight_source must be live or ema")
    checkpoint = Path(path)
    root = checkpoint if checkpoint.is_dir() else checkpoint.parent
    if (root / "checkpoint-manifest.json").is_file():
        from .weights import load_initial_weights

        identity = load_initial_weights(
            {"path": str(root), "stage": "stage0p5", "weight_source": source}, lora
        )
        if broadcast:
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized():
                for parameter in lora.parameter_by_key.values():
                    dist.broadcast(parameter.detach(), src=0)
        return identity
    sidecar = root / (
        "adapter_model.safetensors" if source == "live" else "adapter_model_ema.safetensors"
    )
    if not sidecar.is_file():
        raise BackendContractError(f"H3 {source} sidecar is missing: {sidecar}")
    size = sidecar.stat().st_size
    if size <= 0:
        raise BackendContractError(f"H3 {source} sidecar is empty: {sidecar}")
    try:
        from safetensors.torch import load_file
    except ImportError as exc:
        raise BackendContractError("H3 inference requires safetensors") from exc
    values = load_file(str(sidecar), device="cpu")
    lora.load_state_dict(values, broadcast=broadcast)
    if sidecar.stat().st_size != size:
        raise BackendContractError(f"H3 {source} sidecar changed while it was being loaded")
    return f"inventory:file={sidecar.name}:bytes={size}:role={source}"


def run_inference(config: Mapping[str, Any]) -> int:
    if config.get("inference", {}).get("length_policy") == "source":
        from .full_inference import run_source_length_inference

        return run_source_length_inference(config)
    torch, _diffusers, _transformers = require_h3_runtime()
    import torch.distributed as dist

    from .eval_sampler import h3_generation_settings
    from .fsdp import initialize_distributed, wrap_h3_fsdp
    from .lora import inject_h3_lora

    stage = str(config["train"]["stage"])
    generation_settings = h3_generation_settings(config)
    distributed = config.get("distributed", {})
    configured_sp = int(distributed.get("sequence_parallel_size", 1))
    topology = _topology(sp_size=configured_sp, require_torchrun=True)
    configured_world = int(distributed["world_size"])
    if topology.raw_world_size != configured_world:
        raise BackendContractError(
            f"torchrun WORLD_SIZE={topology.raw_world_size} differs from configured "
            f"H3 inference world_size={configured_world}"
        )
    initialize_distributed(sp_size=topology.sp_size, local_rank=topology.local_rank)
    topology = (
        Topology.from_environ(topology.sp_size)
        if {"WORLD_SIZE", "RANK", "LOCAL_WORLD_SIZE", "LOCAL_RANK"} <= set(os.environ)
        else topology
    )
    device = torch.device("cuda", topology.local_rank)
    identity = rng_identity("minimax_h3", int(config["data"].get("seed", 42)), topology)
    seed_process(identity.model_init_seed)
    modules = load_transformer(config["model"], device=device)
    if _uses_anyflow(config["train"]):
        modules.transformer.enable_anyflow(float(config["train"]["anyflow_gate"]))
        modules.fp32_fsdp_units = (
            *modules.fp32_fsdp_units,
            modules.transformer.delta_embedding.linear_1,
            modules.transformer.delta_embedding.linear_2,
        )
    modules.transformer.eval().requires_grad_(False)
    base_model = _base_model_load_receipt(config["model"], modules.transformer)
    rola_config = _attach_rola(config["model"], modules.transformer)
    model, lora = inject_h3_lora(
        modules.transformer,
        config["model"]["adapter"],
        base_identity=base_model,
    )
    _register_rola(lora, rola_config)
    _enable_sgf_plus(config["model"], modules.transformer, lora)
    model = wrap_h3_fsdp(
        model,
        local_rank=topology.local_rank,
        transformer_block_cls=modules.transformer_block_cls,
        fp32_units=modules.fp32_fsdp_units,
        ignored_parameters=lora.parameters,
        activation_checkpointing=False,
        frozen_base_shard_size=config["train"].get("fsdp", {}).get("frozen_base_shard_size"),
    )
    sample_count, num_waves = _validation_schedule(config["validation"], topology)
    stream = _reader(
        config,
        topology,
        index_field="test_index",
        fixed_validation=True,
        fixed_validation_sample_count=sample_count,
    )
    fixed_cases: list[tuple[int, Any, InferenceCase]] = []
    try:
        segmented = stage == "stage1" and config["train"].get("stage1_attention", "mask") == "segmented"
        silence, silence_profile = load_silence_latents(
            str(config["data"]["silence_latents_path"]),
            pixel_frames=153 if stage == "stage1" and not segmented else 158,
        )
        _assert_encoder_silence_identity(stream.encoder_profile, silence_profile)
        _assert_encoder_audio_identity(
            stream.encoder_profile,
            silence_profile,
            preencode_version=str(config["data"]["preencode_version"]),
            silence_latents=silence,
        )
        if str(config["data"]["preencode_version"]) == H3_AV_PREENCODE_VERSION:
            stream.bind_silence_latents(silence)
        expected_contract = _checkpoint_contract(
            encoder_profile=stream.encoder_profile,
            silence_profile=silence_profile,
            base_model=base_model,
        )
        checkpoint_path = str(
            config.get("checkpoint", {}).get("resume_from")
            or config["runtime"].get("weights_checkpoint")
            or ""
        ).strip()
        checkpoint_cfg = config.get("checkpoint", {})
        checkpoint_format = str(checkpoint_cfg.get("format", "sparkstreamer")).strip().lower()
        if checkpoint_path and stage != "stage0p5":
            from .weights import load_initial_weights

            weights_id = _collective_call(
                lambda: load_initial_weights(
                    {
                        "path": checkpoint_path,
                        "stage": stage,
                        "weight_source": checkpoint_cfg.get("weight_source", "live"),
                        "stage1_attention": checkpoint_cfg.get(
                            "source_stage1_attention", config["train"].get("stage1_attention", "mask")
                        ),
                    },
                    lora,
                ),
                dist=dist,
                topology=topology,
                label="inference checkpoint restore",
            )
        elif checkpoint_path and checkpoint_format == "sparkstreamer_lora":
            weights_id = _collective_call(
                lambda: _load_lora_checkpoint(
                    checkpoint_path,
                    lora,
                    weight_source=str(checkpoint_cfg.get("weight_source", "")),
                    broadcast=False,
                ),
                dist=dist,
                topology=topology,
                label="inference checkpoint restore",
            )
        elif checkpoint_path:
            weights_id = _collective_call(
                lambda: _load_adapter_checkpoint(
                    checkpoint_path,
                    lora,
                    torch=torch,
                    expected_contract=expected_contract,
                    broadcast=False,
                    ignore_generation=bool(checkpoint_cfg.get("cross_generation_eval", False)),
                ),
                dist=dist,
                topology=topology,
                label="inference checkpoint restore",
            )
        else:
            weights_id = _base_weights_label(config["model"])
        from .qat import inference_qat_config, install_h3_qat

        qat = install_h3_qat(model, lora, inference_qat_config(config, checkpoint_path))
        if qat is not None and topology.raw_rank == 0:
            print(f"[h3-qat] inference {qat.metadata()}", flush=True)
        from .qat import install_h3_quant_probe, quant_probe_from_environment

        if qat is not None and os.environ.get("SPARKSTREAMER_H3_QAT_PROBE", "").strip():
            raise ConfigurationError("SPARKSTREAMER_H3_QAT_PROBE measures a bf16 model; set inference.qat: off")
        quant_probe = install_h3_quant_probe(model, lora, quant_probe_from_environment())
        if hasattr(stream, "prepare"):
            stream.prepare(dist)
        for wave_index in range(num_waves):
            batch = _collective_call(
                stream.next,
                dist=dist,
                topology=topology,
                label=f"inference data wave {wave_index}",
            )
            expected_slot = wave_index * int(topology.dp_world_size) + int(topology.dp_rank)
            identity_error = ""
            if batch.validation_noise_seed is None or batch.validation_slot is None:
                identity_error = (
                    f"rank {topology.raw_rank}: H3 inference batch lacks selected slot/noise"
                )
            elif int(batch.validation_slot) != expected_slot:
                identity_error = (
                    f"rank {topology.raw_rank}: H3 inference wave {wave_index} "
                    f"expected slot {expected_slot}, got {batch.validation_slot}"
                )
            identity_failures = _collective_failures(dist, topology, identity_error)
            if identity_failures:
                raise BackendContractError(
                    "H3 inference selection failed: " + " | ".join(identity_failures)
                )
            seed = int(batch.validation_noise_seed)
            case = InferenceCase(
                slot=expected_slot,
                sample_id=batch.sample_id,
                prompt="",
                start_frame=batch.start_frame,
                noise_seed=seed,
                camera_fingerprint=camera_fingerprint(batch),
                metadata={
                    "key": batch.sample_id,
                    "dataset": batch.dataset_source or batch.sample_id.split("/")[0],
                    "plan_fingerprint": batch.plan_fingerprint,
                    "source_pixel_frames": 158,
                    "output_pixel_frames": 158,
                    "train_latent_frames": 45 if stage == "stage1" else 47,
                    "rollout_latent_frames": 47 if stage == "stage0p5" else 50,
                    "generation_mode": "bidirectional" if stage == "stage0p5" else "autoregressive",
                    "sample_solver": (
                        ("chunk_flowmap" if _joint_anyflow(config["train"]) else "self_forcing")
                        if segmented
                        else {
                            "stage0p5": "shifted-euler-data-ward",
                            "stage1": "flowmap",
                            "stage2": "self_forcing",
                        }[stage]
                    ),
                    "camera_translation_transform": "logd4",
                    "artifact_valid": True,
                    **generation_settings.case_metadata,
                },
            )
            gather_and_assert_sp_identity(
                {
                    "sample_id": batch.sample_id,
                    "start_frame": batch.start_frame,
                    "noise_seed": seed,
                    "plan_fingerprint": batch.plan_fingerprint,
                },
                sp_size=get_sp_size(),
                group=get_sp_group(),
            )
            fixed_cases.append((wave_index, batch, case))
    finally:
        stream.close()
    if stage == "stage1":
        core_class = _stage1_core_class(config["train"])

        validation_silence = None
        if config["train"].get("audio_layout", "prefix") != "chunk_causal":
            validation_silence, _ = load_silence_latents(
                str(config["data"]["silence_latents_path"]), pixel_frames=170
            )
        core = core_class(model, silence, device, config["train"], validation_silence)
    elif stage == "stage2":
        from .crossdistill_config import checkpoint_stage2_sampler, crossdistill_config
        from .stage2_av import make_sgf_core

        core = make_sgf_core(model, silence, device, config["train"])
        crossdistill = crossdistill_config(config["train"])
        expected = None if crossdistill is None else crossdistill.sampler()
        trained = checkpoint_stage2_sampler(checkpoint_path) if checkpoint_path else None
        if trained != expected:
            raise BackendContractError(
                f"H3 Stage2 inference sampler {expected} differs from the checkpoint's {trained}"
            )
        if crossdistill is not None:
            core.relay_steps = core.min_exit_index = crossdistill.crossing_step
    else:
        core = SparkARStage0p5Core(model, silence, device)
    conditioners = None
    generate_audio = bool(config["validation"].get("generate_audio", False))
    comparison_destination = Path(str(config["runtime"]["output_dir"])) / "inference"
    for wave_index, batch, case in fixed_cases:
        if generate_audio and stage != "stage0p5" and config["train"].get("audio_layout") != "chunk_causal":
            raise BackendContractError(
                "validation.generate_audio is only supported for H3 Stage0.5 and chunk-causal Stage1-R"
            )
        generate = generation_settings.bind(core, core.generate_joint if generate_audio else core.generate)
        generated = _collective_call(
            lambda batch=batch, case=case, generate=generate: generate(
                batch,
                noise_seed=case.noise_seed,
                num_inference_steps=generation_settings.num_inference_steps,
            ),
            dist=dist,
            topology=topology,
            label=f"inference wave {wave_index} generation",
        )
        if generate_audio:
            generated_latents, generated_audio_latents = generated
        else:
            generated_latents, generated_audio_latents = generated, None
        output_error = ""
        if get_sp_rank() == 0:
            try:
                if conditioners is None:
                    conditioners = load_conditioners(
                        config["model"],
                        device=device,
                        qwen=False,
                        video_vae=True,
                        audio_vae=generate_audio,
                        schedulers=False,
                    )
                packaged = package_generated(
                    generated_latents,
                    video_vae=conditioners.video_vae,
                    device=device,
                    weights_id=weights_id,
                    num_inference_steps=generation_settings.num_inference_steps,
                    reference_latents=batch.target_latents,
                    sample_solver=str(case.metadata["sample_solver"]),
                    audio_latents=generated_audio_latents,
                    audio_vae=conditioners.audio_vae,
                    audio_condition=(
                        ("generated" if generate_audio else "silence")
                        if str(config["data"]["preencode_version"]) == H3_AV_PREENCODE_VERSION
                        else None
                    ),
                    preencode_version=str(stream.encoder_profile["format_version"]),
                )

                class CachedAdapter:
                    family = "minimax_h3"

                    def __init__(self, sample: Any) -> None:
                        self.sample = sample

                    def generate(self, _case: Any, *, weights_id: str) -> Any:
                        del _case, weights_id
                        return self.sample

                destination = (
                    Path(str(config["runtime"]["output_dir"]))
                    / "inference-parts"
                    / f"wave-{wave_index:03d}"
                    / f"dp-rank-{topology.dp_rank:05d}"
                )
                summary = InferenceEngine(CachedAdapter(packaged)).run(
                    [case],
                    weights_id=weights_id,
                    output_dir=destination,
                )
                publish_comparison_partition(
                    summary.output_dir,
                    comparison_destination,
                    step=0,
                    pass_name="inference",
                    cases=sample_count,
                    dp_world_size=int(topology.dp_world_size),
                    sp_size=int(topology.sp_size),
                    run_root=Path(str(config["runtime"]["output_dir"])),
                    logical_world_size_per_round=int(topology.dp_world_size),
                )
            except Exception as exc:
                output_error = (
                    f"rank {topology.raw_rank}/dp {topology.dp_rank} wave {wave_index}: "
                    f"{type(exc).__name__}: {exc}"
                )
        output_failures = _collective_failures(dist, topology, output_error)
        if output_failures:
            raise BackendContractError(
                "H3 distributed inference output failed: " + " | ".join(output_failures)
            )
    complete_error = ""
    if int(topology.local_rank) == 0:
        try:
            expected_local_slots = tuple(
                wave_index * int(topology.dp_world_size)
                + int(topology.node_id) * int(topology.local_dp_world_size)
                + local_dp_rank
                for wave_index in range(num_waves)
                for local_dp_rank in range(int(topology.local_dp_world_size))
            )
            _publish_h3_validation_complete(
                comparison_destination,
                step=0,
                pass_name="inference",
                expected_local_slots=expected_local_slots,
                global_slots=sample_count,
            )
        except Exception as exc:
            complete_error = f"rank {topology.raw_rank}: {type(exc).__name__}: {exc}"
    complete_failures = _collective_failures(dist, topology, complete_error)
    if complete_failures:
        raise BackendContractError(
            "H3 distributed inference commit failed: " + " | ".join(complete_failures)
        )
    if quant_probe is not None:
        probe_path = Path(str(config["runtime"]["output_dir"])) / "qat_probe" / f"rank{topology.raw_rank}.json"
        probe_path.parent.mkdir(parents=True, exist_ok=True)
        probe_path.write_text(json.dumps(quant_probe.report()), encoding="utf-8")
    return 0


__all__ = ["SparkARTrainingRuntime", "run_inference", "run_training"]
