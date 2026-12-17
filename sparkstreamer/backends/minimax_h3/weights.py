# Copyright 2026 SolarWM Contributors.
# Copyright (c) 2026 Alibaba Group Holding Limited. (modifications)
# SPDX-License-Identifier: Apache-2.0
# Modified from SolarWM: https://github.com/Junchao-cs/SolarWM (ce1da4e7705391eda8eeda6016c0fd3f614b975e).


from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from sparkstreamer.errors import BackendContractError


H3_INITIALIZATION_IDENTITY_VERSION = "h3-initialization-content.v1"


def canonical_lora_key(key: str) -> str:
    parts = (
        part
        for part in key.split(".")
        if part
        not in {
            "_fsdp_wrapped_module",
            "_checkpoint_wrapped_module",
        }
    )
    return (
        ".".join(parts)
        .replace(".lora_A.default.weight", ".lora_A.weight")
        .replace(".lora_B.default.weight", ".lora_B.weight")
    )


def truncate_lora_rank(values: Mapping[str, Any], expected: Mapping[str, Any]) -> tuple[dict, float | None]:
    import torch

    out = dict(values)
    kept = total = 0.0
    for a_key, parameter in expected.items():
        if not a_key.endswith(".lora_A.weight"):
            continue
        b_key = a_key[: -len(".lora_A.weight")] + ".lora_B.weight"
        rank = parameter.shape[0]
        a, b = values.get(a_key), values.get(b_key)
        if a is None or b is None or a.shape[0] <= rank or b.shape[1] != a.shape[0]:
            continue
        qb, rb = torch.linalg.qr(b.float())
        qa, ra = torch.linalg.qr(a.float().T)
        u, sigma, vh = torch.linalg.svd(rb @ ra.T)
        root = sigma[:rank].sqrt()
        out[b_key] = (qb @ u[:, :rank]) * root
        out[a_key] = root[:, None] * (vh[:rank] @ qa.T)
        kept += float(sigma[:rank].square().sum())
        total += float(sigma.square().sum())
    return out, (kept / total if total else None)


def _initialization_content_digest(
    contract: Mapping[str, Any], source_values: Mapping[str, Any], effective_values: Mapping[str, Any]
) -> str:
    import torch

    digest = hashlib.sha256()

    def record(value: Any) -> None:
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)

    try:
        record({"version": H3_INITIALIZATION_IDENTITY_VERSION, "source_contract": contract})
        for kind, values in (("source", source_values), ("effective", effective_values)):
            record({"kind": kind, "tensors": len(values)})
            for key in sorted(values):
                value = values[key]
                raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
                record({"key": key, "dtype": str(value.dtype), "shape": list(value.shape), "nbytes": raw.nbytes})
                digest.update(memoryview(raw))
    except (TypeError, ValueError, RuntimeError) as exc:
        raise BackendContractError("H3 initialization content could not be hashed") from exc
    return digest.hexdigest()


def load_initial_weights(spec: Mapping[str, Any], lora: Any) -> str:
    import torch

    root = Path(str(spec["path"])).expanduser().resolve()
    if root.is_file():
        root = root.parent
    stage = str(spec["stage"])
    source = str(spec["weight_source"])
    if stage not in {"stage0p5", "stage1", "stage2"} or source not in {"live", "ema"}:
        raise BackendContractError("unsupported H3 initialization stage or weight source")
    if not (root / "COMPLETE.json").is_file():
        raise BackendContractError(f"H3 initialization checkpoint is incomplete: {root}")
    manifest_path = root / "checkpoint-manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        contract = manifest.get("contract", {})
        required = {
            "family": "minimax_h3",
            "stage": stage,
            "camera_translation_transform": "logd4",
        }
        rank = int(getattr(lora, "rank", 384))
        parameterizations = {"peft-lora-r384-alpha384", f"peft-lora-r{rank}-alpha{rank}"}
        profile = contract.get("extras", {}).get("encoder_profile", {})
        if any(contract.get(key) != value for key, value in required.items()) or contract.get(
            "parameterization"
        ) not in parameterizations or (
            profile.get("pixel_frames"),
            profile.get("height"),
            profile.get("width"),
        ) != (158, 768, 1344):
            raise BackendContractError("H3 initialization stage/camera/encoder contract differs")
        if stage in {"stage1", "stage2"}:
            segmented = stage == "stage1" and spec.get("stage1_attention", "mask") == "segmented"
            expected = {
                "chunk_latents": 5,
                "window_chunks": 6,
                "target_latents": 45 if stage == "stage1" else 47,
                "rollout_latents": 50,
                "student_rope_mode": "native_absolute" if stage == "stage1" and not segmented else "sliding_local",
                **({"stage1_attention": "segmented"} if segmented else {}),
            }
            if any(contract.get("extras", {}).get(key) != value for key, value in expected.items()):
                raise BackendContractError("H3 initialization causal window/RoPE contract differs")
        component = "ema.pt" if source == "ema" else "adapter.pt"
        payload = torch.load(root / component, map_location="cpu", mmap=True, weights_only=True)
        if source == "ema":
            if payload is None or payload.get("schema") != "sparkstreamer.minimax-h3-ema.v1":
                raise BackendContractError("H3 source checkpoint has no compatible EMA")
            semantics = contract.get("extras", {}).get("resume_semantics", {})
            if any(semantics.get(key) is not None for key in ("stage0p5_av_finetune", "stage0p5_av_scratch")):
                if "decay" not in payload or "num_updates" not in payload:
                    raise BackendContractError("H3 Stage0.5-AV EMA does not record decay and num_updates")
                from .config import H3_STAGE0P5_AV_MAX_EMA_RESIDUAL

                residual = float(payload["decay"]) ** int(payload["num_updates"])
                if residual > H3_STAGE0P5_AV_MAX_EMA_RESIDUAL:
                    raise BackendContractError(
                        f"H3 Stage0.5-AV EMA still holds {residual:.3f} of its warm start "
                        f"(decay={payload['decay']}, updates={payload['num_updates']}); use a later checkpoint"
                    )
            values = payload["shadow"]
        else:
            values = payload["state"]
        step = int(manifest["step"])
    else:
        payload = torch.load(root / "model.pt", map_location="cpu", mmap=True, weights_only=True)
        contract = payload.get("config", {}).get("h3_runtime_contract", {})
        expected_stage = {"stage0p5": "stage0p5", "stage1": "stage1_tf", "stage2": "stage2_sgf"}[
            stage
        ]
        required = {
            "model_family": "minimax_h3",
            "stage": expected_stage,
            "pixel_frames": 158,
            "encoded_latents": 47,
            "target_latents": 45 if stage == "stage1" else 47,
            "target_height": 768,
            "target_width": 1344,
            "video_timestep_shift": 12.0,
            "audio_timestep_shift": 3.0,
            "keyframe_noise_aug": 0.999,
        }
        if any(contract.get(key) != value for key, value in required.items()):
            raise BackendContractError("H3 PEFT checkpoint contract differs")
        camera = contract.get("camera_prope", {})
        if camera.get("relative_translation_transform") != "logd4":
            raise BackendContractError("H3 PEFT checkpoint must use logd4 camera conditioning")
        if stage == "stage1" and any(
            contract.get(key) != value
            for key, value in {
                "chunk_latents": 5,
                "window_chunks": 6,
                "flow_objective": "anyflow_forward_map",
            }.items()
        ):
            raise BackendContractError("H3 Stage1 initialization requires AnyFlow W6")
        step = int(payload.get("global_step", payload.get("step", -1)))
        del payload
        from safetensors.torch import load_file

        component = (
            "adapter_model_ema.safetensors" if source == "ema" else "adapter_model.safetensors"
        )
        values = load_file(str(root / component), device="cpu")
    translated = {canonical_lora_key(key): value for key, value in values.items()}
    source_plus = contract.get("extras", {}).get("sgf_plus") if manifest_path.is_file() else None
    runtime_plus = getattr(lora, "sgf_plus", None)
    if source_plus is not None:
        if runtime_plus is None:
            raise BackendContractError(
                f"H3 initialization checkpoint was trained with model.sgf_plus {source_plus.get('config')}; "
                "set the same model.sgf_plus (enabled: true) to load it"
            )
        if source_plus.get("version") != runtime_plus.get("version") or source_plus.get("config") != runtime_plus.get(
            "config"
        ):
            raise BackendContractError(
                f"H3 initialization model.sgf_plus differs: checkpoint {source_plus} vs run "
                f"{ {'version': runtime_plus.get('version'), 'config': runtime_plus.get('config')} }"
            )
    expected = lora.parameter_by_key
    rola_keys = set(getattr(lora, "rola_keys", ()))
    source_rola = contract.get("extras", {}).get("rola") if manifest_path.is_file() else None
    if rola_keys and isinstance(source_rola, Mapping) and getattr(lora, "rola", None):
        from .rola_config import contract_dense_chunks

        trained, wanted = contract_dense_chunks(source_rola), contract_dense_chunks(lora.rola)
        if trained != wanted:
            raise BackendContractError(
                f"H3 initialization RoLA dense_chunks={wanted} differs from the source checkpoint's {trained}"
            )
    if rola_keys and not rola_keys & set(translated):
        expected = {key: value for key, value in expected.items() if key not in rola_keys}
    from .sgf_plus import split_context_initialization

    expected, writer_copies = split_context_initialization(
        expected, translated, getattr(lora, "context_pairs", {})
    )
    if len(translated) != len(values) or set(translated) != set(expected):
        raise BackendContractError("H3 initialization LoRA tensor keys differ")
    for key, parameter in expected.items():
        value = translated[key]
        if (
            not isinstance(value, torch.Tensor)
            or value.layout != torch.strided
            or value.dtype not in {torch.float32, torch.bfloat16}
            or value.ndim != parameter.ndim
        ):
            raise BackendContractError(f"H3 initialization tensor descriptor differs: {key}")
    source_values = translated
    truncated = ""
    if getattr(lora, "rank", 384) < 384:
        translated, energy = truncate_lora_rank(translated, expected)
        if energy is not None:
            truncated = f":svd-r{lora.rank}:energy={energy:.6f}"
    for key, parameter in expected.items():
        value = translated[key]
        if value.shape != parameter.shape or value.dtype not in {torch.float32, torch.bfloat16}:
            raise BackendContractError(f"H3 initialization tensor descriptor differs: {key}")
    digest = _initialization_content_digest(contract, source_values, translated)
    writers = ":sgf-plus-writer=denoiser-copy" if writer_copies else ""
    identity = f"{stage}:{source}:version={H3_INITIALIZATION_IDENTITY_VERSION}:sha256={digest}{truncated}{writers}:step={step}"
    with torch.no_grad():
        for key, parameter in expected.items():
            parameter.copy_(translated[key].to(device=parameter.device, dtype=parameter.dtype))
        for writer, source_key in writer_copies.items():
            lora.parameter_by_key[writer].copy_(lora.parameter_by_key[source_key])
    return identity
