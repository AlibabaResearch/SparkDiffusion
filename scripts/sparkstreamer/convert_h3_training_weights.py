# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

NATIVE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(NATIVE))
DEFAULT_SOURCE = Path("/path/to/models/MiniMax-H3/FL2VA")
DEFAULT_COMPAT = Path("/path/to/models/MiniMax-H3")
DEFAULT_OUTPUT = Path("/path/to/models/MiniMax-H3-diffusers")
DEFAULT_REFERENCE = Path(
    "/path/to/MiniMax-H3-reference-checkout"
)
CONFIG_NAMES = {
    "num_attention_heads": "num_attention_heads",
    "attention_head_dim": "attention_head_dim",
    "hidden_size": "hidden_size",
    "num_layers": "num_layers",
    "token_refiner_num_layers": "num_refiner_layers",
    "ffn_hidden_size": "ffn_dim",
    "latents_dim": "in_channels",
    "audio_latents_dim": "audio_in_channels",
    "patch_size": "patch_size",
    "text_dim": "text_dim",
    "timestep_input_dim": "freq_dim",
    "time_embed_hidden_size": "time_embed_hidden_dim",
    "time_embed_dim": "time_embed_dim",
    "rope_inv_freq_len": "rope_freq_dim",
    "norm_eps": "norm_eps",
    "qk_norm_eps": "qk_norm_eps",
    "final_norm_eps": "final_norm_eps",
}
TOP_LEVEL = {
    "video_patch_proj": "proj_in",
    "audio_patch_proj": "audio_proj_in",
    "condition_proj": "context_embedder",
    "time_embedder.proj_in": "time_embedder.linear_1",
    "time_embedder.proj_out": "time_embedder.linear_2",
    "final_layer.adaln_proj.linear": "norm_out.linear",
    "final_layer.norm": "norm_out.norm",
    "final_layer.video_out": "proj_out",
    "final_layer.audio_out": "audio_proj_out",
}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value):
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        output.write("\n")


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def target_config(source):
    allowed = set(CONFIG_NAMES) | {
        "_class_name",
        "_diffusers_version",
        "adaln_out_features",
        "final_adaln_out_features",
    }
    if set(source) - allowed:
        raise ValueError(f"Unknown source configuration: {set(source) - allowed}")
    if source["adaln_out_features"] != 18 * source["hidden_size"]:
        raise ValueError("Unexpected modality/AdaLN layout")
    if source["final_adaln_out_features"] != 2 * source["hidden_size"]:
        raise ValueError("Unexpected output AdaLN layout")
    return {**{new: source[old] for old, new in CONFIG_NAMES.items()}, "rope_theta": 10000.0}


def convert_tensor(name, tensor, config):
    if name == "rope.inv_freq":
        expected = 1.0 / (
            10000.0
            ** (
                torch.arange(config["rope_freq_dim"], dtype=torch.float32) / config["rope_freq_dim"]
            )
        )
        if tensor.dtype != torch.float32 or not torch.equal(tensor, expected):
            raise ValueError("Source RoPE frequencies differ from the target's computed buffer")
        return {}
    for old, new in TOP_LEVEL.items():
        if name in (old + ".weight", old + ".bias"):
            return {new + name[len(old) :]: tensor}
    if name == "token_refiner.final_norm.weight":
        return {name: tensor}
    match = re.fullmatch(r"(blocks\.\d+|token_refiner\.blocks\.\d+)\.(.+)", name)
    if match is None:
        raise ValueError(f"Unmapped source tensor: {name}")
    owner, suffix = match.groups()
    owner = owner.replace("token_refiner.blocks.", "token_refiner.refiner_blocks.")
    if owner.startswith("blocks."):
        owner = owner.replace("blocks.", "transformer_blocks.", 1)
    if suffix == "attn.qkv_proj.weight":
        heads, dim, hidden = (
            config["num_attention_heads"],
            config["attention_head_dim"],
            config["hidden_size"],
        )
        if list(tensor.shape) != [heads * 3 * dim, hidden]:
            raise ValueError(f"Unexpected QKV shape: {name}")
        packed = tensor.reshape(heads, 3, dim, hidden)
        return {
            f"{owner}.attn.to_{tag}.weight": packed[:, index]
            .reshape(heads * dim, hidden)
            .contiguous()
            for index, tag in enumerate("qkv")
        }
    if suffix == "mlp.fc1.weight":
        gate, up = tensor.chunk(2, dim=0)
        return {f"{owner}.ff.net.0.proj.weight": torch.cat((up, gate), dim=0)}
    suffixes = {
        "attn.q_norm.weight": "attn.norm_q.weight",
        "attn.k_norm.weight": "attn.norm_k.weight",
        "attn.out_proj.weight": "attn.to_out.0.weight",
        "mlp.fc2.weight": "ff.net.2.weight",
        "norm1.weight": "norm1.weight",
        "norm2.weight": "norm2.weight",
        "adaln_proj.linear.weight": "adaln_proj.linear.weight",
        "adaln_proj.linear.bias": "adaln_proj.linear.bias",
    }
    if suffix not in suffixes:
        raise ValueError(f"Unmapped block tensor: {name}")
    return {f"{owner}.{suffixes[suffix]}": tensor}


def download_manifest(source):
    path = source.parent / "download_manifest.json"
    if not path.is_file():
        print(f"WARNING: {path} not found; the source checksums are not verified", flush=True)
        return None, None
    return {item["Path"]: item for item in read_json(path)["files"]}, path


def check_source_file(manifest, source, relative, path, digest):
    if manifest is None:
        return
    expected = manifest.get(f"{source.name}/{relative}")
    if expected is None:
        raise ValueError(f"download_manifest.json does not list {source.name}/{relative}")
    if path.stat().st_size != expected["Size"] or digest != expected["Sha256"]:
        raise ValueError(f"Source SHA256 differs from download_manifest.json: {path}")


VAE_WEIGHTS = "diffusion_pytorch_model.safetensors"
VAE_INDEX = f"{VAE_WEIGHTS}.index.json"


def vae_weight_files(vae):
    single = vae / VAE_WEIGHTS
    if single.is_file():
        return [single]
    index = vae / VAE_INDEX
    if not index.is_file():
        raise FileNotFoundError(f"No VisualVAE weights in {vae}: expected {VAE_WEIGHTS} or {VAE_INDEX}")
    shards = sorted(set(read_json(index)["weight_map"].values()))
    missing = [name for name in shards if not (vae / name).is_file()]
    if missing:
        raise FileNotFoundError(f"VisualVAE shards listed in {index} are missing: {missing}")
    return [vae / name for name in shards]


def load_vae_weights(vae):
    files = vae_weight_files(vae)
    weights = {}
    for path in files:
        part = load_file(str(path))
        repeated = weights.keys() & part.keys()
        if repeated:
            raise ValueError(f"VisualVAE tensor appears in two shards: {sorted(repeated)[0]}")
        weights.update(part)
    if len(files) > 1 and set(read_json(vae / VAE_INDEX)["weight_map"]) != set(weights):
        raise ValueError(f"VisualVAE shards do not match {vae / VAE_INDEX}")
    return files, weights


def copy_vae_without_weights(vae, target):
    target.mkdir()
    for path in sorted(vae.iterdir()):
        if path.suffix == ".safetensors" or path.name == VAE_INDEX:
            continue
        if path.is_dir():
            shutil.copytree(path, target / path.name)
        else:
            shutil.copyfile(path, target / path.name)


def corrected_vae_decoder(source, baseline, config):
    raw = source / "video_vae/source/model.safetensors"
    manifest, _ = download_manifest(source)
    source_digest = sha256(raw)
    check_source_file(manifest, source, "video_vae/source/model.safetensors", raw, source_digest)
    baseline_files, weights = load_vae_weights(baseline)
    heads = config["decoder_num_attention_heads"]
    dim = config["decoder_attention_head_dim"]
    changed = []
    with safe_open(raw, framework="pt", device="cpu") as original:
        for block in range(config["decoder_num_layers"]):
            prefix = f"decoder.transformer_blocks.{block}"
            for suffix in ("weight", "bias"):
                packed = original.get_tensor(f"{prefix}.attn.to_qkv.{suffix}")
                packed = packed.reshape(heads, 3, dim, *packed.shape[1:])
                replacements = {
                    f"{prefix}.attn.to_{tag}.{suffix}": packed[:, index].reshape(
                        weights[f"{prefix}.attn.to_{tag}.{suffix}"].shape
                    ).contiguous()
                    for index, tag in enumerate("qkv")
                }
                gate, up = original.get_tensor(f"{prefix}.ff.w1.{suffix}").chunk(2, dim=0)
                replacements[f"{prefix}.ff.net.0.proj.{suffix}"] = torch.cat((up, gate), dim=0)
                for name, value in replacements.items():
                    if value.shape != weights[name].shape:
                        raise ValueError(f"VisualVAE decoder tensor shape differs: {name}")
                    weights[name] = value.to(weights[name].dtype)
                    changed.append(name)
    unchanged = set(weights) - set(changed)
    for path in baseline_files:
        with safe_open(path, framework="pt", device="cpu") as previous:
            for name in unchanged & set(previous.keys()):
                if not torch.equal(weights[name], previous.get_tensor(name)):
                    raise ValueError(f"Unrelated VisualVAE tensor changed: {name}")
    return weights, {
        "source": str(raw),
        "source_sha256": source_digest,
        "baseline": str(baseline),
        "baseline_files": [{"path": path.name, "sha256": sha256(path)} for path in baseline_files],
        "decoder_layers": config["decoder_num_layers"],
        "corrected_tensors": changed,
        "unchanged_tensors": len(unchanged),
        "encoder_bitwise_unchanged": True,
        "qkv_layout": "head_qkv_channel_to_separate_projections",
        "swiglu_layout": "gate_up_to_up_gate",
    }


def write_corrected_vae(source, base, output):
    config = read_json(base / "vae/config.json")
    weights, report = corrected_vae_decoder(
        source, base / "vae", config
    )
    vae = output / "vae"
    vae.mkdir()
    shutil.copyfile(base / "vae/config.json", vae / "config.json")
    target = vae / "diffusion_pytorch_model.safetensors"
    save_file(weights, str(target), metadata={"format": "pt"})
    with safe_open(target, framework="pt", device="cpu") as saved:
        for name, value in weights.items():
            if not torch.equal(value, saved.get_tensor(name)):
                raise ValueError(f"Serialized VisualVAE tensor differs: {name}")
    report.update({
        "schema": "sparkstreamer.h3-vae-decoder-conversion.v1",
        "status": "converted_pending_cli_verification",
        "base_model": str(base),
        "target_sha256": sha256(target),
        "original_weights_modified": False,
        "preencoded_data_modified": False,
    })
    write_json(output / "vae-conversion-manifest.json", report)
    return report


def repair_vae_bundle(source, base, output, *, merged_components_only=False):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing model: {output}")
    if merged_components_only:
        encoder = base / "text_encoder"
        index = read_json(encoder / "model.safetensors.index.json")
        required = [encoder / shard for shard in set(index["weight_map"].values())]
        required.extend(base / name for name in (
            "transformer/config.json", "audio_vae/config.json", "audio_vae/diffusion_pytorch_model.safetensors",
            "scheduler/scheduler_config.json", "audio_scheduler/scheduler_config.json", "text_encoder/config.json",
            "processor/preprocessor_config.json", "tokenizer/tokenizer.json",
        ))
        for path in required:
            if not path.is_file():
                raise FileNotFoundError(path)
    elif not (base / "COMPLETE.json").is_file():
        raise ValueError(f"Missing complete baseline model: {base}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        bundle = Path(staging) / "bundle"
        bundle.mkdir()
        report = write_corrected_vae(source, base, bundle)
        for name in ("transformer", "audio_vae", "scheduler", "audio_scheduler", "text_encoder", "processor", "tokenizer"):
            (bundle / name).symlink_to((base / name).resolve(), target_is_directory=True)
        if not merged_components_only:
            write_json(bundle / "COMPLETE.json", {
                "status": report["status"],
                "vae_manifest_sha256": sha256(bundle / "vae-conversion-manifest.json"),
                "base_complete_sha256": sha256(base / "COMPLETE.json"),
            })
        bundle.rename(output)
    print(f"COMPLETE_VAE_DECODER_CONVERSION {output}", flush=True)


def convert(source, compat, stage):
    import diffusers

    from sparkstreamer.backends.minimax_h3.model import SparkARH3Transformer3DModel
    from sparkstreamer.backends.minimax_h3.optional import H3_FP32_PARAMETER_NAMES

    config = target_config(read_json(source / "transformer/config.json"))
    with torch.device("meta"):
        schema_model = SparkARH3Transformer3DModel.from_config(config)
    schema = {name: tuple(value.shape) for name, value in schema_model.state_dict().items()}
    transformer = stage / "transformer"
    transformer.mkdir()
    schema_model.save_config(transformer)
    index = read_json(source / "transformer/model.safetensors.index.json")["weight_map"]
    manifest, manifest_path = download_manifest(source)
    shards = sorted(set(index.values()))
    weight_map, mappings, files = {}, {}, []
    total_size = 0
    for number, shard_name in enumerate(shards, 1):
        path = (source / "transformer" / shard_name).resolve()
        if path.parent != (source / "transformer").resolve():
            raise ValueError("Source shard escapes transformer directory")
        original_digest = sha256(path)
        check_source_file(manifest, source, f"transformer/{shard_name}", path, original_digest)
        converted = {}
        with safe_open(path, framework="pt", device="cpu") as original:
            names = original.keys()
            if set(names) != {name for name, filename in index.items() if filename == shard_name}:
                raise ValueError(f"Source shard/index mismatch: {path}")
            for name in names:
                tensor = original.get_tensor(name)
                values = convert_tensor(name, tensor, config)
                mappings[name] = list(values)
                for target, value in values.items():
                    dtype = torch.float32 if target in H3_FP32_PARAMETER_NAMES else torch.bfloat16
                    if (
                        target not in schema
                        or tuple(value.shape) != schema[target]
                        or value.dtype != dtype
                    ):
                        raise ValueError(f"Target schema/dtype mismatch: {name} -> {target}")
                    if target in weight_map or target in converted:
                        raise ValueError(f"Duplicate target tensor: {target}")
                    converted[target] = value
        destination = (
            transformer / f"diffusion_pytorch_model-{number:05d}-of-{len(shards):05d}.safetensors"
        )
        save_file(converted, str(destination), metadata={"format": "pt"})
        with safe_open(destination, framework="pt", device="cpu") as saved:
            for name, tensor in converted.items():
                if not torch.equal(tensor, saved.get_tensor(name)):
                    raise ValueError(f"Serialized tensor differs: {name}")
                total_size += tensor.numel() * tensor.element_size()
                weight_map[name] = destination.name
        files.append(
            {
                "path": str(destination.relative_to(stage)),
                "size": destination.stat().st_size,
                "sha256": sha256(destination),
                "source": str(path),
                "source_sha256": original_digest,
            }
        )
        print(
            f"CONVERSION shard={number}/{len(shards)} tensors={len(converted)} "
            f"source_checked={'true' if manifest is not None else 'false'}",
            flush=True,
        )
        del converted, tensor, values
        gc.collect()
    if set(weight_map) != set(schema) or set(mappings) != set(index):
        raise ValueError("Incomplete tensor coverage")
    write_json(
        transformer / "diffusion_pytorch_model.safetensors.index.json",
        {"metadata": {"total_size": total_size}, "weight_map": weight_map},
    )
    components = {}
    for name in ("vae", "audio_vae"):
        if name == "vae":
            copy_vae_without_weights(compat / name, stage / name)
        else:
            shutil.copytree(compat / name, stage / name)
        components[name] = {
            "source": str((compat / name).resolve()),
            "reuse": "copied_existing_preencode_compatible_conversion",
        }
        if name == "vae":
            weights, correction = corrected_vae_decoder(
                source,
                compat / name,
                read_json(compat / name / "config.json"),
            )
            save_file(
                weights, str(stage / name / "diffusion_pytorch_model.safetensors"),
                metadata={"format": "pt"},
            )
            components[name]["decoder_correction"] = correction
            components[name]["reuse"] = "encoder_unchanged_decoder_layout_corrected"
            del weights
        for path in sorted((stage / name).iterdir()):
            if path.is_file():
                digest = sha256(path)
                if not (name == "vae" and path.suffix == ".safetensors"):
                    if digest != sha256(compat / name / path.name):
                        raise ValueError(f"Copied component differs: {path}")
                files.append(
                    {
                        "path": str(path.relative_to(stage)),
                        "size": path.stat().st_size,
                        "sha256": digest,
                    }
                )
    for name in ("text_encoder", "processor", "tokenizer"):
        (stage / name).symlink_to((source / name).resolve(), target_is_directory=True)
        components[name] = {
            "source": str((source / name).resolve()),
            "reuse": "local_directory_symlink",
        }
    from diffusers import MiniMaxH3Scheduler

    shifts = read_json(source / "model_index.json")["_minimax_h3"]["sigma_shift_scales"]
    MiniMaxH3Scheduler(shift=shifts["video"]).save_pretrained(stage / "scheduler")
    MiniMaxH3Scheduler(shift=shifts["audio"]).save_pretrained(stage / "audio_scheduler")
    report = {
        "schema": "sparkstreamer.h3-weight-conversion.v1",
        "status": "converted_pending_runtime_verification",
        "source": str(source),
        "source_manifest_sha256": sha256(manifest_path) if manifest_path is not None else None,
        "converter_sha256": sha256(Path(__file__)),
        "torch_version": torch.__version__,
        "diffusers_version": diffusers.__version__,
        "source_tensor_count": len(index),
        "target_tensor_count": len(weight_map),
        "parameter_count": sum(value.numel() for value in schema_model.parameters()),
        "tensor_mapping": mappings,
        "files": files,
        "components": components,
        "nonpersistent_buffer_verified_and_omitted": "rope.inv_freq",
        "root_loader": (
            "sparkstreamer.backends.minimax_h3.optional "
            "(component loaders; not a legacy DiffusionPipeline)"
        ),
        "scheduler_shifts": shifts,
        "original_weights_modified": False,
    }
    write_json(stage / "conversion_manifest.json", report)


def inputs(seed, device):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    tags = torch.tensor([1] * 4 + [0] * 8 + [2] * 4, device=device)
    video = torch.arange(4, 12, device=device)
    audio = torch.arange(12, 16, device=device)
    text = torch.arange(4, device=device)
    positions = torch.tensor(
        [[i / 4, i % 3, i % 5] for i in range(16)], dtype=torch.float32, device=device
    )
    return {
        "hidden_states": torch.randn(1, 8, 96, generator=generator).to(device),
        "audio_hidden_states": torch.randn(1, 4, 32, generator=generator).to(device),
        "encoder_hidden_states": torch.randn(1, 4, 5120, generator=generator).to(device),
        "timestep": torch.tensor([0.0, 0.2, 0.7, 1.0], device=device),
        "timestep_indices": torch.arange(16, device=device) % 4,
        "token_tags": tags,
        "position_ids": positions,
        "video_indices": video,
        "audio_indices": audio,
        "text_indices": text,
    }


def reference_outputs(source, reference, device):
    sys.path.insert(0, str(reference))
    from veomni.models.diffusers.minimax_h3.minimax_h3_core.minimax_h3_dit import MiniMaxH3DiT

    config = read_json(source / "transformer/config.json")
    with torch.device("meta"):
        model = MiniMaxH3DiT(**config)
    weights = {}
    for path in sorted((source / "transformer").glob("*.safetensors")):
        weights.update(load_file(str(path)))
    frequencies = weights.pop("rope.inv_freq")
    model.load_state_dict(weights, strict=True, assign=True)
    model.rope.inv_freq = frequencies
    del weights
    model = model.eval().requires_grad_(False).to(device=device, dtype=torch.float32)
    results = []
    for seed in (42, 123, 2026):
        data = inputs(seed, device)
        x = torch.zeros(1, 16, 96, device=device)
        a = torch.zeros(1, 16, 32, device=device)
        x[:, data["video_indices"]] = data["hidden_states"]
        a[:, data["audio_indices"]] = data["audio_hidden_states"]
        with torch.inference_mode():
            output = model(
                x=x,
                audio_x=a,
                img_position_ids=data["position_ids"].unsqueeze(0),
                unique_timesteps=data["timestep"],
                inverse_indices=data["timestep_indices"],
                update_mask=torch.ones(8, device=device),
                token_tags=data["token_tags"],
                prompt_embeds=data["encoder_hidden_states"].squeeze(0),
                img_pos_info={"position_ids": data["video_indices"]},
                audio_pos_info={"position_ids": data["audio_indices"]},
                text_pos_info={"position_ids": data["text_indices"]},
                img_pos_for_infer_output_info={"position_ids": data["video_indices"]},
                packed_seq_params={
                    "cu_seqlens_q": torch.tensor([0, 16], device=device),
                    "max_seqlen_q": 16,
                },
                refiner_packed_seq_params={
                    "cu_seqlens_q": torch.tensor([0, 4], device=device),
                    "max_seqlen_q": 4,
                },
            )
        results.append(tuple(value.cpu() for value in output))
        print(f"REFERENCE full_50_blocks seed={seed} complete", flush=True)
    del model, data, x, a, output
    gc.collect()
    torch.cuda.empty_cache()
    return results


def verify(source, stage, reference, gpu):
    from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio, MiniMaxH3Scheduler
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from sparkstreamer.backends.minimax_h3.model import SparkARH3Transformer3DModel
    from sparkstreamer.backends.minimax_h3.optional import validate_parameter_dtypes

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for full-model parity verification")
    device = torch.device(f"cuda:{gpu}")
    if torch.cuda.memory_allocated(device):
        raise RuntimeError("Verification process already has GPU allocations")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with sdpa_kernel(SDPBackend.MATH):
        expected = reference_outputs(source, reference, device)
    model = SparkARH3Transformer3DModel.strict_from_pretrained(
        str(stage),
        subfolder="transformer",
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    validate_parameter_dtypes(model)
    parameter_count = sum(value.numel() for value in model.parameters())
    print(f"STRICT_LOAD transformer parameters={parameter_count} mixed_precision=true", flush=True)
    model.set_attention_backend("native")
    model = model.eval().requires_grad_(False).to(device=device, dtype=torch.float32)
    comparisons = []
    for seed, reference_output in zip((42, 123, 2026), expected, strict=True):
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
            output = model(**inputs(seed, device), return_dict=False)
        comparison = {"seed": seed, "sequence_length": 16, "all_50_blocks": True}
        for name, value, target in zip(("video", "audio"), output, reference_output, strict=True):
            actual = value.squeeze(0).cpu()
            if not torch.isfinite(actual).all() or not torch.isfinite(target).all():
                raise ValueError(f"Nonfinite parity output: {seed}/{name}")
            torch.testing.assert_close(actual, target, rtol=1e-4, atol=1e-4)
            difference = actual - target
            comparison[name] = {
                "max_abs_error": difference.abs().max().item(),
                "relative_l2_error": (difference.norm() / target.norm()).item(),
            }
        comparisons.append(comparison)
        print(f"PARITY seed={seed} {json.dumps(comparison)}", flush=True)
    del model, output
    gc.collect()
    torch.cuda.empty_cache()
    components = {}
    for name, cls in (("vae", AutoencoderKLMiniMaxH3), ("audio_vae", AutoencoderKLMiniMaxH3Audio)):
        model, info = cls.from_pretrained(
            str(stage),
            subfolder=name,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
            local_files_only=True,
            output_loading_info=True,
        )
        problems = {
            key: info.get(key)
            for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
            if info.get(key)
        }
        if problems:
            raise ValueError(f"Component did not strict-load: {name}: {problems}")
        components[name] = {
            "strict_load": True,
            "parameters": sum(value.numel() for value in model.parameters()),
            "same_preencode_component": name == "audio_vae",
            "encoder_matches_preencode": True,
        }
        del model
        gc.collect()
        print(f"STRICT_LOAD component={name} complete", flush=True)
    for name, shift in (("scheduler", 12.0), ("audio_scheduler", 3.0)):
        scheduler = MiniMaxH3Scheduler.from_pretrained(stage / name, local_files_only=True)
        if scheduler.shift != shift:
            raise ValueError(f"Scheduler shift mismatch: {name}")
    report = {
        "status": "strict_load_dtype_and_full_model_fp32_parity_passed",
        "transformer_parameters": parameter_count,
        "transformer_strict_load": True,
        "mixed_precision_contract": "12 FP32 parameters; all other parameters BF16",
        "parity": {
            "dtype": "float32",
            "attention": "torch_sdpa_math",
            "tf32": False,
            "rtol": 1e-4,
            "atol": 1e-4,
            "cases": comparisons,
        },
        "reference_source": str(reference),
        "reference_dit_sha256": sha256(
            reference / "veomni/models/diffusers/minimax_h3/minimax_h3_core/minimax_h3_dit.py"
        ),
        "components": components,
        "training_started": False,
        "released_stage1_and_stage0p5_initializers_included": False,
    }
    write_json(stage / f"verification_{uuid.uuid4().hex}.json", report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument(
        "--compat",
        type=Path,
        default=DEFAULT_COMPAT,
        help="Diffusers-layout H3 bundle whose vae/ encoder and audio_vae/ are reused, e.g. the root of the official "
        "MiniMax-H3 download (a sharded vae/ is read through its index)",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--merged-components-only", action="store_true",
                        help="prepare the base components for --merged using the official Diffusers layout")
    parser.add_argument("--reference-repo", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--verify-stage", type=Path)
    parser.add_argument("--repair-vae-output", type=Path)
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="convert without the GPU parity check against --reference-repo (the check needs a CUDA GPU and the "
        "veomni H3 reference checkout); COMPLETE.json then records status unverified",
    )
    args = parser.parse_args()
    if args.skip_verify and args.verify_stage:
        parser.error("--verify-stage only verifies; it cannot be combined with --skip-verify")
    os.environ["MINIMAX_H3_ATTENTION_IMPLEMENTATION"] = "torch"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    torch.set_num_threads(8)
    if args.merged_components_only:
        if args.repair_vae_output or args.verify_stage or args.skip_verify:
            parser.error("--merged-components-only cannot be combined with full-model conversion switches")
        repair_vae_bundle(args.source.resolve(), args.compat.resolve(), args.output.resolve(), merged_components_only=True)
        return
    if args.repair_vae_output:
        repair_vae_bundle(args.source.resolve(), args.output.resolve(), args.repair_vae_output.resolve())
        return
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing model: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = (
        args.verify_stage.resolve()
        if args.verify_stage
        else output.with_name(f".{output.name}.converting-{uuid.uuid4().hex}")
    )
    if args.verify_stage is None:
        stage.mkdir()
        print(f"STAGING {stage}", flush=True)
        convert(args.source.resolve(), args.compat.resolve(), stage)
    else:
        manifest = read_json(stage / "conversion_manifest.json")
        if manifest["source"] != str(args.source.resolve()):
            raise ValueError("Staged model source differs")
        for item in manifest["files"]:
            path = stage / item["path"]
            if path.stat().st_size != item["size"] or sha256(path) != item["sha256"]:
                raise ValueError(f"Staged model checksum differs: {path}")
    if args.skip_verify:
        print("SKIP_VERIFY strict load and FP32 parity against the reference checkout not run", flush=True)
        report = {"status": "converted_unverified_parity_check_skipped", "transformer_parameters": None}
    else:
        report = verify(args.source.resolve(), stage, args.reference_repo.resolve(), args.gpu)
    write_json(
        stage / "COMPLETE.json",
        {
            "status": report["status"],
            "parameters": report["transformer_parameters"],
            "conversion_manifest_sha256": sha256(stage / "conversion_manifest.json"),
        },
    )
    with (output.parent / ".h3-weight-conversion.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite existing model: {output}")
        stage.rename(output)
    print(f"COMPLETE {output}", flush=True)


if __name__ == "__main__":
    main()
