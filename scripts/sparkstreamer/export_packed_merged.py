#!/usr/bin/env python3
"""Export a released SparkStreamer checkpoint as a single-card packed merged transformer.

Loads the base + adapter through the serving path with SPARKSTREAMER_QAT_PACK=kernels
(TP1), then writes:

    <output>/transformer/diffusion_pytorch_model-00001-of-000NN.safetensors   packed QAT + BF16 weights
    <output>/transformer/diffusion_pytorch_model.safetensors.index.json       shard index
    <output>/writer/manifest.json + writer_correction.safetensors             SGF+ writer sidecar
    <output>/config/sparkstreamer_merged_config.json                          merged-mode config (RoLA etc.)

The exported directory is consumed by scripts/sparkstreamer/vllm_infer.py with
--merged <output> --quantization qat plus the SPARKSTREAMER_SGF_PLUS_WRITER=<output>/writer
environment variable.

Run inside a venv prepared by scripts/sparkstreamer/install_serving.sh, e.g.:

    SPARKSTREAMER_QAT_PACK=kernels CUDA_VISIBLE_DEVICES=0 python scripts/sparkstreamer/export_packed_merged.py \
        --bundle /path/to/SolarWM-h3-33B-base-vae-decoder-fixed-20261021 \
        --checkpoint /path/to/SparkStreamer-H3-33B-158F-4Step-FP8 \
        --output /path/to/sparkstreamer-merged-export \
        --verify

--verify re-loads the exported directory through the merged arm in a fresh process and
bitwise-compares every dumped tensor against the adapter arm (Packing is deterministic,
so the two arms must match exactly).
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def _parse_size(text: str) -> int:
    text = text.strip().upper()
    scale = 1
    for suffix, factor in (("KB", 1024), ("MB", 1024**2), ("GB", 1024**3), ("B", 1)):
        if text.endswith(suffix):
            scale, text = factor, text[: -len(suffix)].strip()
            break
    value = float(text)
    if value <= 0:
        raise ValueError(f"invalid shard size: {text!r}")
    return int(value * scale)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the packed single-card merged transformer + SGF+ writer sidecar")
    parser.add_argument("--bundle", required=True, help="converted base model directory (text_encoder/, vae/, ...)")
    parser.add_argument("--checkpoint", required=True, help="release directory (adapter.pt, checkpoint-manifest.json)")
    parser.add_argument("--weights", default="live", choices=["live", "ema"], help="which adapter state to merge")
    parser.add_argument("--output", required=True, help="directory to write")
    parser.add_argument("--max-shard-size", default="4.8GB", help="upper bound per safetensors shard")
    parser.add_argument("--arm", choices=["export", "merged", "adapter", "compare"],
                        help="internal: run one phase (the default runs all phases when --verify is set)")
    parser.add_argument("--verify", action="store_true",
                        help="re-load the export through the merged arm and compare every tensor")
    args = parser.parse_args()

    os.environ["SPARKSTREAMER_STAGE"] = "auto"
    os.environ.setdefault("SPARKSTREAMER_QAT_PACK", "kernels")
    os.environ.setdefault("SPARKSTREAMER_VIDEO_VAE_DTYPE", "float16")

    if args.arm == "compare":
        _compare(args)
        return
    if args.arm is None and args.verify:
        base = [
            sys.executable, os.path.abspath(__file__),
            "--bundle", str(Path(args.bundle).resolve()),
            "--checkpoint", str(Path(args.checkpoint).resolve()),
            "--weights", args.weights,
            "--output", str(Path(args.output).resolve()),
            "--arm",
        ]
        for arm in ("export", "merged", "adapter"):
            started = time.perf_counter()
            subprocess.run(base + [arm], check=True)
            print(f"[export] arm {arm} done in {time.perf_counter() - started:.1f}s", flush=True)
        _compare(args)
        return
    if args.arm is None:
        args.arm = "export"
    _run_arm(args)


def _run_arm(args) -> None:
    parser0 = argparse.ArgumentParser()
    parser0.add_argument("--arm", default="export")
    args.arm = parser0.parse_args(["--arm", args.arm]).arm
    device = torch.device("cuda", 0)
    torch.set_num_threads(32)

    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.config.load import LoadConfig
    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.distributed.parallel_state import (
        destroy_distributed_env,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm_omni.diffusion.forward_context import set_forward_context
    from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
    from vllm_omni.platforms import current_omni_platform

    from sparkstreamer.serving import register as _register_serving

    current_omni_platform.set_device(device)
    _register_serving()

    model_config = {
        "sparkstreamer_rola_provider": "triton",
        "sparkstreamer_quant": "auto",
        "sparkstreamer_text_encoder_device": "cpu",
        "sparkstreamer_text_encoder_resident": True,
        "sparkstreamer_video_vae_device": str(device),
    }
    quantization = None
    if args.arm in ("export", "adapter"):
        model_config["sparkstreamer_checkpoint_path"] = str(Path(args.checkpoint).resolve())
        model_config["sparkstreamer_checkpoint_weights"] = args.weights
    else:
        merged_out = Path(args.output).resolve()
        sidecar = merged_out / "config" / "sparkstreamer_merged_config.json"
        merged_cfg = json.loads(sidecar.read_text())
        if not isinstance(merged_cfg, dict):
            raise ValueError(f"{sidecar}: expected a JSON object")
        audio_layout = merged_cfg.pop("sparkstreamer_audio_layout", None)
        if audio_layout:
            os.environ.setdefault("SPARKSTREAMER_AUDIO_LAYOUT", str(audio_layout))
        audio_lag = merged_cfg.pop("sparkstreamer_audio_lag_latents", None)
        if audio_lag is not None:
            os.environ.setdefault("SPARKSTREAMER_AUDIO_LAG", str(int(audio_lag)))
        audio_window = merged_cfg.pop("sparkstreamer_audio_window_rule", None)
        if audio_window:
            os.environ.setdefault("SPARKSTREAMER_AUDIO_WINDOW", str(audio_window))
        model_config = {**merged_cfg, **model_config}
        model_config["sparkstreamer_merged_transformer"] = str(merged_out)
        quantization = "qat"

    config = OmniDiffusionConfig(
        model=str(Path(args.bundle).resolve()),
        model_class_name="SparkStreamerH3Pipeline",
        dtype=torch.bfloat16,
        enforce_eager=True,
        parallel_config=DiffusionParallelConfig(
            tensor_parallel_size=1, sequence_parallel_size=1, ulysses_degree=1
        ),
        quantization_config=quantization,
        model_config=model_config,
    )
    init_distributed_environment(
        world_size=1, rank=0, local_rank=0,
        distributed_init_method=f"file:///tmp/swm-export-{os.getpid()}",
    )
    try:
        initialize_model_parallel(tensor_parallel_size=1, ulysses_degree=1, sequence_parallel_size=1)
        with (
            set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cuda"))),
            set_current_diffusion_config(config),
            set_forward_context(omni_diffusion_config=config),
            torch.inference_mode(),
        ):
            pipeline = DiffusersPipelineLoader(LoadConfig(), config).load_model("cuda", device=device)
            if args.arm == "export":
                _write_package(pipeline.transformer, args)
            else:
                _dump_state(pipeline.transformer, args, args.arm)
    finally:
        destroy_distributed_env()


def _iter_export_tensors(transformer):
    for name, param in transformer.named_parameters():
        if param.numel() == 0:
            continue  # packed projections leave an empty .weight placeholder
        if ".sparkstreamer_writer." in name:
            continue  # the SGF+ writer correction ships as a separate sidecar
        yield name, param
    for name, buffer in transformer.named_buffers():
        if buffer.numel() == 0:
            continue
        if ".sparkstreamer_writer." in name:
            continue  # the SGF+ writer correction ships as a separate sidecar
        yield name, buffer


def _write_package(transformer, args) -> None:
    out = Path(args.output)
    tf_dir = out / "transformer"
    tf_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    _write_shards(tf_dir, transformer, args.max_shard_size)
    _write_config_sidecar(out, args)
    _write_writer_sidecar(out, args)
    print(f"[export] wrote {out} in {time.perf_counter() - started:.1f}s", flush=True)


def _write_shards(tf_dir: Path, transformer, max_shard_size: str) -> None:
    items = list(_iter_export_tensors(transformer))
    total_size = sum(tensor.numel() * tensor.element_size() for _, tensor in items)
    max_bytes = _parse_size(max_shard_size)
    shard_count = max(1, math.ceil(total_size / max_bytes))
    weight_map: dict[str, str] = {}
    current: dict[str, torch.Tensor] = {}
    current_bytes = 0
    shard_index = 0

    def flush():
        nonlocal current, current_bytes, shard_index
        if not current:
            return
        name = f"diffusion_pytorch_model-{shard_index + 1:05d}-of-{shard_count:05d}.safetensors"
        save_file(current, tf_dir / name)
        for key in current:
            weight_map[key] = name
        shard_index += 1
        current, current_bytes = {}, 0

    for key, tensor in items:
        tensor = tensor.detach().cpu().contiguous()
        nbytes = tensor.numel() * tensor.element_size()
        if current and current_bytes + nbytes > max_bytes:
            flush()
        current[key] = tensor
        current_bytes += nbytes
    flush()
    if shard_index != shard_count or len(weight_map) != len(items):
        raise RuntimeError(f"internal sharding error: {shard_index} shards for {len(items)} tensors")
    index = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
    index_bytes = json.dumps(index, indent=2) + "\n"
    (tf_dir / "diffusion_pytorch_model.safetensors.index.json").write_text(index_bytes)
    print(
        f"[export] transformer: {len(items)} tensors, {total_size / 2**30:.1f} GiB, "
        f"{shard_index} shards",
        flush=True,
    )


def _write_config_sidecar(out: Path, args) -> None:
    manifest = json.loads((Path(args.checkpoint) / "checkpoint-manifest.json").read_text())
    extras = manifest["contract"]["extras"]
    rola = (extras.get("rola") or {}).get("config", {})
    sgf_plus = (extras.get("sgf_plus") or {}).get("config", {})
    profile = extras.get("training_profile") or {}
    if not sgf_plus.get("split_rola", False):
        raise ValueError("an SGF+ split-RoLA checkpoint is required for this export")
    merged_cfg = {
        "schema": "sparkstreamer.merged-config.v1",
        "sparkstreamer_quant": "qat",
        "sparkstreamer_rola_enabled": True,
        "sparkstreamer_rola_rank": int(rola.get("rank", 128)),
        "sparkstreamer_rola_topk_ratio": float(rola.get("topk_ratio", 0.1)),
        "sparkstreamer_rola_block_size": int(rola.get("block_size", 64)),
        "sparkstreamer_rola_dense_chunks": int(rola.get("dense_chunks", 1)),
        "sparkstreamer_rola_force_current_block": bool(rola.get("force_current_block", True)),
        "sparkstreamer_sgf_plus_split_rola": True,
        "sparkstreamer_audio_layout": str(profile.get("audio_layout", "")),
        "sparkstreamer_audio_lag_latents": int(profile.get("audio_lag_latents", 0) or 0),
        "sparkstreamer_audio_window_rule": str(profile.get("audio_window_rule", "time_trim")),
    }
    (out / "config").mkdir(parents=True, exist_ok=True)
    (out / "config" / "sparkstreamer_merged_config.json").write_text(json.dumps(merged_cfg, indent=2) + "\n")
    print(f"[export] config/sparkstreamer_merged_config.json: {json.dumps(merged_cfg)}", flush=True)


def _write_writer_sidecar(out: Path, args) -> None:
    from sparkstreamer.serving.pipeline import (
        LORA_ALPHA,
        LORA_RANK,
        SGF_PLUS_WRITER_SCHEMA,
        _expected_targets,
        build_correction,
        canonical_lora_key,
    )

    component = "ema.pt" if args.weights == "ema" else "adapter.pt"
    payload = torch.load(Path(args.checkpoint) / component, map_location="cpu", weights_only=True, mmap=True)
    if args.weights == "ema":
        if not isinstance(payload, dict) or not isinstance(payload.get("shadow"), dict):
            raise ValueError("ema.pt has no compatible EMA shadow")
        shadow = payload["shadow"]
    else:
        if not isinstance(payload, dict) or not isinstance(payload.get("state"), dict):
            raise ValueError("adapter.pt has no compatible live adapter state")
        shadow = payload["state"]
    denoiser: dict[str, torch.Tensor] = {}
    writer: dict[str, torch.Tensor] = {}
    for key, value in shadow.items():
        canon = canonical_lora_key(key)
        if canon.endswith((".lora_A.context.weight", ".lora_B.context.weight")):
            writer[
                canon.replace(".lora_A.context.weight", ".lora_A.weight").replace(
                    ".lora_B.context.weight", ".lora_B.weight"
                )
            ] = value
        elif ".attn.rola_context." in canon or ".attn.rola." in canon:
            continue
        else:
            denoiser[canon] = value
    correction = build_correction(denoiser, writer)
    expected = {f"{target}.{suffix}.weight" for target in _expected_targets() for suffix in ("lora_A", "lora_B")}
    if set(correction) != expected:
        raise ValueError(
            f"writer sidecar covers {len(correction) // 2} of {len(expected) // 2} expected targets "
            f"(missing example: {sorted(expected - set(correction))[:3]})"
        )
    writer_dir = out / "writer"
    writer_dir.mkdir(parents=True, exist_ok=True)
    save_file(correction, writer_dir / "writer_correction.safetensors")
    (writer_dir / "manifest.json").write_text(
        json.dumps({"schema": SGF_PLUS_WRITER_SCHEMA, "rank": LORA_RANK, "alpha": LORA_ALPHA}, indent=2) + "\n"
    )
    size = sum(value.numel() * value.element_size() for value in correction.values())
    print(f"[export] writer sidecar: {len(correction)} tensors, {size / 2**30:.2f} GiB", flush=True)


def _dump_state(transformer, args, arm: str) -> None:
    verify_dir = Path(args.output) / ".verify"
    verify_dir.mkdir(parents=True, exist_ok=True)
    state = {name: tensor.detach().cpu().contiguous() for name, tensor in _iter_export_tensors(transformer)}
    save_file(state, verify_dir / f"{arm}.safetensors")
    size = sum(value.numel() * value.element_size() for value in state.values())
    print(f"[export] dumped arm {arm}: {len(state)} tensors, {size / 2**30:.1f} GiB", flush=True)


def _compare(args) -> None:
    verify_dir = Path(args.output) / ".verify"
    merged = load_file(verify_dir / "merged.safetensors", device="cpu")
    adapter = load_file(verify_dir / "adapter.safetensors", device="cpu")
    only_merged = sorted(set(merged) - set(adapter))
    only_adapter = sorted(set(adapter) - set(merged))
    if only_merged or only_adapter:
        print(f"[export] KEY SET MISMATCH: only-merged={only_merged[:5]} only-adapter={only_adapter[:5]}", flush=True)
        raise SystemExit(2)
    mismatches = []
    for key in merged:
        if not torch.equal(merged[key], adapter[key]):
            diff = (merged[key].to(torch.float32) - adapter[key].to(torch.float32)).abs().max().item()
            mismatches.append((key, diff))
    if mismatches:
        for key, diff in mismatches[:8]:
            print(f"[export] MISMATCH {key}: max-abs-diff={diff}", flush=True)
        raise SystemExit(2)
    print(f"[export] VERIFY OK: all {len(merged)} tensors bitwise identical between adapter and merged arms", flush=True)


if __name__ == "__main__":
    main()