# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def _write_case(directory: Path, key: str, video, audio, rate: int, *, fps: float, source_frames: int) -> dict:
    import imageio.v2 as imageio
    import imageio_ffmpeg
    import numpy as np
    import soundfile

    frames = video[:source_frames]
    mp4 = directory / f"{key}.mp4"
    part = mp4.with_name(f".{mp4.stem}.tmp.mp4")
    with imageio.get_writer(
        str(part), fps=fps, codec="libx264", quality=8, macro_block_size=1,
        ffmpeg_params=["-threads", "2", "-pix_fmt", "yuv420p"],
    ) as writer:
        for frame in frames:
            writer.append_data(frame)
    part.replace(mp4)
    result = {"frames_written": int(frames.shape[0]), "fps": fps}
    if audio is None:
        return result
    wav = directory / f"{key}.wav"
    part = wav.with_name(f".{wav.stem}.tmp.wav")
    soundfile.write(str(part), np.ascontiguousarray(audio.T), rate, subtype="PCM_16", format="WAV")
    part.replace(wav)
    duration = source_frames / 24.0
    av = directory / f"{key}.av.mp4"
    part = av.with_name(f".{av.stem}.tmp.mp4")
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-y", "-i", str(mp4), "-i", str(wav),
            "-filter_complex", f"[0:v]setpts=N/(24*TB)[v];[1:a]apad=whole_dur={duration},atrim=duration={duration}[a]",
            "-map", "[v]", "-map", "[a]", "-r", "24", "-frames:v", str(source_frames),
            "-c:v", "libx264", "-crf", "18", "-preset", "fast", "-pix_fmt", "yuv420p", "-threads", "2",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(part),
        ],
        check=True,
    )
    part.replace(av)
    result.update(
        audio_seconds=round(audio.shape[-1] / rate, 4),
        av_seconds=duration,
        audio_peak=float(np.abs(audio).max()),
        audio_rms=float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))),
    )
    return result


OPT_ENV = {"SPARKSTREAMER_FAST": "1", "SPARKSTREAMER_FUSE_ROPE_PROPE": "1"}


def _sync_serving_env_flags() -> None:
    for name in (
        "sparkstreamer.serving.attention",
        "sparkstreamer.serving.rola_sparse_exact",
    ):
        mod = sys.modules.get(name)
        if mod is not None and hasattr(mod, "sync_env_flags"):
            mod.sync_env_flags()


def _active_opt_flags() -> dict[str, bool]:
    attn = sys.modules.get("sparkstreamer.serving.attention")
    bsa = sys.modules.get("sparkstreamer.serving.rola_sparse_exact")
    return {
        "fast": bool(getattr(attn, "ENABLED", os.environ.get("SPARKSTREAMER_FAST", "0") == "1")),
        "fuse_rope_prope": bool(
            getattr(attn, "_FUSE_ROPE_PROPE", os.environ.get("SPARKSTREAMER_FUSE_ROPE_PROPE", "0") == "1")
        ),
        "bsa_tma": bool(getattr(bsa, "_TMA", os.environ.get("SPARKSTREAMER_BSA_TMA", "0") == "1")),
        "bsa_ws": bool(getattr(bsa, "_WS", os.environ.get("SPARKSTREAMER_BSA_WS", "0") == "1")),
    }


_DEPLOYMENT_ENV = frozenset("SPARKSTREAMER_" + suffix for suffix in """
    ADALN_OFFLOAD ADALN_PRECOMPUTE ANCHOR_ON_GPU AUDIO_LAG AUDIO_LAYOUT AUDIO_WINDOW AV_WINDOW_CACHE
    BSA_STAGES BSA_TMA BSA_WARPS BSA_WS DECODE_ASYNC ENCODER_DEVICE ENCODER_LAYERWISE
    ENCODER_LAYERWISE_PIN ENCODER_RESIDENT FAST FAST_CAPTURE FAST_VAE_DEVICES FAST_VAE_GRAPH
    FAST_VAE_SPREAD FUSED_BS FUSED_WARPS FUSE_ROPE_PROPE H3_QAT_TRITON HISTORY_CHUNKS KV_GPU_CHUNKS KV_OFFLOAD
    KV_PIN MEM_REPORT MERGED_TRANSFORMER NVTX OFFLOAD_BLOCKS OFFLOAD_MIN_FREE OFFLOAD_MODE OFFLOAD_PROFILE
    PREFIX_MLP_CACHE PREFIX_PROBE QAT_CACHE_DEQUANT QAT_GEMM QAT_PACK ROLA_BLOCK ROLA_DENSE_CHUNKS
    ROLA_ENABLED ROLA_FALLBACK ROLA_LOWRANK ROLA_PROVIDER ROLA_RANK ROLA_TOPK SEGMENT_CACHE
    SGF_PLUS_WARMUP SGF_PLUS_WRITER SINGLE_CARD TILE_SIZES_MEMO TOOL_CHUNK_TIME VAE_LAYERWISE
    VAE_NARROW_HALF VAE_TILES VAE_TILES_ASYNC VAE_TILES_PENDING VAE_TILES_PIPELINE VAE_TILING
    VAE_TWO_PHASE VIDEO_VAE_DEVICE VIDEO_VAE_DTYPE VISIBLE_BUFFER WARMUP
""".split())
_DEFAULT_WIDTH, _DEFAULT_HEIGHT = 1344, 768


def _deployment_env(environ):
    return {key: value for key, value in environ.items() if key in _DEPLOYMENT_ENV}


def _verified_condition_sha256(case: Path, ready: dict) -> str:
    from sparkstreamer.backends.minimax_h3.source_length_cache import file_sha256

    path = case / "condition.safetensors"
    digest = file_sha256(path)
    if ready.get("condition_sha256") is not None and ready["condition_sha256"] != digest:
        raise ValueError(f"{path} disagrees with READY.json; prepare the case again")
    return digest


def _completed_case(path: Path, identity: dict, request: dict, *, save_latents: bool) -> bool:
    if not path.is_file():
        return False
    previous = json.loads(path.read_text())
    if "raw_image_sha256" in request and "request" not in previous:
        raise ValueError(f"{path}: older result has no raw input fingerprints; select another --output-dir")
    if "request" not in previous and (request["width"], request["height"]) != (_DEFAULT_WIDTH, _DEFAULT_HEIGHT):
        raise ValueError(f"{path}: older result has no dimensions to verify this resolution; select another --output-dir")
    if (
        any(previous.get(name) != value for name, value in identity.items())
        or previous.get("request", request) != request
        or previous.get("fps") != request["fps"]
        or (
            "sparkstreamer_env" in previous
            and _deployment_env(previous["sparkstreamer_env"]) != _deployment_env(os.environ)
        )
    ):
        raise ValueError(f"{path}: output directory contains a different run; select another --output-dir")
    outputs = []
    if request["output_type"] != "latent":
        outputs.append(path.with_suffix(".mp4"))
        if "audio_seconds" in previous:
            outputs.extend([path.with_suffix(".wav"), path.with_suffix(".av.mp4")])
    if save_latents:
        outputs.append(path.with_suffix(".latents.safetensors"))
    return all(output.is_file() for output in outputs)


def _packed_quantization(path: str) -> str:
    import json

    root = Path(path or "")
    index = root / "diffusion_pytorch_model.safetensors.index.json"
    if not index.is_file():
        # merged packages keep the index inside the transformer/ subfolder
        index = root / "transformer" / "diffusion_pytorch_model.safetensors.index.json"
        if not index.is_file():
            return ""
    try:
        weight_map = json.loads(index.read_text()).get("weight_map", {})
    except (OSError, ValueError):
        return ""
    return "qat" if any(name.endswith(".weight_codes") for name in weight_map) else ""


def _provider(choice: str, device) -> str:
    import torch

    if choice != "auto":
        return choice
    if torch.version.hip is not None:
        return "triton"
    return "auto" if torch.cuda.get_device_capability(device)[0] == 12 else "triton"


def _warn_about_no_peer_transport(world: int, local_rank: int) -> None:
    import torch

    shm = os.environ.get("NCCL_SHM_DISABLE", "").strip().lower()
    if shm in ("1", "true", "yes"):
        print(
            f"[sparkstreamer] rank {local_rank}/{world}: NCCL_SHM_DISABLE={shm} disables the peer transport; "
            "the ranks of this host will exchange through TCP and TP collectives can cost seconds per chunk",
            flush=True,
        )
    ifname = os.environ.get("NCCL_SOCKET_IFNAME", "")
    if ifname and world <= torch.cuda.device_count():
        print(
            f"[sparkstreamer] NOTE NCCL_SOCKET_IFNAME={ifname!r} is pinned; a single-host run does not need it",
            flush=True,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--bundle", required=True,
        help="the converted MiniMax-H3 base directory (output of convert_h3_training_weights.py) or a models dir holding SolarWM-h3-33B-base/"
    )
    parser.add_argument("--checkpoint", default="", help="a AV-curriculum checkpoint_model_<step> directory")
    parser.add_argument(
        "--merged", default="",
        help="a pre-merged deployment transformer directory instead of an adapter (one-card 32 GB runs)",
    )
    parser.add_argument(
        "--quantization", default="",
        help="engine quantization_config for a packed checkpoint (e.g. qat); the weights already carry codes/scales",
    )
    parser.add_argument("--weights", default="live", choices=["live", "ema"],
                        help="live (adapter.pt, the released model; default) or ema (ema.pt)")
    parser.add_argument("--plan", required=True, help="the long-video plan json (rows with key, num_frames, fps)")
    parser.add_argument("--cases", required=True, help="root containing one directory per plan key")
    parser.add_argument(
        "--raw-cases", action="store_true",
        help="encode first.png and the plan caption at inference time; read the camera trajectory from camera.json",
    )
    parser.add_argument(
        "--frames",
        default="source",
        help="'source' or an explicit target frame count >= 22 (e.g. 158, 481)",
    )
    parser.add_argument("--seed", type=int, default=42, help="noise seed of plan rows without their own")
    parser.add_argument("--fps-policy", default="source", choices=["source", "h3"])
    parser.add_argument("--tp", type=int, default=1, help="tensor parallel size")
    parser.add_argument("--sp", type=int, default=1, help="Ulysses sequence parallel size")
    parser.add_argument("--provider", default="auto", choices=["auto", "triton", "flashinfer", "torch"])
    parser.add_argument(
        "--vae-device", default="",
        help="cuda:N for the video VAE; a card outside the DiT ranks keeps decode fully off the DiT",
    )
    parser.add_argument("--silence", default="", help="h3_silence_153_158_170.safetensors (the bundle's if unset)")
    parser.add_argument("--height", type=int, default=_DEFAULT_HEIGHT)
    parser.add_argument("--width", type=int, default=_DEFAULT_WIDTH)
    parser.add_argument(
        "--quant", default="auto",
        help="fake quantization as native QAT: auto (as trained), off, on (QAT-trained only)",
    )
    parser.add_argument(
        "--opt", default="off", choices=["off", "on"],
        help="on: the fast path (condition K/V recorded once, current rows only) and the fused rope+PRoPE kernels",
    )
    parser.add_argument(
        "--stage", default="auto", choices=["auto", "2", "3", "4", "5", "6", "1r"],
        help="course stage to sample: the manifest names the checkpoint family, this names the stage "
             "(auto = the release rule: 5, 6, Stage1-R, or course stage 4; a stage-7 checkpoint runs as 6)",
    )
    parser.add_argument(
        "--steps", type=int, default=None,
        help="steps per chunk: 2-64 on the Euler stages 2-3 (default 29), always 4 on the SGF stages",
    )
    parser.add_argument(
        "--history", default=os.environ.get("SPARKSTREAMER_HISTORY", "self"),
        choices=["self", "gt", "gt_video", "gt_audio"],
        help="KV history to commit: self (generated) or GT latents from history.safetensors",
    )
    parser.add_argument(
        "--history-cases", default="",
        help="directory of per-case history.safetensors; defaults to --cases",
    )
    parser.add_argument(
        "--output-type", default="np", choices=["np", "pil", "pt", "latent"],
        help="latent skips the VAE decode: DiT-only timing and latents without media files",
    )
    parser.add_argument(
        "--allow-video-only", action="store_true",
        help="benchmark a prefix-audio checkpoint through the video-only path (no SPARKSTREAMER_AUDIO_LAYOUT)",
    )
    parser.add_argument("--save-latents", action="store_true", help="also write <key>.latents.safetensors")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    if not args.checkpoint and not args.merged:
        raise SystemExit("--checkpoint or --merged is required")
    if args.checkpoint and args.merged:
        raise SystemExit("--checkpoint and --merged are alternatives")
    source = args.merged or args.checkpoint

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank, local_rank = int(os.environ.get("RANK", "0")), int(os.environ.get("LOCAL_RANK", "0"))
    if args.tp * args.sp != world:
        raise SystemExit(f"--tp {args.tp} x --sp {args.sp} must equal the {world} launched ranks")
    if args.tp > 1:
        os.environ.setdefault("SPARKSTREAMER_ALLOW_TP", "1")
    for name, value in OPT_ENV.items():
        os.environ[name] = value if args.opt == "on" else "0"
    _sync_serving_env_flags()
    os.environ["SPARKSTREAMER_STAGE"] = args.stage
    if args.steps is not None:
        os.environ["SPARKSTREAMER_STAGE_STEPS"] = str(args.steps)
    rows = json.loads(Path(args.plan).read_text())
    if not isinstance(rows, list) or not rows:
        raise SystemExit(f"{args.plan}: a nonempty JSON row array is required")
    cases = Path(args.cases)
    out = Path(args.output_dir)
    files = ("first.png", "camera.json") if args.raw_cases else ("READY.json",)
    missing = [cases / row["key"] / name for row in rows for name in files if not (cases / row["key"] / name).is_file()]
    if missing:
        raise SystemExit(f"missing case inputs: {', '.join(str(path) for path in missing[:4])}")

    import torch
    from PIL import Image
    from sparkstreamer.backends.minimax_h3.source_length_cache import file_sha256
    from sparkstreamer.runtime.distributed import collective_rank_zero_call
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
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.platforms import current_omni_platform

    device = torch.device("cuda", local_rank)
    torch.set_num_threads(32 if rank == 0 else 1)
    current_omni_platform.set_device(device)
    if args.opt == "on" and torch.version.hip is None and torch.cuda.get_device_capability(device)[0] == 9:
        os.environ.setdefault("SPARKSTREAMER_BSA_TMA", "1")
        _sync_serving_env_flags()
    from sparkstreamer.serving import register as _register_serving

    _register_serving()
    provider = _provider(args.provider, device)
    model_config = {
        "ar_diffusion_height": args.height,
        "ar_diffusion_width": args.width,
        "sparkstreamer_rola_provider": provider,
        "sparkstreamer_quant": args.quant,
        "sparkstreamer_text_encoder_device": "cpu",
        "sparkstreamer_text_encoder_resident": True,
        "sparkstreamer_video_vae_device": args.vae_device or str(device),
    }
    if args.merged:
        model_config["sparkstreamer_merged_transformer"] = args.merged
        merged_config_path = Path(args.merged) / "config" / "sparkstreamer_merged_config.json"
        if merged_config_path.is_file():
            merged_config = json.loads(merged_config_path.read_text())
            if not isinstance(merged_config, dict):
                raise SystemExit(f"{merged_config_path}: expected a JSON object")
            audio_layout = merged_config.pop("sparkstreamer_audio_layout", None)
            if audio_layout:
                os.environ.setdefault("SPARKSTREAMER_AUDIO_LAYOUT", str(audio_layout))
            # the audio lag and window rule the checkpoint was trained with (absent in older sidecars: pipeline defaults)
            audio_lag = merged_config.pop("sparkstreamer_audio_lag_latents", None)
            if audio_lag is not None:
                os.environ.setdefault("SPARKSTREAMER_AUDIO_LAG", str(int(audio_lag)))
            audio_window = merged_config.pop("sparkstreamer_audio_window_rule", None)
            if audio_window:
                os.environ.setdefault("SPARKSTREAMER_AUDIO_WINDOW", str(audio_window))
            # explicit flags and environment variables win over the shipped sidecar
            model_config = {**merged_config, **model_config}
        # an SGF+ (stage 7) package ships its writer correction beside the transformer; without it the commit
        # forward silently runs without the writer
        writer_dir = Path(args.merged) / "writer"
        if (writer_dir / "manifest.json").is_file():
            os.environ.setdefault("SPARKSTREAMER_SGF_PLUS_WRITER", str(writer_dir))
    else:
        model_config["sparkstreamer_checkpoint_path"] = args.checkpoint
        model_config["sparkstreamer_checkpoint_weights"] = args.weights
    quantization = args.quantization or _packed_quantization(args.merged or args.checkpoint)
    if quantization and not args.quantization:
        print(
            f"[sparkstreamer] packed weights detected -> quantization={quantization!r} "
            "(pass --quantization to override)",
            flush=True,
        )
    if args.silence:
        model_config["sparkstreamer_silence_path"] = args.silence
    config = OmniDiffusionConfig(
        model=args.bundle,
        model_class_name="SparkStreamerH3Pipeline",
        dtype=torch.bfloat16,
        enforce_eager=True,
        parallel_config=DiffusionParallelConfig(
            tensor_parallel_size=args.tp, sequence_parallel_size=args.sp, ulysses_degree=args.sp
        ),
        quantization_config=quantization or None,
        model_config=model_config,
    )
    init_distributed_environment(
        world_size=world, rank=rank, local_rank=local_rank,
        distributed_init_method="env://" if "MASTER_ADDR" in os.environ else f"file:///tmp/swm-infer-{os.getpid()}",
    )
    if world > 1:
        _warn_about_no_peer_transport(world, local_rank)
    started = time.perf_counter()
    try:
        initialize_model_parallel(tensor_parallel_size=args.tp, ulysses_degree=args.sp, sequence_parallel_size=args.sp)
        with (
            set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cuda"))),
            set_current_diffusion_config(config),
            set_forward_context(omni_diffusion_config=config),
            torch.inference_mode(),
        ):
            pipeline = DiffusersPipelineLoader(LoadConfig(), config).load_model("cuda", device=device)
            if args.sp > 1:
                from vllm_omni.diffusion.distributed.sp_plan import SequenceParallelConfig
                from vllm_omni.diffusion.forward_context import get_forward_context
                from vllm_omni.diffusion.hooks.sequence_parallel import apply_sequence_parallel

                apply_sequence_parallel(
                    pipeline.transformer,
                    SequenceParallelConfig(ulysses_degree=args.sp),
                    pipeline.transformer._sp_plan,
                )
                get_forward_context().sp_plan_hooks_applied = True
            load_seconds = round(time.perf_counter() - started, 1)
            if rank == 0:
                out.mkdir(parents=True, exist_ok=True)
                print(f"[vllm-infer] loaded in {load_seconds}s: {source} {args.weights} "
                      f"tp={args.tp} sp={args.sp} provider={provider} av={bool(pipeline._av)} "
                      f"stage={pipeline._stage_spec.describe()} "
                      f"quant={pipeline.quant_summary}", flush=True)
            if not pipeline._av and not args.allow_video_only:
                raise SystemExit("this checkpoint is not a chunk-causal AV (course stage 2-5) checkpoint")
            captured: dict = {}
            nvtx = os.environ.get("SPARKSTREAMER_NVTX") == "1"
            if args.save_latents or os.environ.get("SPARKSTREAMER_TOOL_CHUNK_TIME") == "1" or nvtx:
                generate_chunk, decode_audio = pipeline._generate, pipeline._decode_audio

                def _generate(session):
                    import time as _time

                    began = _time.perf_counter()
                    index = session.next_chunk
                    if nvtx:
                        torch.cuda.nvtx.range_push(f"chunk {index}")
                    chunk = generate_chunk(session)
                    if nvtx:
                        torch.cuda.nvtx.range_pop()
                    if os.environ.get("SPARKSTREAMER_TOOL_CHUNK_TIME") == "1" and rank == 0:
                        print(f"[chunk] {index} {_time.perf_counter() - began:.3f}s", flush=True)
                    if args.save_latents:
                        captured.setdefault("video", []).append(chunk.detach().float().cpu())
                    return chunk

                def _decode_audio(latents):
                    captured["audio"] = latents.detach().float().cpu()
                    return decode_audio(latents)

                pipeline._generate, pipeline._decode_audio = _generate, _decode_audio
            for index, row in enumerate(rows, 1):
                key = row["key"]
                case = cases / key
                source_frames = int(row["num_frames"])
                if args.frames == "source":
                    frames = source_frames
                else:
                    try:
                        frames = int(args.frames)
                    except ValueError as exc:
                        raise SystemExit(f"--frames must be 'source' or an integer >= 22, got {args.frames!r}") from exc
                    if frames < 22:
                        raise SystemExit(f"--frames must be >= 22, got {frames}")
                if frames > source_frames:
                    raise SystemExit(f"{key} has {source_frames} source frames, fewer than {frames}")
                seed = int(row.get("validation_noise_seed", row.get("validation_seed", args.seed)))
                run_id = key
                history_path = Path(args.history_cases or args.cases) / key / "history.safetensors"
                if args.history != "self" and not history_path.is_file():
                    raise SystemExit(f"{key}: --history {args.history} needs {history_path}")
                identity = {
                    "history": args.history,
                    "stage": pipeline._stage_spec.stage,
                    "steps": pipeline._stage_spec.steps,
                    "weights": args.weights,
                    "checkpoint": str(Path(source).resolve()),
                    "seed": seed,
                    "frames": frames,
                    "tp": args.tp,
                    "sp": args.sp,
                    "opt": args.opt,
                    "quant": pipeline.quant_summary,
                    "quantization": quantization,
                    "provider": provider,
                }
                ready = {} if args.raw_cases else json.loads((case / "READY.json").read_text())
                caption = (row if args.raw_cases else ready["row"]).get("caption") or key
                fps = None
                if args.output_type != "latent":
                    fps = float(row.get("fps", 24)) if args.fps_policy == "source" else 24.0
                request = {
                    "bundle": str(Path(args.bundle).resolve()),
                    "silence": str(Path(args.silence).resolve()) if args.silence else None,
                    "vae_device": args.vae_device or None,
                    "height": args.height,
                    "width": args.width,
                    "output_type": args.output_type,
                    "fps": fps,
                }
                completed = out / f"{key}.json"
                def check_completed():
                    if args.raw_cases:
                        request["raw_image_sha256"] = file_sha256(case / "first.png")
                        request["raw_camera_sha256"] = file_sha256(case / "camera.json")
                        request["caption"] = caption
                    else:
                        request["condition_sha256"] = _verified_condition_sha256(case, ready)
                    identity["history_sha256"] = file_sha256(history_path) if args.history != "self" else None
                    return _completed_case(completed, identity, request, save_latents=args.save_latents)

                try:
                    already_complete = collective_rank_zero_call(
                        check_completed,
                        dist=torch.distributed, label=f"check completed case {key}", error_type=ValueError,
                    )
                except ValueError as exc:
                    raise SystemExit(str(exc)) from exc
                if already_complete:
                    if rank == 0:
                        print(f"[vllm-infer] {index}/{len(rows)} {key}: done before, skipped", flush=True)
                    continue
                image = Image.open(case / "first.png").convert("RGB")
                extra_args = {"sparkstreamer_history": args.history}
                if args.raw_cases:
                    extra_args["camera"] = json.loads((case / "camera.json").read_text())
                else:
                    extra_args["sparkstreamer_condition"] = str(case / "condition.safetensors")
                if args.history != "self":
                    extra_args["sparkstreamer_history_path"] = str(history_path)
                sampling = OmniDiffusionSamplingParams(
                    height=args.height, width=args.width, num_frames=frames, num_inference_steps=args.steps,
                    guidance_scale=1.0, seed=seed, fps=24, output_type=args.output_type, extra_args=extra_args,
                )
                batch = DiffusionRequestBatch([OmniDiffusionRequest(
                    prompt={"prompt": caption, "multi_modal_data": {"image": image}},
                    sampling_params=sampling, request_id=f"h3-{key}")])
                torch.cuda.synchronize(device)
                captured.clear()
                profiler = None
                if os.environ.get("SWM_TORCH_PROFILE") == "1" and rank == 0:
                    from torch.profiler import ProfilerActivity, profile as _profile

                    profiler = _profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
                    profiler.start()
                begin = time.perf_counter()
                response = pipeline(batch)
                torch.cuda.synchronize(device)
                seconds = time.perf_counter() - begin
                if profiler is not None:
                    profiler.stop()
                    profiler.export_chrome_trace(str(out / f"{key}.torch-trace.json"))
                if rank != 0:
                    continue
                payload, metadata = response.output["payload"], response.output.get("metadata") or {}
                if args.output_type == "latent":
                    latents = payload["latents"]
                    video_sha = hashlib.sha256(latents.float().numpy().tobytes()).hexdigest()
                    written = {}
                else:
                    video = payload["video"][0]
                    audio = payload["audio"][0] if "audio" in payload else None
                    rate = int((metadata.get("audio") or {}).get("sample_rate", 32000))
                    written = _write_case(out, run_id, video, audio, rate, fps=fps, source_frames=frames)
                    video_sha = hashlib.sha256(video[:frames].tobytes()).hexdigest()
                if args.save_latents:
                    from safetensors.torch import save_file

                    from sparkstreamer.serving.transformer import full_length_geometry

                    keep = full_length_geometry(frames).decode_latents
                    part = out / f".{run_id}.latents.tmp.safetensors"
                    video_latents = (
                        payload["latents"] if args.output_type == "latent"
                        else torch.cat(captured["video"], dim=2)[:, :, :keep]
                    )
                    audio_latents = (
                        payload.get("audio_latents") if args.output_type == "latent" else captured.get("audio")
                    )
                    payload_tensors = {"generated_latents": video_latents.contiguous()}
                    if audio_latents is not None:
                        payload_tensors["generated_audio_latents"] = audio_latents.contiguous()
                    save_file(payload_tensors, str(part))
                    part.replace(out / f"{run_id}.latents.safetensors")
                opt_active = _active_opt_flags()
                if (
                    args.opt == "on"
                    and not getattr(pipeline, "_single_card", {}).get("enabled")
                    and not (opt_active["fast"] and opt_active["fuse_rope_prope"])
                ):
                    print(
                        f"[vllm-infer] WARNING: --opt on requested but active flags are {opt_active}",
                        flush=True,
                    )
                record = {
                    "schema": "sparkstreamer.h3-vllm-case.v1",
                    **identity,
                    "request": request,
                    "key": key,
                    "checkpoint": str(Path(source).resolve()),
                    "weights": args.weights,
                    "history": args.history,
                    "stage": pipeline._stage_spec.stage,
                    "steps": pipeline._stage_spec.steps,
                    "frames": frames,
                    "decoded_frames": int(frames) if args.output_type == "latent" else int(video.shape[0]),
                    "seed": seed,
                    "tp": args.tp,
                    "sp": args.sp,
                    "rola_provider": provider,
                    "opt": args.opt,
                    "opt_active": opt_active,
                    "generate_seconds": round(seconds, 1),
                    "load_seconds": load_seconds,
                    "peak_allocated_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 2),
                    "video_sha256": video_sha,
                    "sparkstreamer_env": _deployment_env(os.environ),
                    **written,
                }
                part = out / f".{key}.json.tmp"
                part.write_text(json.dumps(record, indent=1))
                part.replace(out / f"{key}.json")
                print(f"[vllm-infer] {index}/{len(rows)} {key}: {frames} frames in {seconds:.1f}s "
                      f"(peak {record['peak_allocated_gib']} GiB)", flush=True)
    finally:
        destroy_distributed_env()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
