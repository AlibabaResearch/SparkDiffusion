# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


def _parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="training config of the checkpoints' stage")
    parser.add_argument(
        "--checkpoint", action="append", required=True, help="complete checkpoint directory; repeat for several"
    )
    parser.add_argument("--output-dir", required=True, help="root of <checkpoint>/<run>/ directories")
    parser.add_argument("--export-vllm-cases", default="", help="export frozen validation conditions and GT to this directory")
    parser.add_argument("--prepare-only", action="store_true", help="export cases without loading the transformer or sampling")
    parser.add_argument("--weights", nargs="+", default=["live", "ema"], help="live and/or ema (default: both)")
    parser.add_argument(
        "--history", nargs="+", default=None, help="gt / self / gt_video / gt_audio (default: the config's)"
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Euler steps per chunk of stages 2-3 (default: validation.eval_sampler.num_steps); stages 4-6: 4",
    )
    parser.add_argument(
        "--qat",
        nargs="+",
        default=["auto"],
        help="auto (default: as trained) / off (bf16) / on (fake-quantized as recorded in the checkpoint)",
    )
    parser.add_argument(
        "--noise-seed-offset",
        type=int,
        default=0,
        help="added to every case's frozen-plan noise seed (default 0: the training validation's noise); "
        "runs with an offset end in -seed+K",
    )
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="config overrides (key=value)")
    parser.add_argument("--sample-count", type=int, default=4)
    parser.add_argument("--plan", default="", help="frozen-plan.json; default: <stage dir>/validation/frozen-plan.json")
    parser.add_argument(
        "--training-shards",
        type=int,
        default=0,
        help="logical DP size of the training whose plan is read (Topology.dp_world_size, which split the "
        "plan's slots); default: the config's world_size / sequence_parallel_size",
    )
    parser.add_argument(
        "--staging-root",
        default=os.environ.get("SPARKSTREAMER_INFER_STAGING_ROOT", ""),
        help="local dir (ext4) for create-only publication; default: $SPARKSTREAMER_INFER_STAGING_ROOT, else the run dir",
    )
    parser.add_argument(
        "--fsdp-frozen-base-shard-size",
        type=int,
        default=None,
        help="node-local shards of the frozen base; default: total GPUs (one DP group)",
    )
    return parser.parse_args()


def _run(args: argparse.Namespace) -> int:
    from sparkstreamer.backends.minimax_h3.checkpoint_eval import checkpoint_eval_plan, checkpoint_runs, checkpoint_step
    from sparkstreamer.backends.minimax_h3.qat import checkpoint_qat
    from sparkstreamer.config import load_config

    config = load_config(args.config, args.overrides).mutable_copy()
    if args.prepare_only and args.export_vllm_cases:
        return _export_vllm_cases(args, config)
    try:
        plan = checkpoint_eval_plan(
            config,
            weights=args.weights,
            histories=args.history,
            steps=args.steps,
            qat=args.qat,
            seed_offset=args.noise_seed_offset,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    checkpoints = [Path(path).expanduser().resolve() for path in args.checkpoint]
    if len(set(checkpoints)) != len(checkpoints):
        raise SystemExit("--checkpoint lists a directory twice")
    steps_of = {}
    for checkpoint in checkpoints:
        try:
            steps_of[checkpoint] = checkpoint_step(checkpoint)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        if not (checkpoint / "COMPLETE.json").is_file():
            raise SystemExit(f"incomplete checkpoint (no COMPLETE.json): {checkpoint}")
    sample_count = int(args.sample_count)
    if sample_count < 1:
        raise SystemExit("--sample-count must be positive")
    output = Path(args.output_dir).expanduser().resolve()
    qat_of = {checkpoint: checkpoint_qat(str(checkpoint)) for checkpoint in checkpoints}
    todo = []
    for checkpoint in checkpoints:
        runs, dropped = checkpoint_runs(plan, qat_of[checkpoint] is not None)
        if dropped:
            print(
                f"[h3-eval] {checkpoint.name} was trained without QAT (no qat record in checkpoint-manifest.json); "
                "skipping its --qat on runs",
                flush=True,
            )
        todo.extend(
            (checkpoint, run) for run in runs if not (output / checkpoint.name / run.name / "COMPLETE.json").is_file()
        )
    for checkpoint, run in todo:
        if (output / checkpoint.name / run.name).exists():
            raise SystemExit(f"interrupted run (no COMPLETE.json); move it away first: {output / checkpoint.name / run.name}")
    no_ema = sorted({checkpoint for checkpoint, run in todo if run.weights == "ema" and not _has_ema(checkpoint)})
    for checkpoint in no_ema:
        start = (config.get("checkpoint", {}).get("ema") or {}).get("start_step")
        print(
            f"[h3-eval] {checkpoint.name} has no EMA yet (ema.pt is empty; checkpoint.ema.start_step={start}); "
            "skipping its ema runs",
            flush=True,
        )
    todo = [(checkpoint, run) for checkpoint, run in todo if not (run.weights == "ema" and checkpoint in no_ema)]
    recorded = {json.dumps(qat_of[checkpoint].as_dict(), sort_keys=True) for checkpoint, run in todo if run.qat}
    if len(recorded) > 1:
        raise SystemExit("these checkpoints were trained with different train.qat settings; sample them separately")
    if args.prepare_only and not args.export_vllm_cases:
        raise SystemExit("--prepare-only requires --export-vllm-cases")
    if not todo and not args.prepare_only:
        print(f"[h3-eval] every run is complete under {output}", flush=True)
        return 0
    return _sample(args, config, plan, checkpoints, steps_of, todo, output, sample_count)


def _export_vllm_cases(args, config) -> int:
    import torch
    from PIL import Image
    from safetensors.torch import save_file

    from sparkstreamer.backends.minimax_h3.artifacts import load_silence_latents
    from sparkstreamer.backends.minimax_h3.runtime import _assert_encoder_silence_identity, _reader
    from sparkstreamer.inference import InferenceCase
    from sparkstreamer.inference.validation_plan import validation_plan_key
    from sparkstreamer.runtime import Topology
    from sparkstreamer.runtime.serialization import canonical_json_bytes

    sample_count = int(args.sample_count)
    if sample_count < 1:
        raise SystemExit("--sample-count must be positive")
    plan_path = Path(args.plan).expanduser().resolve() if args.plan else (
        Path(args.checkpoint[0]).expanduser().resolve().parent / "validation" / "frozen-plan.json"
    )
    digest, cases, plan_ids = _read_plan(
        plan_path, config, sample_count, InferenceCase, validation_plan_key, canonical_json_bytes
    )
    plan_document = json.loads(plan_path.read_bytes())
    all_plan_ids = tuple(str(item["sample_id"]) for item in plan_document["cases"])
    if len(all_plan_ids) != int(config["validation"]["sample_count"]):
        raise SystemExit("frozen plan case count differs from the configured validation.sample_count")
    output = Path(args.export_vllm_cases).expanduser().resolve()
    if output.exists():
        raise SystemExit(f"case export exists; choose a new directory: {output}")
    silence, silence_profile = load_silence_latents(str(config["data"]["silence_latents_path"]), pixel_frames=158)
    stream = _reader(
        config, Topology(1, 0, 1, 0, sp_size=1), index_field="test_index", fixed_validation=True,
        fixed_validation_sample_count=len(all_plan_ids), fixed_validation_sample_ids=all_plan_ids,
    )
    rows = []
    try:
        _assert_encoder_silence_identity(stream.encoder_profile, silence_profile)
        if hasattr(stream, "bind_silence_latents"):
            stream.bind_silence_latents(silence)
        for slot, case in enumerate(cases):
            batch = (
                stream._select(slot, stream.candidates[slot])
                if hasattr(stream, "_select") else stream.next()
            )
            if batch is None or batch.sample_id != case.sample_id or batch.start_frame != case.start_frame:
                raise SystemExit(f"validation slot {slot} differs from the frozen plan")
            if int(batch.validation_noise_seed) != case.noise_seed:
                raise SystemExit(f"validation slot {slot} noise seed differs from the frozen plan")
            key = f"slot-{slot:04d}"
            directory = output / "cases" / key
            directory.mkdir(parents=True)
            views = getattr(batch, "rollout_camera_viewmats", None)
            intrinsics = getattr(batch, "rollout_camera_K", None)
            views = (batch.camera_viewmats if views is None else views)[:47].cpu()
            intrinsics = (batch.camera_K if intrinsics is None else intrinsics)[:47].cpu()
            condition = {
                "prompt_embeds": batch.prompt_embeds.cpu().contiguous(),
                "text_token_tags": batch.text_token_tags.cpu().contiguous(),
                "anchor_latents": batch.anchor_latents.cpu().contiguous(),
                "viewmats": torch.cat((views, views[-1:].expand(3, -1, -1))).contiguous(),
                "K": torch.cat((intrinsics, intrinsics[-1:].expand(3, -1, -1))).contiguous(),
            }
            history = {"target_latents": batch.target_latents.cpu().contiguous(),
                       "audio_present": torch.tensor(bool(batch.audio_present), dtype=torch.bool)}
            if batch.audio_latents is not None:
                history["audio_latents"] = batch.audio_latents.cpu().contiguous()
            save_file(condition, str(directory / "condition.safetensors"))
            save_file(history, str(directory / "history.safetensors"))
            Image.new("RGB", (int(config["data"]["width"]), int(config["data"]["height"]))).save(directory / "first.png")
            row = {"key": key, "num_frames": 158, "fps": 24, "validation_noise_seed": case.noise_seed,
                   "caption": case.prompt, "sample_id": case.sample_id, "start_frame": case.start_frame}
            (directory / "READY.json").write_text(json.dumps({"row": row}))
            rows.append(row)
    finally:
        stream.close()
    (output / "plan.json").write_text(json.dumps(rows))
    (output / "EXPORT.json").write_text(json.dumps({"frozen_plan": str(plan_path), "payload_digest": digest}))
    print(f"[h3-eval] exported {len(rows)} frozen cases to {output}", flush=True)
    return 0


def _has_ema(checkpoint: Path) -> bool:
    path = checkpoint / "ema.pt"
    if not path.is_file():
        return False
    import torch

    return torch.load(path, map_location="cpu", mmap=True, weights_only=True) is not None


def _sample(args, config, plan, checkpoints, steps_of, todo, output, sample_count) -> int:
    import contextlib

    from sparkstreamer.backends.minimax_h3 import runtime as rt
    from sparkstreamer.backends.minimax_h3.artifacts import load_silence_latents
    from sparkstreamer.backends.minimax_h3.checkpoint_eval import generation_settings
    from sparkstreamer.backends.minimax_h3.fsdp import initialize_distributed
    from sparkstreamer.backends.minimax_h3.full_inference import build_source_student
    from sparkstreamer.backends.minimax_h3.optional import load_conditioners, load_transformer, require_h3_runtime
    from sparkstreamer.backends.minimax_h3.qat import checkpoint_qat, install_h3_qat
    from sparkstreamer.backends.minimax_h3.weights import load_initial_weights
    from sparkstreamer.inference import InferenceCase, InferenceEngine
    from sparkstreamer.inference.comparison import publish_comparison_partition
    from sparkstreamer.inference.validation_plan import validation_plan_key
    from sparkstreamer.runtime import Topology, rng_identity
    from sparkstreamer.runtime.distributed import gather_and_assert_sp_identity
    from sparkstreamer.runtime.randomness import seed_process
    from sparkstreamer.runtime.serialization import canonical_json_bytes

    torch, _diffusers, _transformers = require_h3_runtime()
    import torch.distributed as dist

    if plan.kind == "sgf":
        from sparkstreamer.backends.minimax_h3.crossdistill_config import checkpoint_stage2_sampler

        for checkpoint in checkpoints:
            if checkpoint_stage2_sampler(str(checkpoint)) is not None:
                raise SystemExit(f"CrossDistill checkpoint (relay sampler), not native SGF: {checkpoint}")

    topology = rt._topology(sp_size=int(config["distributed"]["sequence_parallel_size"]), require_torchrun=True)
    if topology.dp_world_size != 1:
        topology = Topology(
            topology.raw_world_size,
            topology.raw_rank,
            topology.local_world_size,
            topology.local_rank,
            sp_size=topology.raw_world_size,
        )
    initialize_distributed(sp_size=topology.sp_size, local_rank=topology.local_rank)
    local_device = int(os.environ["LOCAL_RANK"]) % torch.cuda.device_count()
    device = torch.device("cuda", local_device)
    seed_process(rng_identity("minimax_h3", int(config["data"].get("seed", 42)), topology).model_init_seed)

    staging_root = Path(args.staging_root).expanduser().resolve() if args.staging_root else None
    if staging_root is not None and topology.raw_rank == 0:
        _probe_directory(staging_root / "probe")
    plan_path = (
        Path(args.plan).expanduser().resolve()
        if args.plan
        else checkpoints[0].parent / "validation" / "frozen-plan.json"
    )
    plan_digest, cases, plan_ids = _read_plan(
        plan_path, config, sample_count, InferenceCase, validation_plan_key, canonical_json_bytes
    )
    trained_dp = max(
        1, int(config["distributed"]["world_size"]) // max(1, int(config["distributed"]["sequence_parallel_size"]))
    )
    args.training_shards = min(int(args.training_shards) or trained_dp, int(topology.raw_world_size))
    selection = (
        Topology(args.training_shards, topology.raw_rank, args.training_shards, topology.raw_rank, sp_size=1)
        if topology.raw_rank < args.training_shards
        else None
    )
    modules = load_transformer(config["model"], device=device)
    shard_size = args.fsdp_frozen_base_shard_size or int(topology.local_world_size)
    model, lora = build_source_student(
        config, modules, local_rank=topology.local_rank, frozen_base_shard_size=shard_size
    )
    model.eval().requires_grad_(False)
    qat_config = next((checkpoint_qat(str(checkpoint)) for checkpoint, run in todo if run.qat), None)
    qat = install_h3_qat(model, lora, qat_config)
    if qat is not None and topology.raw_rank == 0:
        print(f"[h3-qat] inference {qat.metadata()}", flush=True)

    silence, silence_profile = load_silence_latents(str(config["data"]["silence_latents_path"]), pixel_frames=158)
    batches = _read_cases(
        rt, dist, config, topology, selection, cases, plan_ids, sample_count, silence, silence_profile, plan_path
    )
    encoder_version = batches.pop("__encoder_version__")
    if plan.kind == "sgf":
        from sparkstreamer.backends.minimax_h3.stage2_av import make_sgf_core

        core = make_sgf_core(model, silence, device, config["train"])
    else:
        core = rt._stage1_core_class(config["train"])(model, silence, device, config["train"], None)
    conditioners = None
    if rt.get_sp_rank() == 0:
        conditioners = load_conditioners(
            config["model"], device=device, qwen=False, video_vae=True, audio_vae=True, schedulers=False
        )
    print(
        f"[h3-eval] MODEL_READY rank={topology.raw_rank} kind={plan.kind} sampler={plan.sampler} "
        f"runs={len(todo)} memory_gib={torch.cuda.memory_allocated() / 2**30:.2f}",
        flush=True,
    )
    for checkpoint in checkpoints:
        for weights in plan.weights:
            runs = [run for done, run in todo if done == checkpoint and run.weights == weights]
            if not runs:
                continue
            spec = {"path": str(checkpoint), "stage": plan.load_stage, "weight_source": weights}
            if plan.load_stage == "stage1":
                spec["stage1_attention"] = "segmented"
            weights_id = load_initial_weights(spec, lora)
            for run in runs:
                quantized = run.qat
                with qat.suspended() if qat is not None and not quantized else contextlib.nullcontext():
                    _sample_run(
                        rt, dist, topology, core, conditioners, device, plan, run, checkpoint, steps_of[checkpoint],
                        weights_id, cases, batches, sample_count, encoder_version, output, staging_root,
                        plan_path, plan_digest, generation_settings, InferenceCase, InferenceEngine,
                        publish_comparison_partition, gather_and_assert_sp_identity,
                        qat.metadata()["config"] if quantized else None,
                    )
    return 0


def _read_plan(plan_path, config, sample_count, InferenceCase, validation_plan_key, canonical_json_bytes):
    if not plan_path.is_file():
        raise SystemExit(f"no frozen validation plan at {plan_path}")
    try:
        document = json.loads(plan_path.read_bytes())
        body = {key: value for key, value in document.items() if key != "payload_digest"}
        plan_digest = hashlib.sha256(canonical_json_bytes(body)).hexdigest()
        if plan_digest != document["payload_digest"]:
            raise SystemExit(f"frozen validation plan digest differs: {plan_path}")
        plan_cases = tuple(
            InferenceCase(
                slot=int(item["slot"]),
                sample_id=str(item["sample_id"]),
                prompt=str(item["prompt"]),
                start_frame=int(item["start_frame"]),
                noise_seed=int(item["noise_seed"]),
                camera_fingerprint=str(item["camera_fingerprint"]),
                metadata=dict(item["metadata"]),
            )
            for item in document["cases"]
        )
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"cannot read the frozen validation plan {plan_path}: {exc}") from exc
    plan_keys = {
        validation_plan_key(
            "minimax_h3",
            {
                **config,
                "distributed": {
                    **config["distributed"],
                    "world_size": world_size,
                    "sequence_parallel_size": sp_size,
                    "context_parallel_size": 1,
                },
            },
        )
        for world_size, sp_size in (
            (int(config["distributed"]["world_size"]), int(config["distributed"]["sequence_parallel_size"])),
            (int(config["distributed"]["world_size"]), 1),
            (1, 1),
        )
    }
    if document.get("plan_key") not in plan_keys:
        raise SystemExit(f"the frozen validation plan at {plan_path} was made by another config")
    if [case.slot for case in plan_cases[:sample_count]] != list(range(sample_count)):
        raise SystemExit("the frozen validation plan lacks the leading slots")
    return plan_digest, plan_cases[:sample_count], tuple(case.sample_id for case in plan_cases)


def _read_cases(
    rt, dist, config, topology, selection, cases, plan_ids, sample_count, silence, silence_profile, plan_path
):
    stream = rt._reader(
        config,
        topology if selection is None else selection,
        index_field="test_index",
        fixed_validation=True,
        fixed_validation_sample_count=len(plan_ids),
        fixed_validation_sample_ids=plan_ids,
    )
    try:
        rt._assert_encoder_silence_identity(stream.encoder_profile, silence_profile)
        rt._assert_encoder_audio_identity(
            stream.encoder_profile,
            silence_profile,
            preencode_version=str(config["data"]["preencode_version"]),
            silence_latents=silence,
        )
        stream.bind_silence_latents(silence)
        read_error = ""
        batches = {}
        if selection is not None:
            stream.cursor = int(selection.dp_rank)
            try:
                while stream.cursor < sample_count:
                    slot = stream.cursor
                    stream.cursor = slot + int(selection.dp_world_size)
                    batch = stream._select(slot, stream.candidates[slot])
                    if batch is not None:
                        batches[int(batch.validation_slot)] = batch
            except Exception as exc:
                read_error = f"{type(exc).__name__}: {exc}"
                print(f"[h3-eval] rank {topology.raw_rank}: validation read failed: {read_error}", file=sys.stderr)
        encoder_version = str(stream.encoder_profile["format_version"])
    finally:
        stream.close()
    errors = [None] * int(topology.raw_world_size)
    gathered = [None] * int(topology.raw_world_size)
    if dist.is_initialized():
        dist.all_gather_object(errors, read_error)
        dist.all_gather_object(gathered, batches)
    else:
        gathered = [batches]
    read_failures = [f"rank {index}: {error}" for index, error in enumerate(errors) if error]
    if read_failures:
        raise SystemExit("validation read failed: " + " | ".join(read_failures))
    merged = {}
    for part in gathered:
        if isinstance(part, dict):
            for slot, batch in part.items():
                merged.setdefault(slot, batch)
    missing = sorted(set(range(sample_count)) - set(merged))
    if missing:
        raise SystemExit(f"validation slots {missing} were not read by any rank ({plan_path})")
    for slot in range(sample_count):
        if int(merged[slot].validation_noise_seed) != cases[slot].noise_seed:
            raise SystemExit(
                f"slot {slot} differs from the plan: slot={merged[slot].validation_slot} "
                f"seed={merged[slot].validation_noise_seed}"
            )
    merged["__encoder_version__"] = encoder_version
    return merged


def _sample_run(
    rt, dist, topology, core, conditioners, device, plan, run, checkpoint, step, weights_id, cases, batches,
    sample_count, encoder_version, output, staging_root, plan_path, plan_digest, generation_settings,
    InferenceCase, InferenceEngine, publish_comparison_partition, gather_and_assert_sp_identity, qat_config,
) -> None:
    target = output / checkpoint.name / run.name
    staging = staging_root / f"{output.name}--{checkpoint.name}--{run.name}" if staging_root else target
    settings = generation_settings(plan, run)
    generate = settings.bind(core, core.generate_joint)
    sample_solver = "chunk_euler" if plan.sampler == "chunk_euler" else "self_forcing"
    if topology.raw_rank == 0:
        print(f"[h3-eval] {checkpoint.name} {run.name}: {sample_count} cases", flush=True)
    commit_error = ""
    cases_out = []
    for slot in range(sample_count):
        batch = batches[slot]
        gather_and_assert_sp_identity(
            {
                "sample_id": batch.sample_id,
                "start_frame": batch.start_frame,
                "noise_seed": int(batch.validation_noise_seed),
                "plan_fingerprint": batch.plan_fingerprint,
            },
            sp_size=rt.get_sp_size(),
            group=rt.get_sp_group(),
        )
        generated_latents, generated_audio_latents = rt._collective_call(
            lambda batch=batch: generate(
                batch,
                noise_seed=int(batch.validation_noise_seed) + run.seed_offset,
                num_inference_steps=settings.num_inference_steps,
            ),
            dist=dist,
            topology=topology,
            label=f"{checkpoint.name} {run.name} slot {slot} generation",
        )
        if rt.get_sp_rank() != 0 or commit_error:
            continue
        try:
            metadata = {key: value for key, value in cases[slot].metadata.items() if key != "diag_history"}
            case = InferenceCase(
                slot=slot,
                sample_id=batch.sample_id,
                prompt=cases[slot].prompt,
                start_frame=batch.start_frame,
                noise_seed=int(batch.validation_noise_seed) + run.seed_offset,
                camera_fingerprint=rt.camera_fingerprint(batch),
                metadata={
                    **metadata,
                    **settings.case_metadata,
                    "num_inference_steps": run.steps,
                    "student_step": step,
                    "inference_weight_source": run.weights,
                    "inference_history": run.history,
                    "inference_qat": run.qat,
                    "inference_noise_seed_offset": run.seed_offset,
                    "inference_checkpoint": checkpoint.name,
                },
            )
            packaged = rt.package_generated(
                generated_latents,
                video_vae=conditioners.video_vae,
                device=device,
                weights_id=weights_id,
                num_inference_steps=run.steps,
                reference_latents=batch.target_latents,
                sample_solver=sample_solver,
                audio_latents=generated_audio_latents,
                audio_vae=conditioners.audio_vae,
                audio_condition="generated",
                preencode_version=encoder_version,
            )

            class _Cached:
                family = "minimax_h3"

                def __init__(self, sample):
                    self.sample = sample

                def generate(self, _case, *, weights_id):
                    del _case, weights_id
                    return self.sample

            summary = InferenceEngine(_Cached(packaged)).run(
                [case], weights_id=weights_id, output_dir=staging / "inference-parts" / f"slot-{slot:03d}"
            )
            publish_comparison_partition(
                summary.output_dir,
                staging,
                step=0,
                pass_name="inference",
                cases=sample_count,
                dp_world_size=1,
                sp_size=int(topology.sp_size),
                run_root=staging,
                logical_world_size_per_round=1,
            )
            cases_out.append(slot)
        except Exception as exc:
            commit_error = f"rank {topology.raw_rank}: slot {slot}: {type(exc).__name__}: {exc}"
    failures = rt._collective_failures(dist, topology, commit_error)
    if failures:
        raise SystemExit(f"{checkpoint.name} {run.name}: output failed: " + " | ".join(failures))
    if rt.get_sp_rank() == 0:
        (staging / "COMPLETE.json").write_text(
            json.dumps(
                {
                    "schema": "sparkstreamer.scheme-a-checkpoint-eval.v1",
                    "checkpoint": str(checkpoint),
                    "step": step,
                    "kind": plan.kind,
                    "weight_source": run.weights,
                    "history": run.history,
                    "num_inference_steps": run.steps,
                    "qat": qat_config,
                    "noise_seed_offset": run.seed_offset,
                    "sampler": plan.sampler,
                    "weights_id": weights_id,
                    "slots": cases_out,
                    "plan": str(plan_path),
                    "plan_digest": plan_digest,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        if staging != target:
            copy_directory(target, staging)
    if dist.is_initialized():
        dist.barrier()


def _probe_directory(path: Path) -> None:
    import shutil
    import tempfile

    from sparkstreamer.errors import BackendContractError
    from sparkstreamer.runtime.create_only import publish_directory_no_replace

    root = path.parent
    root.mkdir(parents=True, exist_ok=True)
    probe = Path(tempfile.mkdtemp(dir=root))
    try:
        (probe / "a").mkdir()
        publish_directory_no_replace(
            probe / "a",
            probe / "b",
            error_type=BackendContractError,
            label="inference staging probe",
        )
    except Exception as exc:
        raise SystemExit(
            f"{root} cannot publish create-only directories ({exc}); pass --staging-root or "
            "SPARKSTREAMER_INFER_STAGING_ROOT on a local ext4 filesystem"
        ) from exc
    finally:
        shutil.rmtree(probe, ignore_errors=True)


def copy_directory(target: Path, staging: Path) -> None:
    import shutil

    if target.exists():
        raise SystemExit(f"output already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(staging, target)


if __name__ == "__main__":
    sys.exit(_run(_parse()))
