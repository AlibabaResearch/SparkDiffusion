# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import json
import shlex
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

STAGES = {
    "2": ("causal-multi-dense-fm", "multi-step flow matching, dense attention"),
    "3": ("causal-multi-rola-d2-fm", "multi-step flow matching, RoLA (first 2 chunks dense)"),
    "4": ("causal-few-rola-d2-cd", "causal consistency distillation, 4-step SGF sampler"),
    "5": ("causal-few-rola-d2-dmd-cd", "SGF (DMD) + QAT, 4 steps, self history: a final stage"),
    "6": ("causal-few-rola-d2-dmd-cd-sgfplus", "SGF+ (denoiser + writer LoRA) + QAT: a final stage"),
    "7": (
        "causal-few-rola-d2-dmd-cd-sgfplus-extrap",
        "stage 6 + mixed-length rollouts (train.length_extrapolation): the released model, a final stage",
    ),
}
FINAL_STAGES = ("5", "6", "7")
KIND_OF = {"2": "flow_matching", "3": "flow_matching", "4": "causal_cd", "5": "sgf", "6": "sgf", "7": "sgf"}
SERVING_STAGE = {"7": "6"}
SOURCE_CONFIGS = {
    "5": "infer-causal-few-rola-d2-dmd-cd-source-length-sp8.yaml",
    "6": "infer-causal-few-rola-d2-dmd-cd-sgfplus-source-length-sp8.yaml",
    "7": "infer-causal-few-rola-d2-dmd-cd-sgfplus-source-length-sp8.yaml",
}
QUANT_MODES = {"auto": ("auto",), "off": ("off",), "on": ("on",), "both": ("off", "on")}
MACHINE_ENV = {
    "default": {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "0",
        "NVIDIA_TF32_OVERRIDE": "0",
        "TORCH_NCCL_AVOID_RECORD_STREAMS": "1",
    },
    "a100": {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TORCH_NCCL_AVOID_RECORD_STREAMS": "1",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "OMP_NUM_THREADS": "2",
        "NCCL_BUFFSIZE": "1048576",
        "NCCL_MAX_NCHANNELS": "4",
    },
}
TEMPLATE_KEYS = (
    ("model", "rola"),
    ("model", "adapter"),
    ("model", "sgf_plus"),
    ("model", "student_rope_mode"),
    ("model", "camera_translation_transform"),
    ("train", "audio_layout"),
    ("train", "audio_lag_latents"),
    ("train", "audio_window_rule"),
    ("train", "audio_tail"),
    ("train", "video_timestep_shift"),
    ("train", "audio_timestep_shift"),
    ("train", "num_denoising_steps"),
    ("train", "keyframe_noise_augmentation"),
)


class SettingsError(ValueError):
    pass


@dataclass(frozen=True)
class Launch:
    label: str
    argv: tuple[str, ...]

    def shell(self, env: Mapping[str, str]) -> str:
        prefix = " ".join(f"{key}={shlex.quote(value)}" for key, value in env.items())
        return (prefix + " " if prefix else "") + " ".join(shlex.quote(part) for part in self.argv)


@dataclass(frozen=True)
class Resolved:
    rows: tuple[tuple[str, str, str], ...]
    fixed: tuple[tuple[str, str], ...]
    env: Mapping[str, str]
    launches: tuple[Launch, ...]

    def table(self) -> str:
        width = max(len(name) for name, _, _ in self.rows)
        value_width = min(48, max(len(value) for _, value, _ in self.rows))
        lines = ["H3 inference settings"]
        lines += [f"  {name:<{width}}  {value:<{value_width}}  {why}" for name, value, why in self.rows]
        lines.append("Fixed by training (from the stage's resolved config):")
        lines += [f"  {name}: {value}" for name, value in self.fixed]
        return "\n".join(lines)


def _words(value: str | None) -> list[str]:
    return [word for word in (value or "").replace(",", " ").split() if word]


def _get(env: Mapping[str, str], key: str, default: str = "") -> str:
    return str(env.get(key, "") or default).strip()


def _int(env: Mapping[str, str], key: str, default: int | None = None) -> int | None:
    raw = _get(env, key)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise SettingsError(f"{key} must be an integer, got {raw!r}") from exc


def _flag(env: Mapping[str, str], key: str) -> bool:
    raw = _get(env, key, "0").lower()
    if raw not in ("0", "1", "true", "false", "yes", "no"):
        raise SettingsError(f"{key} must be 0 or 1, got {raw!r}")
    return raw in ("1", "true", "yes")


def _step_of(path: Path) -> int:
    prefix, _, digits = path.name.rpartition("_")
    if prefix != "checkpoint_model" or not digits.isdigit():
        raise SettingsError(f"not a checkpoint_model_<step> directory: {path}")
    return int(digits)


def _checkpoints(stage_dir: Path, choice: str) -> list[Path]:
    found = sorted(
        (path for path in stage_dir.glob("checkpoint_model_*") if (path / "COMPLETE.json").is_file()),
        key=_step_of,
    )
    words = _words(choice) or ["last"]
    if words == ["last"]:
        if not found:
            raise SettingsError(f"no complete checkpoint_model_* under {stage_dir}")
        return [found[-1]]
    if words == ["all"]:
        if not found:
            raise SettingsError(f"no complete checkpoint_model_* under {stage_dir}")
        return found
    picked = []
    by_step = {_step_of(path): path for path in found}
    for word in words:
        if word.isdigit():
            if int(word) not in by_step:
                raise SettingsError(f"CKPT step {word}: no complete checkpoint under {stage_dir} "
                                    f"(complete: {sorted(by_step) or 'none'})")
            picked.append(by_step[int(word)])
        else:
            path = Path(word).expanduser().resolve()
            _step_of(path)
            if not (path / "COMPLETE.json").is_file():
                raise SettingsError(f"incomplete checkpoint (no COMPLETE.json): {path}")
            picked.append(path)
    if len(set(picked)) != len(picked):
        raise SettingsError("CKPT lists a checkpoint twice")
    return picked


def _trained_qat(checkpoint: Path) -> Mapping[str, Any] | None:
    manifest = checkpoint / "checkpoint-manifest.json"
    if not manifest.is_file():
        return None
    extras = json.loads(manifest.read_text(encoding="utf-8")).get("contract", {}).get("extras", {})
    return extras.get("qat")


def _dig(config: Mapping[str, Any], path: Sequence[str]) -> Any:
    value: Any = config
    for key in path:
        if not isinstance(value, Mapping) or key not in value:
            return None
        value = value[key]
    return value


def _differences(template: Any, trained: Any, where: str) -> list[str]:
    if isinstance(template, Mapping):
        if not isinstance(trained, Mapping):
            return [f"{where}: template {template!r}, trained {trained!r}"]
        out = []
        for key, value in template.items():
            out += _differences(value, trained.get(key), f"{where}.{key}")
        return out
    return [] if template == trained else [f"{where}: template {template!r}, trained {trained!r}"]


def _load(path: Path) -> dict:
    from sparkstreamer.config import load_config

    return load_config(path).mutable_copy()


def resolve(env: Mapping[str, str], *, native_dir: Path) -> Resolved:
    rows: list[tuple[str, str, str]] = []

    def row(name: str, value: Any, why: str) -> None:
        rows.append((name, value if isinstance(value, str) else " ".join(map(str, value)), why))

    stage = _get(env, "STAGE")
    if stage not in STAGES:
        raise SettingsError(f"STAGE must be one of {list(STAGES)}, got {stage!r}")
    name, what = STAGES[stage]
    row("STAGE", stage, f"{name}: {what}")

    backend = _get(env, "BACKEND", "auto")
    opt = _get(env, "OPT", "off")
    if backend == "sparkstreamer":
        backend = "native"
    if backend not in ("auto", "native", "vllm"):
        raise SettingsError(f"BACKEND must be auto, native or vllm, got {backend!r}")
    if opt not in ("off", "on"):
        raise SettingsError(f"OPT must be off or on, got {opt!r}")
    if opt == "on" and stage not in FINAL_STAGES:
        raise SettingsError("OPT (the vLLM optimisations) applies to the final stages 5, 6 and 7 only")
    if opt == "on" and backend != "vllm":
        raise SettingsError("OPT=on is the vLLM optimisation bundle: set BACKEND=vllm")
    backend = "native" if backend == "auto" else backend
    if backend == "native":
        for key in ("TP", "SP", "VLLM_PYTHON", "VLLM_TORCHRUN", "ROLA_PROVIDER"):
            if _get(env, key):
                raise SettingsError(f"{key} is a switch of BACKEND=vllm")
    row("BACKEND", backend, "native = this codebase (every stage); vllm = vLLM-Omni (final stages or 158-frame parity)")
    row("OPT", opt, "vllm: on = the fast path (condition K/V once, current rows only) + fused rope/PRoPE kernels")

    if _get(env, "STAGE_DIR"):
        stage_dir = Path(_get(env, "STAGE_DIR")).expanduser().resolve()
    elif _get(env, "RUN_ROOT"):
        stage_dir = (Path(_get(env, "RUN_ROOT")).expanduser() / name).resolve()
    else:
        raise SettingsError("set RUN_ROOT (the stage dir is <RUN_ROOT>/" + name + ") or STAGE_DIR")
    config_path = Path(_get(env, "CONFIG") or stage_dir / "resolved-config.json").expanduser().resolve()
    if not config_path.is_file():
        raise SettingsError(f"no training config at {config_path} (set CONFIG to the stage's resolved-config.json)")
    config = _load(config_path)
    from .checkpoint_eval import checkpoint_kind
    from .sgf_plus import sgf_plus_config

    try:
        kind = checkpoint_kind(config)
    except ValueError as exc:
        raise SettingsError(f"{config_path}: {exc}") from exc
    sgf_plus = sgf_plus_config(config.get("model")) is not None
    extrap = (config.get("train") or {}).get("length_extrapolation")
    extrap = extrap is not None and not (isinstance(extrap, Mapping) and extrap.get("enabled", True) is False)
    if kind != KIND_OF[stage] or sgf_plus != (stage in ("6", "7")) or (stage == "7" and not extrap):
        found = ("6" if not extrap else "6 or 7") if sgf_plus else {
            "flow_matching": "2 or 3", "causal_cd": "4", "sgf": "5"
        }[kind]
        raise SettingsError(f"{config_path} is a stage-{found} config, not stage {stage}")
    checkpoints = _checkpoints(stage_dir, _get(env, "CKPT", "last"))
    row("STAGE_DIR", str(stage_dir), "")
    row("CKPT", [path.name for path in checkpoints], _get(env, "CKPT", "last"))

    weights = _words(_get(env, "WEIGHTS")) or ["live", "ema"]
    if not set(weights) <= {"live", "ema"} or len(set(weights)) != len(weights):
        raise SettingsError(f"WEIGHTS must be live and/or ema, got {weights}")
    row("WEIGHTS", weights, "live = the trained adapter, ema = its moving average")

    frames = _get(env, "FRAMES", "158")
    if frames not in ("158", "source"):
        raise SettingsError(f"FRAMES must be 158 or source, got {frames!r}")

    quant = _get(env, "QUANT", "auto")
    if quant not in QUANT_MODES:
        raise SettingsError(f"QUANT must be one of {list(QUANT_MODES)}, got {quant!r}")
    if stage not in FINAL_STAGES and quant not in ("auto", "off"):
        raise SettingsError(
            "stages 2-4 sample as their checkpoint was trained (QUANT=auto) or in BF16 (QUANT=off); "
            "train.qat exists for stages 2/3/5/6, stage 4 is never QAT-trained"
        )
    qat_of = {path: _trained_qat(path) for path in checkpoints}
    trained = [path.name for path, record in qat_of.items() if record is not None]
    row("QUANT", quant, f"QAT-trained: {trained or 'none'}; on = fake-quantized as trained, auto = as trained")

    machine = _get(env, "MACHINE", "default")
    machine = {"dlc": "default"}.get(machine, machine)
    if machine not in MACHINE_ENV:
        raise SettingsError(f"MACHINE must be one of {list(MACHINE_ENV)}, got {machine!r}")
    launch_env = dict(MACHINE_ENV[machine])
    nproc = _int(env, "NPROC", 8)
    if nproc < 1:
        raise SettingsError("NPROC must be positive")
    shard = _int(env, "SHARD")
    stages = _int(env, "STEPRELAY_STAGES", 1)
    if stages not in (1, 2, 3, 4):
        raise SettingsError("STEPRELAY_STAGES must be 1 (off), 2, 3 or 4")
    if stages > 1:
        if backend != "native" or frames != "source":
            raise SettingsError("STEPRELAY_STAGES requires BACKEND=native and FRAMES=source")
        sp, remainder = divmod(nproc, stages)
        if remainder or sp not in (1, 2, 4, 8):
            raise SettingsError("NPROC must equal STEPRELAY_STAGES times 1, 2, 4 or 8 GPUs per stage")
        if shard is not None and shard != sp:
            raise SettingsError(f"StepRelay requires SHARD={sp} within each stage")
        shard = sp
        row("STEPRELAY_STAGES", str(stages), f"one SP{sp} group per pipeline stage")
    torchrun = _get(env, "TORCHRUN", "torchrun")
    sets = [item.strip() for item in _get(env, "SETS").split(";") if item.strip()]
    for item in sets:
        if "=" not in item:
            raise SettingsError(f"SETS entries must be key=value, got {item!r}")
        if item.partition("=")[0] == "inference.steprelay_stages":
            raise SettingsError("use STEPRELAY_STAGES to configure the pipeline and its process groups")
    row("MACHINE", machine, ", ".join(f"{key}={value}" for key, value in launch_env.items()))
    row("NPROC", str(nproc), "GPUs on one node" if stages > 1 else "one sequence-parallel group per node")

    fixed = [
        ("sampler", "chunk_euler (multi-step)" if kind == "flow_matching" else "four-step SGF"),
        ("history in training validation", str(_dig(config, ("validation", "history")) or "self")),
        ("rola", json.dumps(_dig(config, ("model", "rola")))),
        ("lora rank", str(_dig(config, ("model", "adapter", "rank")))),
        ("sgf_plus", json.dumps(_dig(config, ("model", "sgf_plus")))),
        ("audio", f"{_dig(config, ('train', 'audio_layout'))}, lag {_dig(config, ('train', 'audio_lag_latents'))}"),
        ("resolution", f"{_dig(config, ('data', 'height'))}x{_dig(config, ('data', 'width'))}"),
    ]

    if frames == "source" and stage not in FINAL_STAGES:
        raise SettingsError("FRAMES=source (long video) is for stages 5, 6 and 7; stages 2-4 use FRAMES=158")
    if backend == "vllm" and (stage not in FINAL_STAGES or _get(env, "VLLM_CASES")):
        launches = _vllm_clip_launches(env, row, stage, stage_dir, config, checkpoints, weights, nproc,
                                       torchrun, native_dir, frames, opt, quant, qat_of)
    elif backend == "vllm":
        launches = _vllm_launches(env, row, stage, stage_dir, config, checkpoints, weights, quant, qat_of, nproc,
                                  torchrun, sets, native_dir, frames, opt)

    elif frames == "158":
        launches = _clip_launches(env, row, stage, stage_dir, config_path, checkpoints, weights, quant, nproc, shard,
                                  torchrun, sets, native_dir)
    else:
        launches = _source_launches(env, row, stage, stage_dir, config, checkpoints, weights, quant, qat_of, nproc,
                                    shard, torchrun, sets, native_dir, stages)
    return Resolved(tuple(rows), tuple(fixed), launch_env, tuple(launches))


def _clip_launches(env, row, stage, stage_dir, config_path, checkpoints, weights, quant, nproc, shard, torchrun, sets,
                   native_dir) -> list[Launch]:
    for key in ("TEST_PLAN", "TEST_SET_ROOT", "SEED", "WORK_DIR", "SAVE_LATENTS", "BASE_MODEL", "DATA_ROOT"):
        if _get(env, key):
            raise SettingsError(f"{key} is a switch of FRAMES=source; the 158-frame clips come from the frozen plan")
    if _get(env, "STREAM_DECODE", "auto") != "auto":
        raise SettingsError("STREAM_DECODE is a switch of FRAMES=source")
    history = _words(_get(env, "HISTORY"))
    steps = _int(env, "STEPS")
    if steps is not None and KIND_OF[stage] != "flow_matching":
        raise SettingsError(f"stage {stage} samples with the four-step SGF sampler it was trained for; STEPS is for stages 2-3")
    samples = _int(env, "SAMPLES", 8)
    seed_offset = _int(env, "SEED_OFFSET", 0)
    out = Path(_get(env, "OUT") or stage_dir / "offline-eval").expanduser()
    row("FRAMES", "158", "the stage's frozen validation clips (same cases as training validation)")
    row("HISTORY", history or "(the stage's)", "gt = real latents in the KV history, self = generated")
    row("STEPS", str(steps) if steps is not None else "(the stage's)", "stages 2-3 only")
    row("SAMPLES", str(samples), "cases from the frozen plan")
    row("SEED_OFFSET", str(seed_offset), "0 = the training validation's noise; runs with an offset end in -seed+K")
    row("OUT", str(out), "")
    argv = [torchrun, "--standalone", f"--nproc-per-node={nproc}", str(native_dir / "scripts/sparkstreamer/eval_checkpoints.py"),
            "--config", str(config_path)]
    for checkpoint in checkpoints:
        argv += ["--checkpoint", str(checkpoint)]
    argv += ["--output-dir", str(out), "--weights", *weights]
    if history:
        argv += ["--history", *history]
    if steps is not None:
        argv += ["--steps", str(steps)]
    argv += ["--qat", *QUANT_MODES[quant]]
    argv += ["--sample-count", str(samples)]
    if seed_offset:
        argv += ["--noise-seed-offset", str(seed_offset)]
    if _get(env, "PLAN"):
        argv += ["--plan", str(Path(_get(env, "PLAN")).expanduser().resolve())]
    if _get(env, "STAGING"):
        argv += ["--staging-root", _get(env, "STAGING")]
    if shard is not None:
        argv += ["--fsdp-frozen-base-shard-size", str(shard)]
    training_shards = _int(env, "TRAINING_SHARDS")
    if training_shards is not None:
        argv += ["--training-shards", str(training_shards)]
    for item in sets:
        argv += ["--set", item]
    return [Launch(f"stage {stage}: {len(checkpoints)} checkpoint(s), 158-frame clips", tuple(argv))]


def _vllm_clip_launches(
    env, row, stage, stage_dir, config, checkpoints, weights, nproc, torchrun, native_dir, frames, opt, quant, qat_of,
):
    repo = native_dir
    runner = repo / "scripts" / "sparkstreamer" / "vllm_infer.py"
    if not (runner.is_file() and (repo / "sparkstreamer" / "serving").is_dir()):
        raise SettingsError(f"BACKEND=vllm needs the SparkStreamer serving package ({runner} missing)")
    if frames != "158":
        raise SettingsError("BACKEND=vllm course-stage parity requires FRAMES=158")
    for key in ("SETS", "SEED_OFFSET", "PLAN", "SAMPLES", "TRAINING_SHARDS", "DATA_ROOT", "SHARD", "STAGING"):
        if _get(env, key):
            raise SettingsError(f"{key} is not supported with VLLM_CASES; configure it when exporting cases")
    steps = _int(env, "STEPS")
    if steps is not None and KIND_OF[stage] != "flow_matching":
        raise SettingsError(f"stage {stage} uses the four-step SGF sampler; STEPS is only for stages 2-3")
    from .eval_sampler import parse_histories, check_history

    histories = _words(_get(env, "HISTORY")) or list(parse_histories(config))
    try:
        for history in histories:
            check_history(history)
    except ValueError as exc:
        raise SettingsError(str(exc)) from exc
    if not _get(env, "VLLM_CASES"):
        raise SettingsError("BACKEND=vllm needs VLLM_CASES (native --prepare-only export directory)")
    bundle = _get(env, "BASE_MODEL") or _dig(config, ("model", "checkpoint_path"))
    if not bundle:
        raise SettingsError("training config lacks model.checkpoint_path; set BASE_MODEL")
    vllm_python = _get(env, "VLLM_PYTHON", "python")
    vllm_torchrun = _get(env, "VLLM_TORCHRUN") or (
        str(Path(vllm_python).parent / "torchrun") if "/" in vllm_python else "torchrun"
    )
    provider = _get(env, "ROLA_PROVIDER", "auto")
    if provider not in ("auto", "triton", "flashinfer", "torch"):
        raise SettingsError(f"ROLA_PROVIDER must be auto, triton, flashinfer or torch, got {provider!r}")
    tp, sp = _vllm_parallel(env, row, nproc)
    out = Path(_get(env, "OUT") or stage_dir / "vllm-eval").expanduser().resolve()
    row("VLLM_PYTHON", vllm_python, f"torchrun: {vllm_torchrun}")
    row("ROLA_PROVIDER", provider, "auto: FlashInfer on SM120, Triton elsewhere")
    cases = Path(env["VLLM_CASES"]).expanduser().resolve()
    row("VLLM_CASES", str(cases), "native-exported frozen conditions and per-case GT")
    row("HISTORY", histories, "GT commits affect history only, not generated output")
    launches = []
    for checkpoint in checkpoints:
        for source in weights:
            if source == "ema" and not _has_ema(checkpoint):
                row("skip", f"{checkpoint.name} ema", "no EMA yet")
                continue
            for history in histories:
                for mode in QUANT_MODES[quant]:
                    trained = qat_of[checkpoint] is not None
                    if mode == "on" and not trained:
                        continue
                    suffix = {"off": "", "on": "-qat", "auto": "-qat" if trained else ""}[mode]
                    count = 4
                    if KIND_OF[stage] == "flow_matching":
                        count = steps if steps is not None else (
                            _dig(config, ("validation", "eval_sampler", "num_steps")) or 29
                        )
                        if not 2 <= count <= 64:
                            raise SettingsError("STEPS must be in [2,64] for stages 2-3")
                    run = f"vllm-{source}-{history}-{count}step{suffix}" + ("-opt" if opt == "on" else "")
                    argv = ["env", f"PYTHONPATH={repo}", vllm_torchrun, "--standalone", f"--nproc-per-node={nproc}",
                            str(runner), "--bundle", str(bundle), "--checkpoint", str(checkpoint), "--stage", SERVING_STAGE.get(stage, stage),
                            "--weights", source, "--plan", str(cases / "plan.json"), "--cases", str(cases / "cases"),
                            "--frames", "158", "--tp", str(tp), "--sp", str(sp), "--provider", provider,
                            "--history", history, "--steps", str(count), "--quant", mode,
                            "--opt", opt, "--output-dir", str(out / checkpoint.name / run)]
                    if _flag(env, "SAVE_LATENTS"):
                        argv += ["--save-latents"]
                    argv += ["--history-cases", str(cases / "cases")]
                    launches.append(Launch(f"stage {stage} {checkpoint.name} {run}: vLLM-Omni", tuple(argv)))
    if not launches:
        raise SettingsError("nothing to run (every weights/quantization combination was skipped)")
    return launches


def _source_common(env, row, stage, stage_dir, config, nproc, shard, native_dir, *, frames="source",
                   stages=1) -> dict[str, Any]:
    if stage not in FINAL_STAGES:
        raise SettingsError("FRAMES=source (long video) is for the final stages 5, 6 and 7; stages 2-4 use FRAMES=158")
    history = _words(_get(env, "HISTORY"))
    if history and history != ["self"]:
        raise SettingsError("a long video has no real history past its first clip: HISTORY must be self")
    for key in ("STEPS", "SAMPLES", "PLAN", "SEED_OFFSET", "TRAINING_SHARDS"):
        if _get(env, key):
            raise SettingsError(f"{key} is a switch of FRAMES=158")
    test_plan, test_root = _get(env, "TEST_PLAN"), _get(env, "TEST_SET_ROOT")
    if not test_plan or not test_root:
        raise SettingsError("FRAMES=source needs TEST_PLAN (plan json) and TEST_SET_ROOT (its dataset root)")
    plan_path = Path(test_plan).expanduser().resolve()
    try:
        plan_rows = json.loads(plan_path.read_text(encoding="utf-8"))
        longest = max(int(item["num_frames"]) for item in plan_rows)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SettingsError(f"cannot read TEST_PLAN {plan_path}: {exc}") from exc
    stream = _get(env, "STREAM_DECODE", "auto")
    if stream not in ("auto", "0", "1"):
        raise SettingsError(f"STREAM_DECODE must be auto, 0 or 1, got {stream!r}")
    if stream == "0" and longest > 960:
        raise SettingsError(f"TEST_PLAN has a {longest}-frame video; above 960 frames STREAM_DECODE must be on")
    stream_on = stream == "1" or (stream == "auto" and longest > 960)
    template_path = native_dir / "sparkstreamer" / "configs" / SOURCE_CONFIGS[stage]
    template = _load(template_path)
    mismatches = []
    for path in TEMPLATE_KEYS:
        mismatches += _differences(_dig(template, path), _dig(config, path), ".".join(path))
    if mismatches:
        raise SettingsError(f"{template_path.name} differs from the run's training config: " + "; ".join(mismatches))
    shard = nproc if shard is None else shard
    out = Path(_get(env, "OUT") or stage_dir / "long-video").expanduser().resolve()
    work = Path(_get(env, "WORK_DIR") or out / "condition-cache").expanduser().resolve()
    base = _get(env, "BASE_MODEL") or _dig(config, ("model", "checkpoint_path"))
    data_sets = _data_sets(env, config)
    seed = _int(env, "SEED")
    row("FRAMES", frames, f"whole source length; longest plan row {longest} frames" if frames == "source"
        else "the first 158 frames of every TEST_PLAN case")
    row("HISTORY", "self", "the only history of a long video")
    row("STREAM_DECODE", "1" if stream_on else "0", "required above 960 frames")
    row("SHARD", str(shard), "frozen base sharded within each stage" if stages > 1
        else "frozen base sharded over the node (the AV route needs it on 80 GB cards)")
    row("SEED", str(seed) if seed is not None else "(config's)", "plan rows with their own seed keep it")
    return dict(
        plan_path=plan_path, test_root=Path(test_root).expanduser().resolve(), longest=longest, stream_on=stream_on,
        template_path=template_path, template=template, shard=shard, out=out, work=work, base=base,
        data_sets=data_sets, seed=seed, steprelay_stages=stages,
    )


def _native_source_argv(common, torchrun, nproc, checkpoint, source, *, qat, output_dir, phase="all"):
    step = int(checkpoint.name.rpartition("_")[2])
    stages = common["steprelay_stages"]
    argv = [torchrun, "--standalone"]
    if stages > 1:
        # Cluster jobs may export PET_NNODES and PET_NODE_RANK for the whole allocation.
        argv += ["--nnodes=1", "--node-rank=0"]
    argv += [f"--nproc-per-node={nproc}", "-m", "sparkstreamer", "infer", "--config", str(common["template_path"])]
    overrides = [
        f"model.checkpoint_path={common['base']}",
        f"checkpoint.resume_from={checkpoint}",
        f"checkpoint.weight_source={source}",
        f"inference.expected_step={step}",
        f"inference.plan={common['plan_path']}",
        f"inference.dataset_root={common['test_root']}",
        f"inference.work_dir={common['work']}",
        f"inference.qat={qat}",
        f"inference.stream_decode={'true' if common['stream_on'] else 'false'}",
        f"inference.save_latents={'true' if common['save_latents'] else 'false'}",
        *common["data_sets"],
        f"distributed.world_size={nproc}",
        f"distributed.sequence_parallel_size={nproc // stages}",
        f"train.fsdp.frozen_base_shard_size={common['shard']}",
        f"runtime.output_dir={output_dir}",
    ]
    if stages > 1:
        overrides.append(f"inference.steprelay_stages={stages}")
    if phase != "all":
        overrides.append(f"inference.phase={phase}")
    if common["seed"] is not None:
        overrides.append(f"validation.noise_seed={common['seed']}")
    for item in overrides + common["sets"]:
        argv += ["--set", item]
    return argv


def _source_launches(env, row, stage, stage_dir, config, checkpoints, weights, quant, qat_of, nproc, shard, torchrun,
                     sets, native_dir, stages) -> list[Launch]:
    common = _source_common(env, row, stage, stage_dir, config, nproc, shard, native_dir, stages=stages)
    common.update(sets=sets, save_latents=_flag(env, "SAVE_LATENTS"))
    out = common["out"]
    suffix = f"-steprelay{stages}-sp{shard}" if stages > 1 else ""
    row("OUT", str(out), f"<OUT>/<checkpoint>/<weights>[-qat]{suffix}/")
    modes = QUANT_MODES[quant]
    launches = []
    for checkpoint in checkpoints:
        for source in weights:
            if source == "ema" and not _has_ema(checkpoint):
                row("skip", f"{checkpoint.name} ema", "no EMA yet (saved before checkpoint.ema.start_step)")
                continue
            for mode in modes:
                quantized = qat_of[checkpoint] is not None if mode == "auto" else mode == "on"
                if quantized and qat_of[checkpoint] is None:
                    row("skip", f"{checkpoint.name} {source} qat", "trained without QAT")
                    continue
                run, qat = (f"{source}-qat", "checkpoint") if quantized else (source, "off")
                run += suffix
                argv = _native_source_argv(common, torchrun, nproc, checkpoint, source, qat=qat,
                                           output_dir=out / checkpoint.name / run)
                launches.append(Launch(f"stage {stage} {checkpoint.name} {run}: long video", tuple(argv)))
    if not launches:
        raise SettingsError("nothing to run (every weights/quantization combination was skipped)")
    return launches


def _vllm_parallel(env: Mapping[str, str], row, nproc: int) -> tuple[int, int]:
    tp = _int(env, "TP", max(1, nproc // 2))
    sp = _int(env, "SP", max(1, nproc // tp) if tp else 1)
    if tp < 1 or sp < 1 or tp * sp != nproc:
        raise SettingsError(f"TP x SP must equal NPROC ({nproc}), got TP={tp} SP={sp}")
    if 56 % (tp * sp):
        raise SettingsError(f"TP x SP = {tp * sp} must divide the 56 attention heads")
    row("TP", str(tp), "tensor parallel: each card holds 1/TP of the DiT weights")
    row("SP", str(sp), "Ulysses sequence parallel")
    return tp, sp


def _vllm_launches(env, row, stage, stage_dir, config, checkpoints, weights, quant, qat_of, nproc, torchrun, sets,
                   native_dir, frames, opt) -> list[Launch]:
    if _get(env, "SAVE_LATENTS") and _flag(env, "SAVE_LATENTS"):
        raise SettingsError("SAVE_LATENTS is a switch of the native backend")
    repo = native_dir
    runner = repo / "scripts" / "sparkstreamer" / "vllm_infer.py"
    if not (runner.is_file() and (repo / "sparkstreamer" / "serving").is_dir()):
        raise SettingsError(f"BACKEND=vllm needs the SparkStreamer serving package ({runner} missing)")
    common = _source_common(env, row, stage, stage_dir, config, nproc, None, native_dir, frames=frames)
    common.update(sets=sets, save_latents=False)
    tp, sp = _vllm_parallel(env, row, nproc)
    vllm_python = _get(env, "VLLM_PYTHON", "python")
    vllm_torchrun = _get(env, "VLLM_TORCHRUN") or (
        str(Path(vllm_python).parent / "torchrun") if "/" in vllm_python else "torchrun"
    )
    provider = _get(env, "ROLA_PROVIDER", "auto")
    if provider not in ("auto", "triton", "flashinfer", "torch"):
        raise SettingsError(f"ROLA_PROVIDER must be auto, triton, flashinfer or torch, got {provider!r}")
    row("VLLM_PYTHON", vllm_python, f"torchrun: {vllm_torchrun}")
    row("ROLA_PROVIDER", provider, "auto: FlashInfer on SM120 (RTX 50), the Triton kernel elsewhere (A100, L20)")
    seed = common["seed"] if common["seed"] is not None else _dig(common["template"], ("validation", "noise_seed"))
    fps_policy = _dig(common["template"], ("inference", "fps_policy")) or "source"
    out = common["out"]
    row("OUT", str(out), "<OUT>/<checkpoint>/vllm-<weights>[-qat]/ (condition cache shared with native)")
    first = checkpoints[0]
    prepare = _native_source_argv(common, torchrun, nproc, first, weights[0], qat="off",
                                  output_dir=out / "prepare", phase="prepare")
    launches = [Launch(f"stage {stage}: prepare the TEST_PLAN conditions (native, cached in {common['work']})",
                       tuple(prepare))]
    for checkpoint in checkpoints:
        for source in weights:
            if source == "ema" and not _has_ema(checkpoint):
                row("skip", f"{checkpoint.name} ema", "no EMA yet (saved before checkpoint.ema.start_step)")
                continue
            for mode in QUANT_MODES[quant]:
                trained = qat_of[checkpoint] is not None
                if mode == "on" and not trained:
                    row("skip", f"{checkpoint.name} {source} qat", "trained without QAT")
                    continue
                suffix = {"off": "", "on": "-qat", "auto": "-qat" if trained else ""}[mode]
                run = f"vllm-{source}{suffix}" + ("-opt" if opt == "on" else "")
                argv = ["env", f"PYTHONPATH={repo}", vllm_torchrun, "--standalone", f"--nproc-per-node={nproc}",
                        str(runner), "--bundle", str(common["base"]), "--checkpoint", str(checkpoint),
                        "--weights", source, "--plan", str(common["plan_path"]),
                        "--cases", str(common["work"] / "cases"), "--frames", frames, "--fps-policy", str(fps_policy),
                        "--tp", str(tp), "--sp", str(sp), "--provider", provider,
                        "--quant", mode, "--opt", opt,
                        "--output-dir", str(out / checkpoint.name / run)]
                if seed is not None:
                    argv += ["--seed", str(seed)]
                launches.append(Launch(f"stage {stage} {checkpoint.name} {run}: vLLM-Omni", tuple(argv)))
    if len(launches) == 1:
        raise SettingsError("nothing to run (every weights/quantization combination was skipped)")
    return launches


def _data_sets(env: Mapping[str, str], config: Mapping[str, Any]) -> list[str]:
    data = config.get("data") or {}
    root = _get(env, "DATA_ROOT")
    if root:
        support = f"{root}/latent-wds/minimax-h3-158f-768p-nomind-v1/support"
        values = {
            "data.index_root": root,
            "data.transport.root": root,
            "data.silence_latents_path": f"{support}/h3_silence_153_158_170.safetensors",
            "data.encoder_contract_path": f"{support}/encoder_contract.json",
        }
    else:
        values = {
            "data.index_root": data.get("index_root"),
            "data.transport.root": (data.get("transport") or {}).get("root"),
            "data.silence_latents_path": data.get("silence_latents_path"),
            "data.encoder_contract_path": data.get("encoder_contract_path"),
        }
    for key in ("train_index", "test_index"):
        if data.get(key):
            values[f"data.{key}"] = data[key]
    missing = [key for key, value in values.items() if not value]
    if missing:
        raise SettingsError(f"the run's config has no {missing}; set DATA_ROOT")
    return [f"{key}={value}" for key, value in values.items()]


def _has_ema(checkpoint: Path) -> bool:
    limit = 1 << 20
    manifest = checkpoint / "checkpoint-manifest.json"
    if manifest.is_file():
        files = json.loads(manifest.read_text(encoding="utf-8")).get("files", [])
        for entry in files if isinstance(files, list) else []:
            if isinstance(entry, Mapping) and entry.get("path") == "ema.pt" and isinstance(entry.get("size"), int):
                return entry["size"] > limit
    path = checkpoint / "ema.pt"
    return path.is_file() and path.stat().st_size > limit


def main(argv: Sequence[str] | None = None, env: Mapping[str, str] | None = None) -> int:
    import os
    import subprocess

    native_dir = Path(__file__).resolve().parents[3]
    env = dict(os.environ if env is None else env)
    for arg in sys.argv[1:] if argv is None else argv:
        key, sep, value = arg.partition("=")
        if not sep or not key.isupper():
            print(f"[h3-infer] arguments are KEY=VALUE switches, got {arg!r}", file=sys.stderr)
            return 2
        env[key] = value
    try:
        resolved = resolve(env, native_dir=native_dir)
    except SettingsError as exc:
        print(f"[h3-infer] {exc}", file=sys.stderr)
        return 2
    print(resolved.table(), flush=True)
    for index, launch in enumerate(resolved.launches, 1):
        print(f"[{index}/{len(resolved.launches)}] {launch.label}\n  {launch.shell(resolved.env)}", flush=True)
    if _flag(env, "DRY_RUN"):
        return 0
    child_env = {**os.environ, **resolved.env}
    for index, launch in enumerate(resolved.launches, 1):
        print(f"[h3-infer] start {index}/{len(resolved.launches)}: {launch.label}", flush=True)
        code = subprocess.call(list(launch.argv), env=child_env, cwd=str(native_dir))
        if code:
            print(f"[h3-infer] {launch.label} failed with exit code {code}", file=sys.stderr)
            return code
    return 0


__all__ = ["FINAL_STAGES", "Launch", "Resolved", "STAGES", "SettingsError", "main", "resolve"]

if __name__ == "__main__":
    raise SystemExit(main())
