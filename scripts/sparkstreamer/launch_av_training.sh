#!/usr/bin/env bash
# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
# Pre-rename SPARKSTREAM_* names are still accepted; a SPARKSTREAMER_* name that is set wins.
for _old in $(compgen -e | grep '^SPARKSTREAM_' || true); do
    _new="SPARKSTREAMER_${_old#SPARKSTREAM_}"
    [[ -n "${!_new+x}" ]] || export "$_new=${!_old}"
done

NATIVE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# Training environment, first match: SPARKSTREAMER_TRAIN_ENV; the environment setup_train_env.sh prepares
# (under SPARKSTREAMER_ENV_ROOT, default ~/sparkstreamer-env) when it exists or one of its path variables is
# set; the active Conda environment; the active virtualenv.
ENV_ROOT="${SPARKSTREAMER_ENV_ROOT:-$HOME/sparkstreamer-env}"
CONDA_ROOT="${SPARKSTREAMER_CONDA_ROOT:-${ENV_ROOT}/miniconda3}"
SETUP_ENV="${CONDA_ROOT}/envs/${SPARKSTREAMER_ENV_NAME:-sparkstreamer_h3_av_train}"
if [[ -n "${SPARKSTREAMER_TRAIN_ENV:-}" ]]; then
    TRAIN_ENV="$SPARKSTREAMER_TRAIN_ENV"
elif [[ -n "${SPARKSTREAMER_ENV_ROOT:-}${SPARKSTREAMER_CONDA_ROOT:-}${SPARKSTREAMER_ENV_NAME:-}" || -x "$SETUP_ENV/bin/python" ]]; then
    TRAIN_ENV="$SETUP_ENV"
elif [[ -n "${CONDA_PREFIX:-}" ]]; then
    TRAIN_ENV="$CONDA_PREFIX"
elif [[ -n "${VIRTUAL_ENV:-}" ]]; then
    TRAIN_ENV="$VIRTUAL_ENV"
else
    TRAIN_ENV=''
fi
unset PYTHONHOME
export PYTHONNOUSERSITE=1
export PYTHONPATH="$NATIVE_DIR"

usage() {
    printf '%s\n' \
        'Usage: bash scripts/sparkstreamer/launch_av_training.sh {stage0p5-av|all-a|STAGE_A} --nodes N [--gpus-per-node {4|8}]' \
        '  --run-root SHARED_PATH [--check|--dry-run] [--smoke] [--resume CHECKPOINT] [--set key=value]' \
        'AV curriculum: stage0p5-av is stage 1; all-a runs stages 2-7 in order:' \
        'causal-multi-dense-fm, causal-multi-rola-d2-fm, causal-few-rola-d2-cd, causal-few-rola-d2-dmd-cd,' \
        'causal-few-rola-d2-dmd-cd-sgfplus, causal-few-rola-d2-dmd-cd-sgfplus-extrap.' \
        'STAGE_A runs one of stages 2-7 (upstream finals come from their configs max_steps under --run-root; override with' \
        '--set checkpoint.initialization.<role>.path=...). Stage 5 = plain SGF + QAT, stage 6 = SGF+ + QAT (both MXFP8),' \
        'stage 7 = stage 6 with mixed 50/75/100/145-latent rollouts (train.length_extrapolation); stage 7 gives the released model.' \
        'Switch: LENGTH_EXTRAP=on also adds train.length_extrapolation to stages 5 and 6 (not the released recipe).' \
        'GPUs: --nodes N (or SPARKSTREAMER_NUM_NODES) machines of --gpus-per-node 8 or 4 GPUs (SPARKSTREAMER_GPUS_PER_NODE; default 8).' \
        'Each stage has one config, sparkstreamer/configs/<stage>.yaml (stage 1 on 24 GPUs, stages 2-7 on 32 GPUs). Other GPU counts' \
        'keep its global batch by changing the gradient accumulation (a count that cannot keep it is refused with the' \
        'counts that can). Stages 2-7 start from the final checkpoints of earlier stages under --run-root, stage 1 included.' \
        'Single machine: --nodes 1 (node rank 0, master 127.0.0.1). Several machines: run this same command once per node with' \
        '--node-rank N --master-addr HOST --master-port PORT, or on a platform that injects WORLD_SIZE (node count), RANK,' \
        'NPROC_PER_NODE (GPUs per node), MASTER_ADDR and MASTER_PORT (for example Alibaba Cloud PAI-DLC).' \
        'Priority: command line > SPARKSTREAMER_* > platform environment.' \
        'SPARKSTREAMER_RUN_ROOT may replace --run-root. Python: SPARKSTREAMER_TRAIN_ENV (a Conda/venv directory), else the' \
        'setup_train_env.sh environment under SPARKSTREAMER_ENV_ROOT (default ~/sparkstreamer-env), else the active one.' \
        'Checkpoints stay on --run-root; validation defaults to ~/sparkstreamer_h3_av_runs/RUN_ID/node-N.' \
        'SPARKSTREAMER_VALIDATION_ROOT overrides the local validation root; atomic publication is probed.' \
        'This launcher never installs dependencies; prepare once with scripts/sparkstreamer/setup_train_env.sh --install.' \
        '--check only resolves and probes paths; it may preview node 0 without joining a cluster.'
}

stage="${1:-}"
if [[ "$stage" == '--help' || "$stage" == '-h' || -z "$stage" ]]; then
    usage
    exit 0
fi
shift
case "$stage" in
    stage0p5-av) ;;
    all-a|causal-multi-dense-fm|causal-multi-rola-d2-fm|causal-few-rola-d2-cd|causal-few-rola-d2-dmd-cd-sgfplus) ;;
    causal-few-rola-d2-dmd-cd|causal-few-rola-d2-dmd-cd-sgfplus-extrap) ;;
    *) usage >&2; exit 2 ;;
esac
check=0
smoke=0
resume=''
run_root="${SPARKSTREAMER_RUN_ROOT:-}"
node_rank="${SPARKSTREAMER_NODE_RANK:-}"
master_addr="${SPARKSTREAMER_MASTER_ADDR:-}"
master_port="${SPARKSTREAMER_MASTER_PORT:-}"
nodes_arg="${SPARKSTREAMER_NUM_NODES:-}"
gpus_arg="${SPARKSTREAMER_GPUS_PER_NODE:-}"
overrides=()
while (($#)); do
    case "$1" in
        --check|--dry-run) check=1; shift ;;
        --smoke) smoke=1; shift ;;
        --resume|--run-root|--node-rank|--master-addr|--master-port|--nodes|--gpus-per-node)
            [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { usage >&2; exit 2; }
            case "$1" in
                --resume) resume="$2" ;;
                --run-root) run_root="$2" ;;
                --node-rank) node_rank="$2" ;;
                --master-addr) master_addr="$2" ;;
                --master-port) master_port="$2" ;;
                --nodes) nodes_arg="$2" ;;
                --gpus-per-node) gpus_arg="$2" ;;
            esac
            shift 2 ;;
        --set)
            [[ $# -ge 2 && "$2" == *=* ]] || { usage >&2; exit 2; }
            overrides+=("$2"); shift 2 ;;
        *) usage >&2; exit 2 ;;
    esac
done
if [[ "$stage" == all-a && -n "$resume" ]]; then
    printf '%s\n' 'Resume one stage explicitly, not the whole chain.' >&2
    exit 2
fi
if [[ -z "$TRAIN_ENV" ]]; then
    printf '%s\n' 'No training environment: activate the Conda environment or virtualenv that has requirements-sparkstreamer.txt,' \
        'set SPARKSTREAMER_TRAIN_ENV to its directory, or prepare one with scripts/sparkstreamer/setup_train_env.sh --install.' >&2
    exit 2
fi
TRAIN_ENV="${TRAIN_ENV/#\~/$HOME}"
if [[ ! -x "$TRAIN_ENV/bin/python" ]]; then
    printf 'Training Python not found: %s/bin/python; set SPARKSTREAMER_TRAIN_ENV, activate the environment, or prepare one with scripts/sparkstreamer/setup_train_env.sh --install.\n' "$TRAIN_ENV" >&2
    exit 2
fi
TRAIN_ENV="$(cd "$TRAIN_ENV" && pwd)"
if [[ -d "$TRAIN_ENV/conda-meta" && "$TRAIN_ENV" != "$(cd "${CONDA_PREFIX:-/nonexistent}" 2>/dev/null && pwd || true)" ]]; then
    # Not the active environment: activate it (its activate.d scripts set CUDA paths). The Conda root is
    # SPARKSTREAMER_CONDA_ROOT, the parent of <root>/envs/<name>, or the conda on PATH.
    if [[ -z "${SPARKSTREAMER_CONDA_ROOT:-}" && ! -f "$CONDA_ROOT/etc/profile.d/conda.sh" ]]; then
        if [[ "$TRAIN_ENV" == */envs/* ]]; then
            CONDA_ROOT="${TRAIN_ENV%/envs/*}"
        elif [[ -f "$TRAIN_ENV/etc/profile.d/conda.sh" ]]; then
            CONDA_ROOT="$TRAIN_ENV"
        elif command -v conda >/dev/null 2>&1; then
            CONDA_ROOT="$(conda info --base 2>/dev/null || true)"
        fi
    fi
    if [[ ! -f "$CONDA_ROOT/etc/profile.d/conda.sh" ]]; then
        printf 'Conda activation script not found; set SPARKSTREAMER_CONDA_ROOT: %s\n' "$CONDA_ROOT" >&2
        exit 2
    fi
    source "$CONDA_ROOT/etc/profile.d/conda.sh"
    conda activate "$TRAIN_ENV"
elif [[ -d "$TRAIN_ENV/conda-meta" ]]; then
    :  # the active Conda environment
elif [[ -f "$TRAIN_ENV/bin/activate" ]]; then
    source "$TRAIN_ENV/bin/activate"
else
    printf 'SPARKSTREAMER_TRAIN_ENV must be a Conda or venv directory: %s\n' "$TRAIN_ENV" >&2
    exit 2
fi
PYTHON_BIN="$TRAIN_ENV/bin/python"
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
export NVIDIA_TF32_OVERRIDE=0
# GC threshold keeps headroom for raw cudaMalloc users (cuBLAS handles, NCCL)
# that cannot draw from the caching allocator's hoarded segments.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8
export TORCH_NCCL_AVOID_RECORD_STREAMS=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export SPARKSTREAMER_NUM_NODES="$nodes_arg"
export SPARKSTREAMER_GPUS_PER_NODE="$gpus_arg"
cd "$NATIVE_DIR"
exec "$PYTHON_BIN" - "$stage" "$check" "$smoke" "$resume" "$run_root" "$node_rank" "$master_addr" "$master_port" ${overrides[@]+"${overrides[@]}"} <<'PY'
import hashlib
import ipaddress
import json
import os
import re
import shlex
import signal
import subprocess
import sys
from pathlib import Path

try:
    from sparkstreamer.backends.minimax_h3.stage_chain import (
        A_STAGES, CHAIN_A, GPUS_PER_NODE, SUPPORTED_GPUS_PER_NODE, a_handoff_overrides, a_smoke_overrides,
        config_name, scaled_overrides, unresolved_placeholders,
    )
except ModuleNotFoundError as exc:
    raise SystemExit(f'Training environment dependency missing: {exc.name}; selected Python: {sys.executable}. Activate the prepared training environment or set SPARKSTREAMER_TRAIN_ENV.') from None

stage, check, smoke, resume, run_root, node_rank, master_addr, master_port, *user_overrides = sys.argv[1:]
nodes_arg = os.environ.get('SPARKSTREAMER_NUM_NODES', '').strip()  # --nodes / SPARKSTREAMER_NUM_NODES; WORLD_SIZE must agree
gpus_arg = os.environ.get('SPARKSTREAMER_GPUS_PER_NODE', '').strip()  # --gpus-per-node; NPROC_PER_NODE must agree
check, smoke = bool(int(check)), bool(int(smoke))
if 'LOCAL_RANK' in os.environ or 'LOCAL_WORLD_SIZE' in os.environ:
    raise SystemExit('Already inside a worker environment (LOCAL_RANK/LOCAL_WORLD_SIZE); run this launcher once per node, not inside another torchrun')
if not run_root.strip() or '://' in run_root:
    raise SystemExit('--run-root must be a non-empty shared filesystem path')
node_environment = {key: os.environ.get(key) for key in ('WORLD_SIZE', 'RANK', 'NPROC_PER_NODE', 'MASTER_ADDR', 'MASTER_PORT')}
platform_mode = any(key in os.environ for key in ('WORLD_SIZE', 'RANK', 'NPROC_PER_NODE'))


def positive(value, name):
    if not (value.isascii() and value.isdigit() and int(value) > 0):
        raise SystemExit(f'{name} must be a positive integer, got {value!r}')
    return int(value)


nodes = positive(nodes_arg, '--nodes / SPARKSTREAMER_NUM_NODES') if nodes_arg else None
gpus_per_node = positive(gpus_arg, '--gpus-per-node / SPARKSTREAMER_GPUS_PER_NODE') if gpus_arg else None
if platform_mode:
    missing = [key for key in ('WORLD_SIZE', 'NPROC_PER_NODE') if not (node_environment[key] or '').strip()]
    if missing:
        raise SystemExit('Missing platform node variables: ' + ', '.join(missing))
    value = positive(node_environment['WORLD_SIZE'].strip(), 'WORLD_SIZE (the node count before torchrun, not the GPU worker count)')
    if nodes is not None and nodes != value:
        raise SystemExit(f'--nodes {nodes} disagrees with WORLD_SIZE={value}')
    nodes = value
    value = positive(node_environment['NPROC_PER_NODE'].strip(), 'NPROC_PER_NODE (GPUs per node)')
    if gpus_per_node is not None and gpus_per_node != value:
        raise SystemExit(f'--gpus-per-node {gpus_per_node} disagrees with NPROC_PER_NODE={value}')
    gpus_per_node = value
if nodes is None:
    raise SystemExit('Set the node count with --nodes N (1 for a single machine) or SPARKSTREAMER_NUM_NODES')
gpus_per_node = gpus_per_node or GPUS_PER_NODE
if gpus_per_node not in SUPPORTED_GPUS_PER_NODE:
    raise SystemExit(f'--gpus-per-node must be one of {list(SUPPORTED_GPUS_PER_NODE)} (a frozen-base shard group spans one node), got {gpus_per_node}')
world = nodes * gpus_per_node
node_rank = node_rank or (node_environment['RANK'] or '').strip()
master_addr = master_addr or (node_environment['MASTER_ADDR'] or '').strip()
master_port = master_port or (node_environment['MASTER_PORT'] or '').strip()
single_node = nodes == 1 and not platform_mode
if single_node:
    node_rank = node_rank or '0'
    master_addr = master_addr or '127.0.0.1'
    master_port = master_port or '29500'
if not platform_mode and check:
    node_rank = node_rank or '0'
    master_port = master_port or '40001'
missing = [key for key, value in (('RANK / --node-rank', node_rank), ('MASTER_PORT / --master-port', master_port), ('MASTER_ADDR / --master-addr', master_addr)) if not value]
if check and not platform_mode:
    missing = [key for key in missing if key != 'MASTER_ADDR / --master-addr']
if missing:
    raise SystemExit('Missing node variables or manual overrides: ' + ', '.join(missing))
if not node_rank.isascii() or not node_rank.isdigit() or not 0 <= int(node_rank) < nodes:
    raise SystemExit(f'RANK / --node-rank must be between 0 and {nodes - 1}; it is the node index, not LOCAL_RANK')
node_rank = int(node_rank)
if not master_port.isascii() or not master_port.isdigit() or not 1 <= int(master_port) <= 65535:
    raise SystemExit('MASTER_PORT / --master-port must be between 1 and 65535')
master_port = int(master_port)
if master_addr:
    try:
        address = ipaddress.ip_address(master_addr)
    except ValueError:
        address = None
        if len(master_addr) > 253 or not all(re.fullmatch(r'[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?', label) for label in master_addr.rstrip('.').split('.')):
            raise SystemExit('MASTER_ADDR must be a hostname or unbracketed IP; put the port in MASTER_PORT, without a URL or whitespace')
    loopback = master_addr.rstrip('.').lower() == 'localhost' or (address is not None and address.is_loopback)
    if (loopback and nodes > 1) or (address is not None and address.is_unspecified):
        raise SystemExit(f'{nodes}-node MASTER_ADDR cannot be localhost, loopback or a wildcard address')
master_addr = master_addr or '<MASTER_ADDR>'
torchrun_master_addr = f'[{master_addr}]' if ':' in master_addr else master_addr

try:
    from sparkstreamer.backends.minimax_h3.config import validate_h3_config
    from sparkstreamer.checkpoint import verify_checkpoint
    from sparkstreamer.config import load_config
    from sparkstreamer.data import read_index, resolve_index_path
    from sparkstreamer.errors import SparkARError
    from sparkstreamer.runtime.output_layout import checkpoint_model_dir, probe_training_output_dir
except ModuleNotFoundError as exc:
    raise SystemExit(f'Training environment dependency missing: {exc.name}; selected Python: {sys.executable}. Activate the prepared training environment or set SPARKSTREAMER_TRAIN_ENV.') from None

native = Path.cwd()
run_root = Path(run_root).expanduser().resolve()
os.environ['SPARKSTREAMER_RUN_ROOT'] = str(run_root)
validation_run_id = hashlib.sha256(str(run_root).encode()).hexdigest()[:16]
validation_root = os.environ.get('SPARKSTREAMER_VALIDATION_ROOT') or str(
    Path.home() / 'sparkstreamer_h3_av_runs' / validation_run_id / f'node-{node_rank}'
)
os.environ['SPARKSTREAMER_VALIDATION_ROOT'] = validation_root
stages = list(CHAIN_A) if stage == 'all-a' else [stage]
validation_base = Path(os.environ['SPARKSTREAMER_VALIDATION_ROOT'])


def a_final(upstream):
    # Final live checkpoint of a AV-curriculum stage: this launch's own output if it ran here,
    # else the upstream config's max_steps (21 under --smoke) under --run-root.
    if upstream in produced:
        return produced[upstream]
    if smoke:
        return checkpoint_model_dir(run_root / f'smoke-{upstream}', step=21, width=6)
    try:
        upstream_config = load_config(native / 'sparkstreamer' / 'configs' / config_name(upstream), []).mutable_copy()
    except (SparkARError, OSError, ValueError) as exc:
        raise SystemExit(f'{upstream}: cannot read the upstream config for the handoff step: {exc}') from exc
    return checkpoint_model_dir(run_root / upstream, step=upstream_config['train']['max_steps'], width=6)


# LENGTH_EXTRAP=on: mixed-length rollouts (train.length_extrapolation, length_extrapolation.py) for the
# SGF stages 5 and 6 too; stage 7 has them in its config. Off (unset) leaves the configs and their checkpoint
# contracts untouched.
length_extrap = os.environ.get('LENGTH_EXTRAP', 'off').strip().lower() or 'off'
if length_extrap not in ('on', 'off'):
    raise SystemExit(f'LENGTH_EXTRAP must be on or off, got {length_extrap!r}')
LENGTH_EXTRAP_STAGES = ('causal-few-rola-d2-dmd-cd', 'causal-few-rola-d2-dmd-cd-sgfplus')
LENGTH_EXTRAP_DEFAULT = '{"lengths":[50,75,100,145],"probs":[1,1,1,1],"seed":0,"score_stride":45}'
if length_extrap == 'on' and not any(name in LENGTH_EXTRAP_STAGES for name in stages):
    raise SystemExit('LENGTH_EXTRAP=on applies to stages 5 and 6 (causal-few-rola-d2-dmd-cd[-sgfplus]) only')

plans = []
produced = {}
for current in stages:
    config_path = native / 'sparkstreamer' / 'configs' / config_name(current)
    overrides = []
    try:
        base = load_config(config_path, user_overrides).mutable_copy()
    except (SparkARError, OSError, ValueError) as exc:
        raise SystemExit(f'{current}: invalid configuration: {exc}') from exc
    sharded = base['train'].get('stage') == 'stage2'
    # The config's own topology runs as is; any other GPU count keeps its global batch (scaled_overrides).
    reference = int(base['distributed']['world_size']) == world and (
        not sharded or int(base['train']['fsdp']['frozen_base_shard_size']) == gpus_per_node
    )
    if not reference:
        try:
            overrides += scaled_overrides(
                stage=current, nodes=nodes, gpus_per_node=gpus_per_node,
                sequence_parallel=int(base['distributed']['sequence_parallel_size']),
                micro_batch=int(base['train']['micro_batch_size']),
                global_batch=int(base['train']['global_batch_size']),
                sample_count=int(base['validation']['sample_count']),
                frozen_base_sharded=sharded,
            )
        except (SparkARError, OSError, ValueError) as exc:
            raise SystemExit(str(exc) if isinstance(exc, ValueError) and str(exc).startswith(current) else f'{current}: {exc}') from exc
    if current in A_STAGES:
        if smoke:
            overrides += a_smoke_overrides(current, run_root, validation_base)
        overrides += a_handoff_overrides(current, a_final)
    elif smoke:
        output_name = f'smoke-{current}'
        overrides += [
            'train.max_steps=21', 'checkpoint.save_steps=[20,21]',
            f'runtime.output_dir={json.dumps(str(run_root / output_name))}',
            f'runtime.validation_output_dir={json.dumps(str(Path(os.environ["SPARKSTREAMER_VALIDATION_ROOT"]) / output_name))}',
        ]
        if current == 'stage0p5-av':
            # 21 updates: the Stage0.5-AV EMA guard (decay**max_steps <= 0.05) needs a lower decay.
            overrides += ['checkpoint.ema.decay=0.86']
    if length_extrap == 'on' and current in LENGTH_EXTRAP_STAGES:
        overrides += [f'train.length_extrapolation={LENGTH_EXTRAP_DEFAULT}']
    overrides += user_overrides
    # Validation runs in whole logical-DP waves: a sample count (the config's or one set with --set, which is
    # applied after the rescale above) that does not fill them is rounded up for this stage.
    dp = world // int(base['distributed']['sequence_parallel_size'])
    sample_count = int(base['validation']['sample_count'])
    if sample_count % dp:
        overrides.append(f'validation.sample_count={-(-sample_count // dp) * dp}')
    if current in A_STAGES:
        # The step of an upstream checkpoint is 'final', never a guess: a <..._HANDOFF_STEP> placeholder is a stop.
        try:
            probe = load_config(config_path, overrides).mutable_copy()
        except (SparkARError, OSError, ValueError) as exc:
            raise SystemExit(f'{current}: invalid configuration: {exc}') from exc
        leftover = unresolved_placeholders(probe['checkpoint'].get('initialization', {}))
        if leftover:
            raise SystemExit(f'{current}: unresolved handoff placeholder; set it with --set: ' + '; '.join(leftover))
    if resume:
        overrides += [f'checkpoint.resume_from={json.dumps(resume)}']
    try:
        c = load_config(config_path, overrides).mutable_copy()
        validate_h3_config(c)
    except (SparkARError, OSError, ValueError) as exc:
        raise SystemExit(f'{current}: invalid configuration: {exc}') from exc
    for key in ('output_dir', 'validation_output_dir'):
        overrides.append(f'runtime.{key}={json.dumps(c["runtime"][key])}')
    if c['checkpoint'].get('resume_from'):
        value = c['checkpoint']['resume_from']
        if not isinstance(value, str) or not value.strip() or '://' in value:
            raise SystemExit('checkpoint.resume_from must be a non-empty local path')
        c['checkpoint']['resume_from'] = str(Path(value).expanduser().resolve())
        overrides.append(f'checkpoint.resume_from={json.dumps(c["checkpoint"]["resume_from"])}')
    for role, spec in c['checkpoint'].get('initialization', {}).items():
        value = spec['path']
        if not isinstance(value, str) or not value.strip() or '://' in value:
            raise SystemExit(f'checkpoint.initialization.{role}.path must be a non-empty local path')
        spec['path'] = str(Path(value).expanduser().resolve())
        overrides.append(f'checkpoint.initialization.{role}.path={json.dumps(spec["path"])}')
    if c['distributed']['world_size'] != world:
        raise SystemExit(f'{current}: distributed.world_size={c["distributed"]["world_size"]} but {nodes} x {gpus_per_node} GPUs give {world} (config {config_path.name})')
    if c['train']['stage'] == 'stage2' and c['train']['fsdp']['frozen_base_shard_size'] != gpus_per_node:
        raise SystemExit(f'{current}: train.fsdp.frozen_base_shard_size must equal the {gpus_per_node} GPUs on each node')
    dp = world // c['distributed']['sequence_parallel_size']
    if c['validation']['sample_count'] % dp:
        raise SystemExit(f'validation.sample_count must form complete logical-DP waves (multiple of {dp})')
    final = checkpoint_model_dir(c['runtime']['output_dir'], step=c['train']['max_steps'], width=6)
    command = [
        sys.executable, '-m', 'torch.distributed.run', f'--nnodes={nodes}', f'--nproc-per-node={gpus_per_node}',
        f'--node-rank={node_rank}', f'--master-addr={torchrun_master_addr}', f'--master-port={master_port}',
        f'--rdzv-id=sparkstreamer-h3-{current}', '--max-restarts=0',
        '-m', 'sparkstreamer', 'train', '--config', str(config_path),
    ]
    for value in overrides:
        command += ['--set', value]
    plans.append((current, config_path, c, final, command, None if reference else int(base['distributed']['world_size'])))
    produced[current] = final


def preflight(config_path, c, pending, command, rescaled_from=None):
    errors = []
    deferred = []
    base = Path(c['model']['checkpoint_path']).expanduser().resolve()
    for part in (c['model']['transformer_subfolder'], 'vae', 'audio_vae'):
        folder = base / part
        if not (folder / 'config.json').is_file() or not any(folder.glob('*.safetensors')):
            errors.append(f'Missing Diffusers component/config/weights: {folder}')
    for role, spec in c['checkpoint'].get('initialization', {}).items():
        path = Path(spec['path'])
        if path.is_file():
            path = path.parent
        if not (path / 'COMPLETE.json').is_file():
            if path in pending:
                deferred.append({'role': role, 'path': str(path), 'producer': pending[path]})
            else:
                errors.append(f'Missing complete {role} checkpoint: {path}')
            continue
        manifest = (path / 'checkpoint-manifest.json').is_file()
        if manifest:
            try:
                verified = verify_checkpoint(path)
                if verified.contract.family != 'minimax_h3' or verified.contract.stage != spec['stage']:
                    errors.append(f'Initialization family/stage differs for {role}: {path}')
            except (SparkARError, OSError, ValueError) as exc:
                errors.append(f'Invalid {role} checkpoint: {path}: {exc}')
        source = spec['weight_source']
        component = ('ema.pt' if source == 'ema' else 'adapter.pt') if manifest else ('adapter_model_ema.safetensors' if source == 'ema' else 'adapter_model.safetensors')
        for filename in (component,) if manifest else ('model.pt', component):
            weight = path / filename
            if not weight.is_file() or weight.stat().st_size == 0:
                errors.append(f'Missing or empty {role} {source} checkpoint component: {weight}')
    root = Path(c['data']['transport']['root']).expanduser().resolve()
    for key in ('encoder_contract_path', 'silence_latents_path'):
        if not Path(c['data'][key]).is_file():
            errors.append(f'Missing data.{key}: {c["data"][key]}')
    indexes = {}
    for key in ('train_index', 'test_index', 'raw_test_index'):
        if key not in c['data']:
            continue
        index = resolve_index_path(c['data'], key)
        if not index.is_file():
            errors.append(f'Missing {key}: {index}')
            continue
        try:
            rows = read_index(index)
        except (SparkARError, OSError, ValueError) as exc:
            errors.append(f'Invalid {key}: {exc}')
            continue
        indexes[key] = rows
        for shard in {row.shard for row in rows}:
            path = (root / shard).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                errors.append(f'Missing or out-of-root shard: {path}')
    if 'train_index' in indexes and 'test_index' in indexes:
        train_ids = {row.values.get('source_sample_id', row.sample_id) for row in indexes['train_index']}
        test_ids = {row.values.get('source_sample_id', row.sample_id) for row in indexes['test_index']}
        if train_ids & test_ids:
            errors.append('Training and validation source samples overlap')
        if len(test_ids) < c['validation']['sample_count']:
            errors.append('Too few distinct test sources for validation.sample_count')
    output = Path(c['runtime']['output_dir'])
    validation_output = Path(c['runtime']['validation_output_dir'])
    resumed = c['checkpoint'].get('resume_from')
    resume_step = 0
    if resumed:
        try:
            verified = verify_checkpoint(resumed)
            resume_step = verified.step
            if verified.contract.family != 'minimax_h3' or verified.contract.stage != c['train']['stage']:
                errors.append(f'Resume checkpoint family/stage differs: {resumed}')
        except (SparkARError, OSError, ValueError) as exc:
            errors.append(f'Invalid resume checkpoint: {resumed}: {exc}')
    for label, folder in (('Training', output), ('Validation', validation_output)):
        if folder.exists() and not folder.is_dir():
            errors.append(f'{label} output is not a directory: {folder}')
        elif not resumed and folder.exists() and any(folder.iterdir()):
            errors.append(f'{label} output already contains files; use --resume or a new --run-root: {folder}')
    save_steps = set(c['checkpoint'].get('save_steps', ()))
    every = c['checkpoint']['save_every_steps']
    if every:
        save_steps.update(range(every, c['train']['max_steps'] + 1, every))
    for step in sorted(save_steps):
        if resume_step < step <= c['train']['max_steps']:
            target = checkpoint_model_dir(output, step=step, width=6)
            if target.exists():
                errors.append(f'Future checkpoint target already exists: {target}')
    io_probe = 'not_run'
    if not errors:
        try:
            probe_training_output_dir(output)
            probe_training_output_dir(validation_output, require_create_only=True)
            io_probe = 'passed'
        except (SparkARError, OSError, ValueError) as exc:
            errors.append(str(exc))
            io_probe = 'failed'
    train = c['train']
    sp = c['distributed']['sequence_parallel_size']
    dp = world // sp
    steps = train['max_steps']
    updates = {'student': steps}
    if train['stage'] == 'stage2':
        updates = {'student': (steps - 1) // train['critic_updates_per_student'], 'critic': steps}
    batch = dp * train['micro_batch_size'] * train['gradient_accumulation_steps']
    train_count = len(indexes.get('train_index', ()))
    print(json.dumps({
        'config': str(config_path), 'environment': sys.prefix, 'python': sys.executable,
        'launch_phase': 'node', 'node_environment': node_environment,
        'expected_worker_world_size': world, 'master_addr': master_addr, 'master_port': master_port,
        'run_root': str(run_root), 'node_rank': node_rank, 'nodes': nodes, 'gpus_per_node': gpus_per_node,
        'batch_topology': {'world_size': world, 'sp_size': sp, 'dp_size': dp,
                           'micro_batch_size': train['micro_batch_size'],
                           'gradient_accumulation_steps': train['gradient_accumulation_steps'],
                           'global_batch_size': batch, 'config_global_batch_size': train.get('global_batch_size')},
        'max_steps': steps, 'optimizer_updates': updates,
        'effective_epochs': {role: count * batch / train_count if train_count else None for role, count in updates.items()},
        'optimizers': {role: train['critic_optimizer' if role == 'critic' else 'optimizer'] for role in updates},
        'ema': c['checkpoint']['ema'],
        'index_rows': {key: len(rows) for key, rows in indexes.items()},
        'validation_sample_count': c['validation']['sample_count'],
        'validation_waves': c['validation']['sample_count'] // dp,
        'validation_every': c['validation']['validate_every_steps'],
        'generate_audio': c['validation'].get('generate_audio'),
        'checkpoint_schedule': {'save_every_steps': every, 'save_steps': c['checkpoint'].get('save_steps', [])},
        'initialization': c['checkpoint'].get('initialization', {}), 'pending_upstream_checkpoints': deferred,
        'output_dir': str(output), 'validation_output_dir': str(validation_output),
        'final_checkpoint_dir': str(checkpoint_model_dir(output, step=steps, width=6)),
        'checkpoint_io_probe': io_probe, 'check_only': check,
        'launch_command': command, 'launch_command_shell': shlex.join(command),
        'warnings': [] if rescaled_from is None else [f'{nodes} x {gpus_per_node} GPUs is derived from {config_path.name} (same global batch, different gradient accumulation); the config was run on {rescaled_from} GPUs, so check memory and speed on this hardware'],
    }, indent=2), flush=True)
    return errors


errors = []
pending = {}
outputs = set()
for current, config_path, c, final, command, rescaled_from in plans:
    for key in ('output_dir', 'validation_output_dir'):
        path = Path(c['runtime'][key])
        if path in outputs:
            errors.append(f'{current}: stages must use distinct output directories: {path}')
        outputs.add(path)
    if stage == 'all-a' and current != CHAIN_A[-1]:
        steps = c['train']['max_steps']
        every = c['checkpoint']['save_every_steps']
        if steps not in c['checkpoint'].get('save_steps', []) and not (every and steps % every == 0):
            errors.append(f'{current}: final checkpoint required by next stage is not scheduled at step {steps}')
    print(f'[plan] stage={current} nodes={nodes} gpus_per_node={gpus_per_node} world_size={world} '
          f'sp={c["distributed"]["sequence_parallel_size"]} ga={c["train"]["gradient_accumulation_steps"]} '
          f'global_batch={c["train"].get("global_batch_size")} sample_count={c["validation"]["sample_count"]} '
          f'max_steps={c["train"]["max_steps"]} config={config_path}' + ('' if rescaled_from is None else f' (rescaled from {rescaled_from} GPUs)'), flush=True)
    errors += [f'{current}: {error}' for error in preflight(config_path, c, pending, command, rescaled_from)]
    pending[final] = current
if errors:
    raise SystemExit('Preflight blocked; no training was started:\n- ' + '\n- '.join(errors))
if check:
    print('Preflight passed; no training was started.' + ('' if nodes == 1 else
          f' Run this same command once on each of the {nodes} nodes ({gpus_per_node} GPUs each), with its own node rank.'), flush=True)
    raise SystemExit(0)
import torch
if torch.cuda.device_count() != gpus_per_node:
    raise SystemExit(f'Expected {gpus_per_node} visible GPUs on this node, got {torch.cuda.device_count()}')
child = None
stopping_signal = None


def forward_signal(signum, _frame):
    global stopping_signal
    stopping_signal = signum
    if child is not None:
        child.send_signal(signum)


for signum in (signal.SIGINT, signal.SIGTERM):
    signal.signal(signum, forward_signal)
for index, (current, config_path, c, final, command, rescaled_from) in enumerate(plans):
    if index:
        errors = preflight(config_path, c, {}, command, rescaled_from)
        if errors:
            raise SystemExit(f'{current} preflight blocked:\n- ' + '\n- '.join(errors))
    if stopping_signal is not None:
        raise SystemExit(128 + stopping_signal)
    child = subprocess.Popen(command, stdin=subprocess.DEVNULL)
    if stopping_signal is not None:
        child.send_signal(stopping_signal)
    returncode = child.wait()
    child = None
    if stopping_signal is not None:
        raise SystemExit(128 + stopping_signal)
    if returncode:
        raise SystemExit(returncode if returncode > 0 else 128 - returncode)
PY
