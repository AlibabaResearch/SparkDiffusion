#!/usr/bin/env bash
# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
# Pre-rename SPARKSTREAM_* names are still accepted; a SPARKSTREAMER_* name that is set wins.
for _old in $(compgen -e | grep '^SPARKSTREAM_' || true); do
    _new="SPARKSTREAMER_${_old#SPARKSTREAM_}"
    [[ -n "${!_new+x}" ]] || export "$_new=${!_old}"
done

ENV_ROOT="${SPARKSTREAMER_ENV_ROOT:-$HOME/sparkstreamer-env}"  # Conda root, caches and lock
CONDA_ROOT="${SPARKSTREAMER_CONDA_ROOT:-${ENV_ROOT}/miniconda3}"
ENV_DIR="${SPARKSTREAMER_TRAIN_ENV:-${CONDA_ROOT}/envs/${SPARKSTREAMER_ENV_NAME:-sparkstreamer_h3_av_train}}"
CODE_ROOT="${SPARKSTREAMER_CODE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
ENV_PYTHON="${ENV_DIR}/bin/python"
REQ_FILE="${CODE_ROOT}/requirements-sparkstreamer.txt"
unset PYTHONHOME
export PYTHONNOUSERSITE=1
export PYTHONPATH="$CODE_ROOT"

log() { printf '[setup_train_env] %s\n' "$*"; }
die() { log "ERROR: $*" >&2; exit 1; }

mode="${1:---check}"
case "$mode" in
    --check|--gpu-check|--install) ;;
    --help|-h)
        printf '%s\n' \
            'Usage: bash scripts/sparkstreamer/setup_train_env.sh [--check|--gpu-check|--install]' \
            'Default: check the environment without installing anything.' \
            '--install: prepare it once (on one node of a shared filesystem for multi-node runs) before launching.' \
            '--gpu-check: also run a small CUDA FlashAttention forward/backward.' \
            'Paths: SPARKSTREAMER_ENV_ROOT (default ~/sparkstreamer-env), SPARKSTREAMER_CONDA_ROOT, SPARKSTREAMER_TRAIN_ENV,' \
            'SPARKSTREAMER_CODE_ROOT. launch_av_training.sh finds this environment with the same variables.' \
            'Optional: SPARKSTREAMER_TORCH_INDEX_URL (e.g. https://download.pytorch.org/whl/cu126 to match host nvcc).'
        exit 0 ;;
    *) die "Unknown option: $mode" ;;
esac
[[ $# -le 1 ]] || die 'Expected at most one option'

if [[ "$mode" == --install ]]; then
    [[ -f "$REQ_FILE" && -d "$CODE_ROOT/sparkstreamer" ]] || die "Source/requirements missing: $CODE_ROOT"
    mkdir -p "$ENV_ROOT/cache/pip" "$ENV_ROOT/cache/conda-pkgs" "$ENV_ROOT/installers"
    mkdir "$ENV_ROOT/.install-lock" 2>/dev/null || die "Another installation is active: $ENV_ROOT/.install-lock"
    trap 'rmdir "$ENV_ROOT/.install-lock"' EXIT
    # Some shared filesystems cannot host the Unix sockets used by Conda's extraction workers.
    export TMPDIR=/tmp
    export CONDA_PKGS_DIRS="$ENV_ROOT/cache/conda-pkgs"
    export PIP_CACHE_DIR="$ENV_ROOT/cache/pip"
    if [[ ! -x "$CONDA_ROOT/bin/conda" ]]; then
        [[ ! -e "$CONDA_ROOT" ]] || die "Incomplete Conda installation at $CONDA_ROOT; inspect it before retrying"
        [[ "$(uname -m)" == x86_64 ]] || die 'This installer requires Linux x86_64'
        installer="$ENV_ROOT/installers/miniconda.sh"
        curl --fail --silent --show-error --location \
            https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh --output "$installer"
        bash "$installer" -b -p "$CONDA_ROOT"
    fi
    if [[ ! -x "$ENV_PYTHON" ]]; then
        "$CONDA_ROOT/bin/conda" create --yes --prefix "$ENV_DIR" \
            --override-channels --channel conda-forge python=3.10 pip
    fi
    export PATH="$ENV_DIR/bin:$CONDA_ROOT/bin:$PATH"
    "$ENV_PYTHON" -m pip install --upgrade 'setuptools>=77' wheel packaging ninja
    if [[ -n "${SPARKSTREAMER_TORCH_INDEX_URL:-}" ]]; then
        torch_pkgs=()
        while IFS= read -r line; do
            line="${line%$'\r'}"
            [[ "$line" =~ ^torch(vision)?== ]] && torch_pkgs+=("$line")
        done < "$REQ_FILE"
        if [[ ${#torch_pkgs[@]} -gt 0 ]]; then
            "$ENV_PYTHON" -m pip install --find-links "$ENV_ROOT/cache/wheels" \
                --index-url "$SPARKSTREAMER_TORCH_INDEX_URL" "${torch_pkgs[@]}"
        fi
    fi
    "$ENV_PYTHON" -m pip install --find-links "$ENV_ROOT/cache/wheels" -r "$REQ_FILE"
    "$ENV_PYTHON" - <<'PY' || exit 1
import os, re, shutil, subprocess, sys, torch

torch_cuda = torch.version.cuda
nvcc = None
cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
if cuda_home:
    cand = os.path.join(cuda_home, "bin", "nvcc")
    if os.path.isfile(cand):
        nvcc = cand
if nvcc is None:
    nvcc = shutil.which("nvcc")
if not nvcc:
    sys.exit("[setup_train_env] ERROR: nvcc not found (set CUDA_HOME or add nvcc to PATH) before building flash-attn.")
out = subprocess.check_output([nvcc, "--version"], text=True, stderr=subprocess.STDOUT)
match = re.search(r"release\s+(\d+\.\d+)", out)
nvcc_cuda = match.group(1) if match else None
if torch_cuda and nvcc_cuda and torch_cuda.split(".")[0] != nvcc_cuda.split(".")[0]:
    sys.exit(
        f"[setup_train_env] ERROR: CUDA major version mismatch before building flash-attn: "
        f"torch {torch.__version__} uses CUDA {torch_cuda}, but {nvcc} is CUDA {nvcc_cuda}. "
        f"Re-run with SPARKSTREAMER_TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 "
        f"(or set CUDA_HOME to a CUDA {torch_cuda.split('.')[0]}.x toolkit)."
    )
PY
    FLASH_ATTENTION_SKIP_CUDA_BUILD=FALSE MAX_JOBS="${MAX_JOBS:-8}" \
        "$ENV_PYTHON" -m pip install --no-build-isolation 'flash-attn==2.8.3.post1'
    "$ENV_PYTHON" -m pip install --no-deps -e "$CODE_ROOT"
fi

[[ -x "$ENV_PYTHON" ]] || die "Python missing: $ENV_PYTHON. Run --install once on a preparation node, not on every node."
"$ENV_PYTHON" -m pip check
"$ENV_PYTHON" - "$mode" <<'PY'
import sys
import torch
import torchvision
import diffusers
import transformers
import peft
import flash_attn
import safetensors
import yaml
import einops
import imageio_ffmpeg
import decord
import sparkstreamer
from sparkstreamer.backends.minimax_h3.model import SparkARH3Transformer3DModel
from sparkstreamer.config import load_config

print(f'Environment: {sys.prefix}')
print(f'Python {sys.version.split()[0]} | torch {torch.__version__} | CUDA {torch.version.cuda}')
print(f'diffusers {diffusers.__version__} | transformers {transformers.__version__}')
print(f'peft {peft.__version__} | flash_attn {flash_attn.__version__}')
print(f'ffmpeg: {imageio_ffmpeg.get_ffmpeg_exe()}')
if sys.argv[1] == '--gpu-check':
    from flash_attn import flash_attn_func

    q, k, v = [torch.randn(1, 64, 2, 128, device='cuda', dtype=torch.bfloat16,
                          requires_grad=True) for _ in range(3)]
    out = flash_attn_func(q, k, v)
    out.float().square().mean().backward()
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in (q, k, v))
    props = torch.cuda.get_device_properties(0)
    device_label = 'Hopper' if not torch.version.hip and props.major == 9 else props.name
    print(f'FlashAttention BF16 forward/backward OK: {device_label}')
print('All imports OK')
PY
if [[ "$mode" == --install ]]; then
    "$ENV_PYTHON" -m pip freeze > "$ENV_ROOT/requirements-installed.txt"
fi
log "Environment OK. SPARKSTREAMER_CONDA_ROOT=$CONDA_ROOT SPARKSTREAMER_TRAIN_ENV=$ENV_DIR"
