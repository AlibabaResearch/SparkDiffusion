#!/usr/bin/env bash
# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0
# Install the SparkStreamer serving environment into the active virtualenv:
# vLLM 0.31.0, vLLM-Omni pinned at 639abb2a9 plus patches/vllm-omni-639abb2a9.patch,
# and this repository (which registers the vLLM-Omni plugin).
#
#   VLLM_OMNI_SRC=/path/to/vllm-omni   use an existing checkout of 639abb2a9 (no clone)
#   --rocm   use the ROCm torch and vLLM from vllm/vllm-openai-rocm:v0.31.0
set -euo pipefail
rocm=0
case "${1:-}" in
    -h|--help) sed -n '4,9p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    --rocm) rocm=1 ;;
    "") ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
esac
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VLLM_OMNI_COMMIT=639abb2a9fca94f2f2e0be4df184d3f161e46080
PATCH="$REPO_ROOT/patches/vllm-omni-639abb2a9.patch"
SRC="${VLLM_OMNI_SRC:-$REPO_ROOT/third_party/vllm-omni}"
PIP=(python -m pip)
VLLM_ARGS=(vllm==0.31.0 --extra-index-url https://wheels.vllm.ai/db9527a46873454610df6dbedf79a36d6bf1a7f6)
if command -v uv >/dev/null; then
    PIP=(uv pip)
    VLLM_ARGS+=(--torch-backend=auto)
fi
if (( rocm )); then
    python - <<'PY'
from importlib.metadata import version
from packaging.version import Version
import torch
if not torch.version.hip or Version(version("vllm")).base_version != "0.31.0":
    raise SystemExit("--rocm requires ROCm PyTorch and vLLM 0.31.0 (vllm/vllm-openai-rocm:v0.31.0)")
PY
fi

if [[ ! -d "$SRC" ]]; then
    git clone https://github.com/vllm-project/vllm-omni.git "$SRC"
    git -C "$SRC" checkout -q "$VLLM_OMNI_COMMIT"
fi
head="$(git -C "$SRC" rev-parse HEAD)"
if [[ "$head" != "$VLLM_OMNI_COMMIT" ]]; then
    echo "[install_serving] $SRC is at $head; check out $VLLM_OMNI_COMMIT first" >&2
    exit 1
fi
# The additional ROCm patch changes context adjacent to a common hunk.
if git -C "$SRC" apply --reverse -C0 --check "$PATCH" 2>/dev/null; then
    echo "[install_serving] patch already applied in $SRC"
else
    git -C "$SRC" apply "$PATCH"
fi
if (( rocm )); then
    rocm_patch="$REPO_ROOT/patches/vllm-omni-639abb2a9-rocm.patch"
    if ! git -C "$SRC" apply --reverse --check "$rocm_patch" 2>/dev/null; then
        git -C "$SRC" apply "$rocm_patch"
    fi
    # Keep the image's matching ROCm binaries throughout dependency resolution.
    constraints=$(mktemp)
    trap 'rm -f "$constraints"' EXIT
    python - <<'PY' >"$constraints"
from importlib.metadata import version
for package in ("torch", "torchvision", "torchaudio", "triton", "vllm"):
    print(f"{package}=={version(package)}")
PY
    python -m pip install -c "$constraints" 'transformers==5.14.0' 'diffusers==0.40.0' \
        'accelerate==1.12.0' 'cache-dit==1.5.0' 'kernels==0.16.1' av soundfile \
        'imageio[ffmpeg]' gguf janus prettytable aenum omegaconf torchsde x-transformers
    VLLM_OMNI_TARGET_DEVICE=rocm python -m pip install --no-deps -e "$SRC" -e "$REPO_ROOT"
    exit
fi
"${PIP[@]}" install "${VLLM_ARGS[@]}"
"${PIP[@]}" install -e "$SRC"
"${PIP[@]}" install -e "$REPO_ROOT"
