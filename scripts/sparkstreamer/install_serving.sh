#!/usr/bin/env bash
# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0
# Install the SparkStreamer serving environment into the active virtualenv:
# vLLM 0.31.0, vLLM-Omni pinned at 639abb2a9 plus patches/vllm-omni-639abb2a9.patch,
# and this repository (which registers the vLLM-Omni plugin).
#
#   VLLM_OMNI_SRC=/path/to/vllm-omni   use an existing checkout of 639abb2a9 (no clone)
set -euo pipefail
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

if [[ ! -d "$SRC" ]]; then
    git clone https://github.com/vllm-project/vllm-omni.git "$SRC"
    git -C "$SRC" checkout -q "$VLLM_OMNI_COMMIT"
fi
if git -C "$SRC" apply --reverse --check "$PATCH" 2>/dev/null; then
    echo "[install_serving] patch already applied in $SRC"
else
    git -C "$SRC" apply "$PATCH"
fi
"${PIP[@]}" install "${VLLM_ARGS[@]}"
"${PIP[@]}" install -e "$SRC"
"${PIP[@]}" install -e "$REPO_ROOT"
