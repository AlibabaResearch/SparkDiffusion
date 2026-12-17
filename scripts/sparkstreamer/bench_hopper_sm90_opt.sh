#!/usr/bin/env bash
# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0
# Optimization benchmark for four Hopper GPUs:
#   1. Hopper FP8 GEMM microbenchmark (cached per-channel weight + fused per-token quant)
#   2. Four-GPU 20s (481f / 29 chunks) & 30s (719f / 44 chunks) E2E comparison
#      (baseline vs TMA b64 vs TMA b64 + WS)
#
# Supports either a pre-merged MXFP8 transformer (MERGED=...) or an unmerged
# LoRA adapter checkpoint (CHECKPOINT=...; auto-enables SPARKSTREAMER_QAT_PACK=kernels).
#
# Usage (from repo root on a host with four Hopper GPUs):
#   BUNDLE=/path/to/models \
#   MERGED=/path/to/merged_mxfp8_ckpt \   # OR CHECKPOINT=/path/to/checkpoint_model_N
#   PLAN=/path/to/plan.json \
#   CASES=/path/to/cases \
#   OUT_ROOT=/tmp/bench_hopper_sm90 \
#   bash scripts/sparkstreamer/bench_hopper_sm90_opt.sh [gemm|20s|30s|all]
set -euo pipefail
# Pre-rename SPARKSTREAM_* names are still accepted; a SPARKSTREAMER_* name that is set wins.
for _old in $(compgen -e | grep '^SPARKSTREAM_' || true); do
    _new="SPARKSTREAMER_${_old#SPARKSTREAM_}"
    [[ -n "${!_new+x}" ]] || export "$_new=${!_old}"
done

MODE="${1:-20s}"
BUNDLE="${BUNDLE:?set BUNDLE to converted MiniMax-H3 Diffusers base dir}"
MERGED="${MERGED:-}"
CHECKPOINT="${CHECKPOINT:-}"
PLAN="${PLAN:?set PLAN to plan.json}"
CASES="${CASES:?set CASES to prepared cases dir}"
OUT_ROOT="${OUT_ROOT:-/tmp/bench_hopper_sm90}"
PYTHON="${PYTHON:-python3}"

if [[ -z "${MERGED}" && -z "${CHECKPOINT}" ]]; then
  echo "ERROR: set either MERGED=/path/to/merged_ckpt or CHECKPOINT=/path/to/checkpoint_model_N" >&2
  exit 2
fi

COMMON_ENV=(
  SPARKSTREAMER_ALLOW_TP=1
  SPARKSTREAMER_FAST=1
  SPARKSTREAMER_FUSE_ROPE_PROPE=1
  SPARKSTREAMER_VIDEO_VAE_DTYPE=float16
  SPARKSTREAMER_VAE_TILING=1
  SPARKSTREAMER_VAE_TILES=1
  SPARKSTREAMER_TOOL_CHUNK_TIME=1
)

WEIGHT_ARGS=()
if [[ -n "${MERGED}" ]]; then
  WEIGHT_ARGS=(--merged "${MERGED}")
else
  # Adapter path: SPARKSTREAMER_QAT_PACK=kernels + --quant auto mounts packed kernels
  # automatically (do NOT pass --quantization qat with --checkpoint).
  COMMON_ENV+=(SPARKSTREAMER_QAT_PACK=kernels)
  WEIGHT_ARGS=(--checkpoint "${CHECKPOINT}" --weights "${WEIGHTS:-live}" --quant "${QUANT:-auto}")
fi

run_case() {
  local tag="$1"
  local frames="$2"
  local bsa_tma="$3"
  local bsa_ws="$4"
  local out_dir="${OUT_ROOT}/${tag}"
  mkdir -p "${out_dir}"
  echo "=== [${tag}] frames=${frames} TMA=${bsa_tma} WS=${bsa_ws} -> ${out_dir} ==="
  env "${COMMON_ENV[@]}" SPARKSTREAMER_BSA_TMA="${bsa_tma}" SPARKSTREAMER_BSA_WS="${bsa_ws}" \
    torchrun --standalone --nproc-per-node=4 scripts/sparkstreamer/vllm_infer.py \
      --bundle "${BUNDLE}" \
      "${WEIGHT_ARGS[@]}" \
      --plan "${PLAN}" \
      --cases "${CASES}" \
      --frames "${frames}" \
      --tp 4 --sp 1 \
      --opt on \
      --save-latents \
      --output-dir "${out_dir}"
}

case "${MODE}" in
  gemm)
    "${PYTHON}" scripts/sparkstreamer/check_qat_backend.py --verify
    ;;
  20s)
    run_case "20s_481f_sm90_opt" 481 0 0
    run_case "20s_481f_sm90_tma" 481 1 0
    run_case "20s_481f_sm90_tma_ws" 481 1 1
    ;;
  30s)
    run_case "30s_719f_sm90_tma" 719 1 0
    ;;
  all)
    bash "$0" gemm
    bash "$0" 20s
    bash "$0" 30s
    ;;
  *)
    echo "Usage: $0 [gemm|20s|30s|all]" >&2
    exit 2
    ;;
esac
