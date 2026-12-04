#!/usr/bin/env bash
# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0
# 4xRTX 5090 20s (481 frames / 29 chunks) Two-Phase VAE Offload benchmark & parity check
#
# Supports either a pre-merged MXFP8 transformer (MERGED=...) or an unmerged
# LoRA adapter checkpoint (CHECKPOINT=...; auto-enables SPARKSTREAMER_QAT_PACK=kernels).
#
# Usage (from repo root on a 4xRTX 5090 host):
#   BUNDLE=/path/to/models \
#   MERGED=/path/to/merged_mxfp8_ckpt \   # OR CHECKPOINT=/path/to/checkpoint_model_N
#   PLAN=/path/to/plan.json \
#   CASES=/path/to/cases \
#   OUT_ROOT=/tmp/bench_5090_two_phase \
#   bash scripts/sparkstreamer/bench_5090_two_phase_20s.sh [20s|parity|all]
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
OUT_ROOT="${OUT_ROOT:-/tmp/bench_5090_two_phase}"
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
  SPARKSTREAMER_VAE_TILES_ASYNC=0
  SPARKSTREAMER_TOOL_CHUNK_TIME=1
)

WEIGHT_ARGS=()
if [[ -n "${MERGED}" ]]; then
  WEIGHT_ARGS=(--merged "${MERGED}")
else
  COMMON_ENV+=(SPARKSTREAMER_QAT_PACK=kernels)
  WEIGHT_ARGS=(--checkpoint "${CHECKPOINT}" --weights "${WEIGHTS:-live}" --quant "${QUANT:-auto}")
fi

run_case() {
  local tag="$1"
  local frames="$2"
  local two_phase="$3"
  local out_dir="${OUT_ROOT}/${tag}"
  mkdir -p "${out_dir}"
  echo "=== [${tag}] frames=${frames} two_phase=${two_phase} -> ${out_dir} ==="
  env "${COMMON_ENV[@]}" SPARKSTREAMER_VAE_TWO_PHASE="${two_phase}" \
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
  20s)
    run_case "20s_481f_two_phase" 481 1
    ;;
  parity)
    run_case "10c_158f_resident" 158 0
    run_case "10c_158f_two_phase" 158 1
    "${PYTHON}" - "${OUT_ROOT}/10c_158f_resident" "${OUT_ROOT}/10c_158f_two_phase" <<'PY'
import sys
from pathlib import Path
import numpy as np
import imageio.v2 as imageio
from safetensors.torch import load_file

res_dir, tp_dir = Path(sys.argv[1]), Path(sys.argv[2])
for lat_res in sorted(res_dir.glob("*.latents.safetensors")):
    key = lat_res.name.removesuffix(".latents.safetensors")
    lat_tp = tp_dir / lat_res.name
    a, b = load_file(str(lat_res)), load_file(str(lat_tp))
    for k in ("generated_latents", "generated_audio_latents"):
        if k in a and k in b:
            diff = (a[k] - b[k]).abs().max().item()
            print(f"[parity] {key} {k}: max_abs_diff={diff}")
            assert diff == 0.0, f"{key} {k} mismatch: {diff}"
    r_mp4 = list(imageio.imiter(str(res_dir / f"{key}.mp4")))
    t_mp4 = list(imageio.imiter(str(tp_dir / f"{key}.mp4")))
    assert len(r_mp4) == len(t_mp4), f"frame count mismatch: {len(r_mp4)} vs {len(t_mp4)}"
    max_px = max(int(np.abs(x.astype(np.int16) - y.astype(np.int16)).max()) for x, y in zip(r_mp4, t_mp4))
    print(f"[parity] {key} mp4 ({len(r_mp4)} frames): max_pixel_diff={max_px}")
    assert max_px == 0, f"{key} pixel mismatch: {max_px}"
print("[parity] PASS: bit-exact latents and decoded frames.")
PY
    ;;
  all)
    bash "$0" parity
    bash "$0" 20s
    ;;
  *)
    echo "Usage: $0 [20s|parity|all]" >&2
    exit 2
    ;;
esac
