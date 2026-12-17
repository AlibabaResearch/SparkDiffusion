#!/usr/bin/env bash
# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0
# Inference of AV-curriculum checkpoints (stages 2, 3, 4, 5 = QAT, 6 = SGF+, 7 = SGF+ with mixed-length rollouts, the
# released model) behind one set of switches.
# Switches are environment variables or KEY=VALUE arguments; their list, defaults and rules are in
# sparkstreamer/backends/minimax_h3/infer_settings.py.
#
#   bash scripts/sparkstreamer/h3_infer.sh STAGE=5 RUN_ROOT=/path/to/run-a QUANT=both HISTORY="gt self" DRY_RUN=1
#   bash scripts/sparkstreamer/h3_infer.sh STAGE=3 RUN_ROOT=/path/to/run-a CKPT="206 412" STEPS=8
#   bash scripts/sparkstreamer/h3_infer.sh STAGE=6 RUN_ROOT=/path/to/run-a FRAMES=source TEST_PLAN=plan.json TEST_SET_ROOT=/path/to/test-set
#
# Python: $PYTHON, else $SPARKSTREAMER_TRAIN_ENV/bin/python (the training env), else python on PATH;
# torchrun is taken from the same directory unless TORCHRUN is set.
set -euo pipefail
# Pre-rename SPARKSTREAM_* names are still accepted; a SPARKSTREAMER_* name that is set wins.
for _old in $(compgen -e | grep '^SPARKSTREAM_' || true); do
    _new="SPARKSTREAMER_${_old#SPARKSTREAM_}"
    [[ -n "${!_new+x}" ]] || export "$_new=${!_old}"
done
NATIVE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${PYTHON:-}"
if [[ -z "$PY" && -n "${SPARKSTREAMER_TRAIN_ENV:-}" ]]; then
    PY="$SPARKSTREAMER_TRAIN_ENV/bin/python"
fi
PY="${PY:-python}"
if ! command -v "$PY" >/dev/null 2>&1; then
    printf 'h3_infer.sh: no python at %s (set PYTHON or SPARKSTREAMER_TRAIN_ENV)\n' "$PY" >&2
    exit 2
fi
if [[ -z "${TORCHRUN:-}" ]]; then
    candidate="$(dirname "$(command -v "$PY")")/torchrun"
    [[ -x "$candidate" ]] && export TORCHRUN="$candidate"
fi
unset PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$NATIVE_DIR"
cd "$NATIVE_DIR"
exec "$PY" -m sparkstreamer.backends.minimax_h3.infer_settings "$@"
