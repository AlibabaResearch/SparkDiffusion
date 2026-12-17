---
name: sparkstreamer
description: Install, train, run inference, and serve SparkStreamer (33B chunk-causal AR audio-video MiniMax-H3) end-to-end. Use when setting up environments, running the 7-stage AV training curriculum, sampling checkpoints, or deploying on 1x/4x RTX 5090 or 4x Hopper GPUs with vLLM-Omni.
---

# SparkStreamer Quickstart

All commands run from the repository root. Keep weights, datasets, and outputs outside the source tree.

## 1. Setup

Two separate environments (never mix):

- **Trainer** (`requirements-sparkstreamer.txt`, torch 2.13 + diffusers 0.40 + FlashAttention):
  ```bash
  # On CUDA 12.x hosts, pin cu126 so torch matches host nvcc when building flash-attn:
  # SPARKSTREAMER_TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126
  bash scripts/sparkstreamer/setup_train_env.sh --install
  bash scripts/sparkstreamer/setup_train_env.sh --gpu-check
  ```
- **Serving** (vLLM 0.31 + vLLM-Omni `639abb2a9` + plugin):
  ```bash
  python -m venv /path/to/venv-serving && source /path/to/venv-serving/bin/activate
  bash scripts/sparkstreamer/install_serving.sh
  python -c "import sparkstreamer.serving as s; s.register(); print('PLUGIN_OK')"
  python scripts/sparkstreamer/check_qat_backend.py --verify
  ```
  If `import vllm` reports missing `libcudart.so.13` on a CUDA 12 host, prepend the venv's `site-packages/nvidia/cu13/lib` to `LD_LIBRARY_PATH`.

## 2. Training (7-Stage AV Curriculum)

Configs live in `sparkstreamer/configs/`, one per stage (`sparkstreamer/configs/<stage>.yaml`; stage 1 written for 24 GPUs, stages 2-7 for 32). Any other `--nodes N [--gpus-per-node 4|8]` keeps the global batch and recomputes gradient accumulation (see `docs/training.md#custom-gpu-counts`):

| Stage | Name | Starts from |
|---|---|---|
| 1 | `stage0p5-av` | H3 base |
| 2 | `causal-multi-dense-fm` | stage 1 EMA |
| 3 | `causal-multi-rola-d2-fm` | stage 2 live |
| 4 | `causal-few-rola-d2-cd` | stage 3 live |
| 5 | `causal-few-rola-d2-dmd-cd` (SGF + DMD + MXFP8 QAT) | stage 4 live |
| 6 | `causal-few-rola-d2-dmd-cd-sgfplus` (SGF+ + QAT) | stage 5 live |
| 7 | `causal-few-rola-d2-dmd-cd-sgfplus-extrap` (mixed-length, **released model**) | stage 6 live |

```bash
# Always dry-run preflight first
bash scripts/sparkstreamer/launch_av_training.sh all-a --run-root /path/to/run --check --nodes 4

# Launch stages 2-7 (or pass a single stage name)
bash scripts/sparkstreamer/launch_av_training.sh all-a --run-root /path/to/run --nodes 4
```

- Direct `torchrun` without the launcher: export `SPARKSTREAMER_RUN_ROOT` and `SPARKSTREAMER_VALIDATION_ROOT` first; when reducing `distributed.world_size`, also pass `--set train.gradient_accumulation_steps=<global/(world/SP)/micro>`.
- `SPARKSTREAMER_VALIDATION_ROOT` (`runtime.validation_output_dir`) must be on a node-local filesystem supporting hard links and `renameat2(RENAME_NOREPLACE)` (e.g., `/tmp/...`), not a shared/network filesystem.

## 3. Native & Unified Inference (`h3_infer.sh`)

```bash
# Dry-run first to inspect resolved paths and commands
bash scripts/sparkstreamer/h3_infer.sh STAGE=7 RUN_ROOT=/path/to/run DRY_RUN=1

# Source-length long video (stages 5-7, self history)
bash scripts/sparkstreamer/h3_infer.sh STAGE=7 RUN_ROOT=/path/to/run \
  FRAMES=source TEST_PLAN=/path/to/plan.json TEST_SET_ROOT=/path/to/data
```

Key switches: `CKPT=last|all|"206 412"`, `WEIGHTS="live ema"`, `QUANT=auto|on|off|both`, `BACKEND=native|vllm`.

## 4. Fast Serving on vLLM-Omni (4 Hardware Profiles)

Required paths: `BUNDLE` (the converted MiniMax-H3 base from `convert_h3_training_weights.py`, or a models dir holding `SolarWM-h3-33B-base/`), `PLAN` (case JSON), `CASES` (pre-encoded conditions), and either `MERGED` (packed MXFP8 dir → `--merged "$MERGED"`) or `CHECKPOINT` (LoRA adapter dir, e.g. the released `SparkStreamer-H3-33B-158F-4Step-FP8/` → add `SPARKSTREAMER_QAT_PACK=kernels` and pass `--checkpoint "$CHECKPOINT" --weights live --quant auto`; do **not** pass `--quantization qat`).

```bash
<switches> torchrun --standalone --nproc-per-node=<N> scripts/sparkstreamer/vllm_infer.py \
  --bundle "$BUNDLE" --merged "$MERGED" \
  --plan "$PLAN" --cases "$CASES" \
  --frames <F> --tp <N> --sp 1 --opt <on|off> --output-dir /path/to/out
```

| Profile | Hardware & Length | Switches | Args |
|---|---|---|---|
| **A** | 1×RTX 5090 (32 GiB), 158 f; `MERGED` = the released `merged/` | `SPARKSTREAMER_SINGLE_CARD=1 SPARKSTREAMER_VIDEO_VAE_DTYPE=float16 SPARKSTREAMER_VAE_TILING=1` (126.7 s E2E, 29.1 GiB) | `N=1 --frames 158 --opt off` |
| **B** | 4×RTX 5090, 158 f (6.6 s) | `SPARKSTREAMER_ALLOW_TP=1 SPARKSTREAMER_VIDEO_VAE_DTYPE=float16 SPARKSTREAMER_VAE_TILING=1 SPARKSTREAMER_VAE_TILES=1 SPARKSTREAMER_VAE_TILES_ASYNC=0 SPARKSTREAMER_VAE_TWO_PHASE=0` (30.65 s E2E, 31.35 GiB) | `N=4 --frames 158 --opt on` |
| **C** | 4×RTX 5090, 481 f (20 s) | Profile B (resident GPU KV + serial Tile VAE, 96.62 s E2E, 31.06 GiB); add `SPARKSTREAMER_VAE_TWO_PHASE=1` if VRAM is tighter | `N=4 --frames 481 --opt on` |
| **D** | 4× H800 GPUs, 481 / 719 f | `SPARKSTREAMER_ALLOW_TP=1 SPARKSTREAMER_FAST=1 SPARKSTREAMER_FUSE_ROPE_PROPE=1 SPARKSTREAMER_BSA_TMA=1 SPARKSTREAMER_AV_WINDOW_CACHE=auto SPARKSTREAMER_VIDEO_VAE_DTYPE=float16 SPARKSTREAMER_VAE_TILING=1 SPARKSTREAMER_VAE_TILES=1` (measured on one four-GPU system: 33.0 s DiT / 14.6 fps / 22.0× vs. native H3, 62.8 GiB; `fp8` GEMM, single-pass FP8 quant, `window_kv`/`kv_lr_frozen`, AdaLN plan cache, and 3-stage TMA are automatic under `--opt on`) | `N=4 --frames 481 --opt on` |

Four-GPU Hopper launch for the 20 s DiT benchmark (copy-paste; add `--output-type latent` for DiT-only timing, drop `SPARKSTREAMER_QAT_PACK=kernels` and use `--merged "$MERGED"` for pre-merged weights):

```bash
SPARKSTREAMER_ALLOW_TP=1 SPARKSTREAMER_FAST=1 SPARKSTREAMER_FUSE_ROPE_PROPE=1 \
SPARKSTREAMER_BSA_TMA=1 SPARKSTREAMER_AV_WINDOW_CACHE=auto SPARKSTREAMER_QAT_PACK=kernels \
torchrun --standalone --nproc-per-node=4 scripts/sparkstreamer/vllm_infer.py \
  --bundle "$BUNDLE" --checkpoint "$CHECKPOINT" --weights live --quant auto \
  --plan "$PLAN" --cases "$CASES" --frames 481 --tp 4 --sp 1 --provider triton \
  --opt on --output-type latent --output-dir /path/to/out
```

Benchmark wrappers (accept `MERGED=` or `CHECKPOINT=`):
- 4×RTX 5090 20 s + parity: `bash scripts/sparkstreamer/bench_5090_two_phase_20s.sh all`
- 4× Hopper GPUs, 20 s / 30 s: `bash scripts/sparkstreamer/bench_hopper_sm90_opt.sh all`

Guardrails:
- **Never set `SPARKSTREAMER_ADALN_PRECOMPUTE=0`** (costs ~6 s on 481 f) or `NCCL_SHM_DISABLE=1` on a single host.
- **Never set `SPARKSTREAMER_BSA_TMA=1` on non-Hopper GPUs**.
- `vllm_infer.py` auto-registers the plugin (works with `PYTHONPATH`-only) and auto-syncs env flags even if a wrapper imports serving modules early.
- **Always verify `<key>.json` after a timed run**: confirm `rola_provider == "triton"` and `opt_active == {"fast": true, "fuse_rope_prope": true, "bsa_tma": true, "bsa_ws": false}` (on Hopper GPUs).
