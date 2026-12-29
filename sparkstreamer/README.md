<h1 align="center">SparkStreamer</h1>

<h3 align="center">From a 33B offline generator to streaming audio-visual generation on consumer GPUs, part of <a href="../README.md">SparkDiffusion</a></h3>

<p align="center">
  <a href="README.md">English</a> | <a href="README_zh.md">简体中文</a>
</p>

---

## News

- **2026-12-29** SparkStreamer now supports [StepRelay](https://github.com/MelonGroup-MM/StepRelay) for native multi-GPU inference. This experimental schedule overlaps denoising across adjacent audio-video chunks and is off by default. [Paper](https://arxiv.org/abs/2612.41961) · [Setup](../docs/inference.md#steprelay)
- **2026-12-05**: ComfyUI nodes for SparkStreamer:
  [ComfyUI-SparkStreamer](https://github.com/AndreiB180/ComfyUI-SparkStreamer), also on the
  [Comfy Registry](https://registry.comfy.org/nodes/sparkstreamer) for ComfyUI-Manager. They run the
  inference below with the released weights.
- **2026-12-04**: SparkStreamer is released as part of SparkDiffusion: training
  code for the seven-stage AV curriculum and the vLLM-Omni serving plugin.
  Paper: [arXiv:2612.04263](https://arxiv.org/abs/2612.04263); weights:
  [alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8](https://huggingface.co/alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8)
  (see [Model Weights](#model-weights)).

## Overview

SparkStreamer generates long audio-video clips **chunk by chunk**. Each chunk
attends to the history and to itself, never to a later chunk, so generation
and VAE decode stream while the request runs. A session is conditioned on a
text prompt, a first frame and a camera trajectory.

- **Backbone**: MiniMax-H3 (33B audio-video DiT). The student is a set of
  LoRA / RoLA adapters on top of the frozen base.
- **Training**: a seven-stage AV curriculum that turns the bidirectional
  multi-step base into a 4-step chunk-causal student with RoLA sparse
  attention and MXFP8 quantization-aware training.
- **Serving**: a vLLM-Omni plugin for several GPUs, with streaming decode,
  KV offload, block-sparse RoLA kernels and packed MXFP8 GEMMs.

```
text + first frame + camera trajectory
   ├─ text / image encoder          once per session
   └─ for chunk 0..N-1:
        ├─ generate   4 denoise steps + 1 commit forward (writes the KV later chunks read)
        │             50 DiT blocks: attention (dense or block-sparse RoLA) + FFN
        └─ decode     VAE decode of the committed chunk, overlapped with the next chunk
```

<div align="center">
  <video src="https://github.com/user-attachments/assets/857d3a23-b4f4-40a4-8e23-5ace89737667" width="70%" controls></video>
</div>

If the player does not load, [download the demo](../assets/sparkstreamer-demo.mp4).

## Highlights

- **Chunk-causal audio and video**: audio latents follow the same chunk
  schedule as video, so both streams are generated jointly and causally.
- **RoLA sparse low-rank attention** for the causal student, with Triton
  block-sparse kernels at inference (a TMA variant on Hopper GPUs).
- **4-step distillation**: causal consistency distillation, then
  Self Gradient Forcing (SGF) with joint audio-video DMD, then SGF+ with
  role-specific writer / denoiser LoRA.
- **MXFP8 QAT replayed exactly**: quantization is learned in training and
  only replayed at inference; there is no post-training quantization.
- **Length extrapolation**: the released stage trains on mixed-length rollouts
  (up to 145 latents), for long videos beyond the 158-frame training clips.
- **Deployment from consumer GPUs to a node**: a tensor / sequence-parallel
  route with tile-parallel VAE decode, and a single-card route that streams
  weights and KV from the host (33B on one 32 GiB card, with the released
  packed merged transformer).

## Model Weights

The released model is the **stage 7** checkpoint
(`causal-few-rola-d2-dmd-cd-sgfplus-extrap`, step 600: chunk-causal AV, RoLA
sparse attention, SGF+ four-step sampler, MXFP8 QAT), published as
[alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8](https://huggingface.co/alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8).
All files sit at the repository root, so the download directory is the
checkpoint directory:

- `adapter.pt` (**live weights, the released model**), `ema.pt` (EMA, for
  comparison), `checkpoint-manifest.json` and `COMPLETE.json`, with the model
  card, license and provenance files. Inference only; it has no optimizer state
  for resuming;
- `h3_silence_153_158_170.safetensors` and `encoder_contract.json`: the silence
  latents and encoder contract of the training data, to be used with this model.

The MiniMax-H3 base is not included: convert the official
[MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) weights to the
Diffusers layout with `scripts/sparkstreamer/convert_h3_training_weights.py`
and load the adapter on top of it.

For one 32 GB GPU, the release also ships a packed merged transformer in
[`merged/`](https://huggingface.co/alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8/tree/main/merged) (about 52 GiB; the base
is merged in, so it needs only the text encoder and VAEs of the converted bundle).
Commands: [Released weights](../docs/inference.md#released-weights).

The MiniMax-H3 base model and every adapter or checkpoint derived from it are
subject to the
[MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE),
not to this repository's Apache-2.0 code license. That license includes
territorial and usage restrictions; review it before download, use or
redistribution.

## Repository Layout

| Path | Purpose |
| --- | --- |
| `sparkstreamer/backends/minimax_h3/` | The MiniMax-H3 trainer: model wrapper, AV curriculum, RoLA, distillation, QAT, inference |
| `sparkstreamer/serving/` | The vLLM-Omni plugin: pipeline, transformer, attention, RoLA kernels, VAE, KV cache, quantization |
| `sparkstreamer/{config,data,training,checkpoint,runtime,preencode,inference}/` | Shared trainer core: config schema, data loading, training loop, checkpoint contract |
| `sparkstreamer/cli.py` | The `sparkstreamer` command (`train`, `infer`, `preencode`, `config`, `data`, `environment`) |
| `sparkstreamer/configs/` | Training and inference configs for every stage |
| `scripts/sparkstreamer/` | Curriculum launcher, inference switchboard, serving entry, environment installers, benchmarks |
| `patches/` | The vLLM-Omni patch the serving plugin needs |
| `tests/` | CPU tests (`tests/serving/` needs vLLM-Omni) |
| `docs/` | Training, inference, deployment and data guides |

## Installation

SparkStreamer uses its own environments, separate from the SparkDiffusion
(Wan) environment.

**Trainer** (Linux, CUDA GPUs, Python 3.10): `requirements-sparkstreamer.txt`
pins PyTorch 2.13, Diffusers 0.40 and Transformers 5.12; FlashAttention is
installed after PyTorch.

```bash
bash scripts/sparkstreamer/setup_train_env.sh --install   # create the environment
bash scripts/sparkstreamer/setup_train_env.sh --check     # validate an existing one
python -m pip install -e .
sparkstreamer environment probe
```

**Serving**: vLLM 0.31.0 and vLLM-Omni at `639abb2a9` with
`patches/vllm-omni-639abb2a9.patch`. The installer sets up both and registers
SparkStreamer as a vLLM-Omni plugin (`vllm_omni.general_plugins`).

```bash
bash scripts/sparkstreamer/install_serving.sh
python -c "import sparkstreamer.serving as s; s.register(); print('PLUGIN_OK')"
python scripts/sparkstreamer/check_qat_backend.py --verify
```

Details: [Runtime environments](../docs/environments/README.md).

## Quick Start

### Inference with the released weights

vLLM-Omni is the recommended backend. The native prepare phase writes the
conditions of each case once (text, anchor latent, cameras), then
`vllm_infer.py` generates on four GPUs with MXFP8 packed at load time
(`PKG` is the download directory of the [released weights](#model-weights),
`BASE` the converted MiniMax-H3 base):

```bash
CONFIG=sparkstreamer/configs/infer-causal-few-rola-d2-dmd-cd-sgfplus-source-length-sp8.yaml
torchrun --standalone --nproc-per-node=8 -m sparkstreamer infer --config $CONFIG \
  --set model.checkpoint_path=$BASE \
  --set checkpoint.resume_from=$PKG --set checkpoint.weight_source=live \
  --set inference.expected_step=600 --set inference.phase=prepare \
  --set inference.plan=plan.json --set inference.dataset_root=/path/to/test-set \
  --set inference.work_dir=/path/to/work --set runtime.output_dir=/path/to/out/prepare \
  --set data.silence_latents_path=$PKG/h3_silence_153_158_170.safetensors \
  --set data.encoder_contract_path=$PKG/encoder_contract.json

SPARKSTREAMER_QAT_PACK=kernels SPARKSTREAMER_VAE_TILING=1 SPARKSTREAMER_VAE_TILES=1 \
SPARKSTREAMER_VAE_TILES_PIPELINE=1 SPARKSTREAMER_FAST_VAE_GRAPH=0 \
torchrun --standalone --nproc-per-node=4 scripts/sparkstreamer/vllm_infer.py \
  --bundle $BASE --checkpoint $PKG --weights live \
  --silence $PKG/h3_silence_153_158_170.safetensors \
  --plan plan.json --cases /path/to/work/cases --frames source \
  --tp 4 --sp 1 --quant on --opt on --provider triton --output-dir /path/to/out/vllm
```

The native backend alone, plan files and four-GPU nodes are covered in
[Released weights](../docs/inference.md#released-weights).
To run the same native and vLLM-Omni inference from ComfyUI, see
[ComfyUI-SparkStreamer](https://github.com/AndreiB180/ComfyUI-SparkStreamer).

### Inference on your own training runs

For checkpoints of your own runs, every AV-curriculum stage and both backends
share one entry, `scripts/sparkstreamer/h3_infer.sh`. It reads the stage's
`resolved-config.json`, checks that the requested combination is one the stage
was trained for, and launches the lower-level entries. Print the resolved
settings and commands first:

```bash
bash scripts/sparkstreamer/h3_infer.sh STAGE=7 RUN_ROOT=/path/to/run DRY_RUN=1
```

Then drop `DRY_RUN=1` to sample. `BACKEND=native` (the default) runs this
codebase for any stage; `BACKEND=vllm` runs stages 5-7 on vLLM-Omni.
`FRAMES=source` with `TEST_PLAN` / `TEST_SET_ROOT` generates source-length long
videos. The full list of switches is in [Inference](../docs/inference.md).

## Training: the AV Curriculum

| Stage | Launcher key | Trains | Starts from | GPUs / SP | Steps | Global batch |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 1 | `stage0p5-av` | Bidirectional multi-step flow matching | MiniMax-H3 base | 24 / 2 | 400 | 48 |
| 2 | `causal-multi-dense-fm` | Teacher-forced chunk-causal flow matching, dense attention | Stage 1 (EMA) | 32 / 2 | 618 | 96 |
| 3 | `causal-multi-rola-d2-fm` | The same with RoLA sparse attention | Stage 2 | 32 / 2 | 412 | 96 |
| 4 | `causal-few-rola-d2-cd` | Causal consistency distillation to a 4-step sampler | Stage 3 | 32 / 2 | 412 | 96 |
| 5 | `causal-few-rola-d2-dmd-cd` | SGF with joint audio-video DMD, MXFP8 QAT | Stage 4 | 32 / 4 | 1036 | 48 |
| 6 | `causal-few-rola-d2-dmd-cd-sgfplus` | SGF+ (role-specific writer / denoiser LoRA), QAT | Stage 5 | 32 / 4 | 1036 | 48 |
| 7 | `causal-few-rola-d2-dmd-cd-sgfplus-extrap` | Stage 6 with mixed-length rollouts up to 145 latents (the released model) | Stage 6 | 32 / 4 | 600 | 48 |

Each stage has one training config, `sparkstreamer/configs/<launcher key>.yaml`;
the table lists the repository configurations. Stage 1 here uses 24 GPUs and
400 steps, while the released model's stage 1 used 32 GPUs and 1000 steps.
Stages 2-7 match the released run.

The launcher runs stages 2-7 in order, each starting from the previous stage's
final checkpoint:

```bash
# plan only: topology, batch, configs and hand-off points; nothing starts
bash scripts/sparkstreamer/launch_av_training.sh all-a --run-root /path/to/run --check --nodes 4
# stages 2-7 in order, run once per node of a multi-node job
bash scripts/sparkstreamer/launch_av_training.sh all-a --run-root /path/to/run --nodes 4
# a single stage on one 8-GPU machine (gradient accumulation is rescaled to keep the global batch)
bash scripts/sparkstreamer/launch_av_training.sh causal-few-rola-d2-cd --run-root /path/to/run --nodes 1
```

`--nodes N [--gpus-per-node 8|4]` accepts any GPU count that divides the
stage's global batch; see [Custom GPU counts](../docs/training.md#custom-gpu-counts).

Data is pre-encoded to latents before training (`sparkstreamer preencode`).
[Training](../docs/training.md) describes each method, data preparation, the
hand-off between stages, resume, EMA and memory options.
[Quickstart](../docs/quickstart.md) goes from setup to a checked training
plan and a first inference run.

## Serving and Deployment

The serving code is a vLLM-Omni plugin in `sparkstreamer/serving/`. Every
deployment chooses a decode strategy (VAE streamed from host, resident with
tile-parallel decode, layerwise, or two-phase), an attention provider (the
block-sparse Triton RoLA kernel runs with provider `triton`), a GEMM backend
(native block-scaled MXFP8 MMA on RTX 5090, an FP8 path on Hopper GPUs)
and whether to enable the fast path (cached condition K/V, fused RoPE + PRoPE).

| Profile | Hardware, length | Route |
| --- | --- | --- |
| A | 1x RTX 5090 (32 GiB), 158 frames | Single card: weights and KV streamed from the host |
| A (ROCm) | 1x AMD Radeon AI PRO R9700, 158 frames | Packed MXFP8, Triton RoLA and CPU offload. [Setup and measurements](../docs/rocm.md) |
| B | 4x RTX 5090, 158 frames | Tensor parallel, tile-parallel VAE decode, fast path |
| C | 4x RTX 5090, 481 frames (20 s) | Profile B with two-phase VAE decode |
| D | 4x Hopper GPUs, 481 or 719 frames | Tensor parallel, TMA sparse kernel, FP8 GEMM |

Profile A loads the released packed merged transformer (`merged/`); the
command is in [Deployment §4.1](../docs/deployment.md#41-recipe-a-single-gpu-low-memory-eg-one-32-gb-rtx-5090).

The serving entry runs a plan of pre-encoded cases on one or several GPUs. It can
also load a packed merged transformer with `--merged`, for example on four GPUs:

```bash
SPARKSTREAMER_ALLOW_TP=1 SPARKSTREAMER_VIDEO_VAE_DTYPE=float16 \
SPARKSTREAMER_VAE_TILING=1 SPARKSTREAMER_VAE_TILES=1 \
torchrun --standalone --nproc-per-node=4 scripts/sparkstreamer/vllm_infer.py \
  --bundle /path/to/models --merged /path/to/merged-mxfp8 \
  --plan plan.json --cases /path/to/cases \
  --frames 158 --tp 4 --sp 1 --opt on --output-dir /path/to/out
```

The exact switches per profile, QAT replay, measurement scopes and
troubleshooting are in [Deployment](../docs/deployment.md).

## Benchmarks

Measured through vLLM-Omni at 1344x768, 24 fps, stereo audio. **DiT** runs from
the start of generation to the last latent; **end to end** adds video and audio
decoding. The Hopper results are from one four-GPU system running the released
Stage-7 model. The RTX 5090 rows time the Stage-5 4-step MXFP8 model (same architecture, weight format and 10%
sparse-attention budget, RoLA weights randomly initialized); the release has
not been timed on these cards.

| GPUs | Model | Length | First chunk | DiT | DiT / chunk | End to end | Peak mem / GPU |
|---|---|---|---:|---:|---:|---:|---:|
| 4x H800 GPUs | Stage 7 | 20 s (481 f, 29 chunks) | ~2.2 s | **33.0 s** | **1.14 s** | ~34.5 s | 62.8 GiB |
| 4x RTX 5090 | Stage 5 | 20 s (481 f, 29 chunks) | 5.70 s | 79.98 s | 2.76 s (2.83 s steady) | **96.62 s** | 31.06 GiB |
| 4x RTX 5090 | Stage 5 | 6.6 s (158 f, 10 chunks) | ~5.7 s | 28.46 s | 2.85 s | **30.65 s** | 31.35 GiB |
| 1x RTX 5090 | Stage 5 | 6.6 s (158 f, 10 chunks) | ~21 s | 106.9 s | 10.69 s | **126.7 s** | 29.1 GiB |

Speedup over official 50-step native MiniMax-H3 (BF16, bidirectional, its own
pipeline) on the same GPUs, 20 s rollout:

| GPUs | Scope | Native H3 | SparkStreamer | Speedup |
|---|---|---:|---:|---:|
| 4x Hopper GPUs | DiT | 726.9 s | 33.0 s (Stage 7) | **22.0x** |
| 4x RTX 5090 | DiT | 2,000 s | 79.98 s (Stage 5) | **25.0x** |
| 4x RTX 5090 | End to end | 2,250 s | 96.62 s (Stage 5) | **23.3x** |

On the four-GPU Hopper test system (Stage 7, 20 s, DiT), the 4-step chunk-causal
model with dense attention and BF16 weights takes **52.4 s** (58.1 GiB, 13.9x
over native H3); sparse attention alone gives **38.2 s** (1.37x), MXFP8 alone
**47.0 s** (1.12x, 62.8 GiB), and both **33.0 s** (1.59x over dense BF16).

Other baselines, not native H3: on 4x RTX 5090 at 6.6 s, 30.65 s end to end is
2.70x faster than a 4-step BF16 run (82.8 s); on 1x RTX 5090, 126.7 s compares
with 175.1 s for the dense, unfused single-card path.

Protocols and breakdowns: [Deployment](../docs/deployment.md#94-performance).

## Documentation

| Page | Contents |
| --- | --- |
| [Documentation index](../docs/README.md) | All pages, compatibility identifiers, checkpoint conversion |
| [Quickstart](../docs/quickstart.md) | Setup, checking a training plan, first inference |
| [Runtime environments](../docs/environments/README.md) | Trainer Python / CUDA stack |
| [Training](../docs/training.md) | AV curriculum, methods, launcher, resume, memory |
| [Inference](../docs/inference.md) | `sparkstreamer infer`, checkpoint evaluation, `h3_infer.sh` switches |
| [Deployment](../docs/deployment.md) | vLLM-Omni serving, hardware profiles, quantization replay |
| [MiniMax-H3 backend reference](../docs/backends/minimax-h3.md) | Stage commands, per-sample and chunk-causal audio, joint AV DMD |
| [Architecture](../docs/architecture.md), [Data contract](../docs/data-contract.md) | Design and data layout |

## License and Acknowledgments

SparkStreamer code is released under the Apache License 2.0, as part of
SparkDiffusion; see [LICENSE](../LICENSE.txt) and [NOTICE](../NOTICE) for the
third-party code it includes. Model weights and datasets have their own terms
(see [Model Weights](#model-weights)).

SparkStreamer builds on:

- [SolarWM](https://github.com/Junchao-cs/SolarWM) (Apache-2.0): the trainer
  core and the MiniMax-H3 backend are modified from it, and several
  documentation pages are adapted from its documentation.
- [vLLM-Omni](https://github.com/vllm-project/vllm-omni): serving runs as a
  vLLM-Omni plugin.
- MiniMax-H3: the base audio-video model.
- PRoPE (Projective Positional Encoding for Multiview Transformers): camera
  conditioning.
- [Self Gradient Forcing+](https://github.com/Zihan-Su/Self_Gradient_Forcing_Plus):
  the role-specific LoRA of stage 6 follows this method.

## Citation

```bibtex
@misc{liu2026sparkstreamer,
  title={SparkStreamer: A Unified Acceleration Framework for Streaming Audio-Visual Generation},
  author={Yuxi Liu and Zhengyang Huang and Haiming Sun and Shikun Ruan and Tengxu Sun and Tianle Liu and Baole Ai and Ang Wang and Haoyu Li and Jiamang Wang and Lin Qu and Yixiang Cai and Zekun Zhang and Kun Yuan},
  year={2026},
  eprint={2612.04263},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.04263},
}
```

See also the [SparkDiffusion citations](../README.md#citation).
