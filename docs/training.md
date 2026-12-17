# Training

This page covers SparkStreamer training on the MiniMax-H3 33B base: the seven-stage
audio-video (AV) curriculum that turns the bidirectional base into a few-step,
block-causal, sparse-attention, MXFP8-ready autoregressive audio-video generator, the
methods each stage adds, data preparation, the multi-node launcher, and the
checkpoint, resume, EMA, memory, and validation contracts.

For single-stage commands of the released SolarWM recipe (SolarWM's own stage
names Stage0.5, Stage1 TF-AnyFlow and Stage2 SGF, not the curriculum stages
here) see the
[MiniMax-H3 backend reference](backends/minimax-h3.md). For inference of the
checkpoints produced here see [Inference](inference.md).

## Entry points

| What | Command |
|---|---|
| One training stage | `torchrun ... -m sparkstreamer train --config <yaml> [--set key=value ...]` (console script: `sparkstreamer train`) |
| Full AV curriculum, one or more nodes | `bash scripts/sparkstreamer/launch_av_training.sh <stage or chain> --nodes N --run-root /path/to/run` |
| Preencode raw clips | `torchrun ... -m sparkstreamer preencode --config sparkstreamer/configs/preencode-158f.yaml` |
| Mix released rows with AV rows | `sparkstreamer data mix-h3-av ...` |
| Inspect configs | `sparkstreamer config resolve --config <yaml>`, `sparkstreamer config routes` |
| Training environment | `bash scripts/sparkstreamer/setup_train_env.sh [--check\|--gpu-check\|--install]` |
| Base weights for training | `python scripts/sparkstreamer/convert_h3_training_weights.py --source ... --compat ... --output ... [--skip-verify]` |

`--set` takes one dotted key per use and may be repeated; values are parsed as
YAML (`--set "validation.history=[gt, self]"`). Every run writes
`resolved-config.json`, `launch-manifest.json` and, at exit,
`run-result.json` (`schema: sparkstreamer.run-result.v1`) to `runtime.output_dir`.

Configs live in `sparkstreamer/configs/`. The AV-curriculum configs
interpolate two environment variables, so set them (or let the launcher set
them) before `config resolve` or `train`:

- `SPARKSTREAMER_RUN_ROOT`: shared run root; each stage writes
  `${SPARKSTREAMER_RUN_ROOT}/<stage name>/`.
- `SPARKSTREAMER_VALIDATION_ROOT`: root of the create-only validation output.

## Environment and base weights

`requirements-sparkstreamer.txt` lists the trainer's Python dependencies;
[Runtime environments](environments/README.md) describes the CUDA stack.
`scripts/sparkstreamer/setup_train_env.sh --install` prepares a Conda
environment once on a shared filesystem (`--check` only checks it,
`--gpu-check` adds a small CUDA FlashAttention forward/backward). Paths come
from `SPARKSTREAMER_ENV_ROOT`, `SPARKSTREAMER_CONDA_ROOT`, `SPARKSTREAMER_TRAIN_ENV`
and `SPARKSTREAMER_CODE_ROOT`. The launcher never installs anything.

Training reads a Diffusers-layout H3 bundle (`model.checkpoint_path` with
`transformer/`, `vae/`, `audio_vae/`). `scripts/sparkstreamer/convert_h3_training_weights.py`
converts the official MiniMax-H3 checkpoint (`--source`) into that layout
(`--output`; it refuses to overwrite an existing output).
`--compat` is a Diffusers-layout H3 bundle whose `vae/` (encoder) and
`audio_vae/` are reused: pass the root of the official MiniMax-H3 download (its
sharded `vae/` is read through the index), with its `FL2VA/` directory as
`--source`. The transformer and the
video VAE decoder are always re-derived from `--source`. When a
`download_manifest.json` (sizes and SHA256 per file) sits next to the
`--source` directory, every source file is checked against it; without one the
converter warns and records `source_manifest_sha256: null`.
By default the conversion is then verified on one CUDA GPU (`--gpu`): a strict
load and an FP32 parity check against the veomni H3 reference checkout given by
`--reference-repo` (`--verify-stage` re-runs this check on a finished
conversion). Without a GPU or that checkout, add `--skip-verify`: the weights
are converted the same way, and `COMPLETE.json` records that the parity check
was not run. `--repair-vae-output PATH` builds a new bundle at `PATH` from an
existing conversion (`--output`): a corrected video VAE decoder, with links to
the other components.

The converted H3 base bundle is not released: prepare it locally with the
converter above. The released product of this curriculum, the stage-7
4-step MXFP8 model (inference-only; it has no optimizer state for resuming),
is
[alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8](https://huggingface.co/alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8)
(MiniMax H3 Community License); download commands are in
[Released weights](inference.md#released-weights).

## The AV curriculum

Stage names follow *causality - steps - attention - objective*. Stage 1 is the
audio-aware bidirectional model; stages 2-7 form the chain `all-a` of the
launcher (`CHAIN_A` in `backends/minimax_h3/stage_chain.py`).

| # | Stage (directory name) | Route (`config routes`) | What it trains | Starts from | Teacher / score models |
|---|---|---|---|---|---|
| 1 | `stage0p5-av` | `stage0p5:bidirectional:flow_matching` | Bidirectional multi-step flow matching with per-sample audio (`train.audio_condition: data`, audio loss on); a new LoRA on the frozen H3 base | Fresh LoRA | - |
| 2 | `causal-multi-dense-fm` | `stage1:teacher_forcing:flow_matching` | Block-causal teacher forcing, dense attention, chunk-causal audio (`train.audio_layout: chunk_causal`, `train.stage1_attention: segmented`) | Stage 1 **EMA** | - |
| 3 | `causal-multi-rola-d2-fm` | `stage1:teacher_forcing:flow_matching` | Stage 2 with RoLA sparse attention; the first two chunks stay dense (`model.rola.dense_chunks: 2`) | Stage 2 live | - |
| 4 | `causal-few-rola-d2-cd` | `stage1:teacher_forcing:causal_cd` | Causal consistency distillation to the four-step sampler | Stage 3 live | `cd_teacher`: stage 2 live (dense, RoLA off) |
| 5 | `causal-few-rola-d2-dmd-cd` | `stage2:self_gradient_forcing:flow_matching` | SGF with joint audio-video DMD, four steps, self history, MXFP8 QAT (`train.qat`) | Stage 4 live | `teacher` and `critic`: stage 1 EMA (the critic is then trained) |
| 6 | `causal-few-rola-d2-dmd-cd-sgfplus` | `stage2:self_gradient_forcing:flow_matching` | SGF+ (separate writer and denoiser LoRA, `model.sgf_plus`), DMD, MXFP8 QAT | Stage 5 live | Same as stage 5 |
| 7 | `causal-few-rola-d2-dmd-cd-sgfplus-extrap` | `stage2:self_gradient_forcing:flow_matching` | Stage 6 with rollouts of 50 to 145 latents (`train.length_extrapolation`, see [Length extrapolation](#length-extrapolation-stage-7)); the released model | Stage 6 live (denoiser and writer) | Same as stage 5 (the critic starts over) |

Notes:

- Stages 5, 6 and 7 are final stages: stage 5 is plain SGF + QAT, stage 6
  continues from it with SGF+, and stage 7 continues from stage 6 with longer,
  mixed-length rollouts. The stage-6 writer adapter starts as a copy of the
  stage-5 denoiser, so step 0 of stage 6 equals the stage-5 model. The
  released model is the live weights of stage 7 at its final step.
- Every handoff inside the chain uses the upstream **live** weights. The one
  EMA read is stage 1 (for stage 2, and as teacher/critic of stages 5 to 7).
- Each stage has one config, `sparkstreamer/configs/<stage>.yaml`. The repository's
  stage-1 config uses 24 GPUs and 400 steps; the released model's stage 1 used
  32 GPUs and 1000 steps. The stage-2-to-7 configs match the released run on
  32 GPUs. All configs use `fp32_master_adamw` and micro batch 1. Any other GPU
  count keeps the configured global batch; see [Custom GPU counts](#custom-gpu-counts).
- Repository configuration hyperparameters:

  | Stage | Config | GPUs / SP | `max_steps` | LR (student / critic) | Global batch (GA) | QAT | Save / Val |
  | --- | --- | ---: | ---: | --- | ---: | --- | ---: |
  | 1 | `stage0p5-av.yaml` | 24 / 2 | 400 | `1e-4` / — | 48 (4) | — | 100 / 100 |
  | 2 | `causal-multi-dense-fm.yaml` | 32 / 2 | 618 | `3e-5` / — | 96 (6) | — | 103 / 103 |
  | 3 | `causal-multi-rola-d2-fm.yaml` | 32 / 2 | 412 | `3e-5` / — | 96 (6) | — | 103 / 103 |
  | 4 | `causal-few-rola-d2-cd.yaml` | 32 / 2 | 412 | `3e-5` / — | 96 (6) | — | 103 / 103 |
  | 5 | `causal-few-rola-d2-dmd-cd.yaml` | 32 / 4 | 1036 | `2e-6` / `4e-7` | 48 (6) | MXFP8 | 259 / 259 |
  | 6 | `causal-few-rola-d2-dmd-cd-sgfplus.yaml` | 32 / 4 | 1036 | `2e-6` / `4e-7` | 48 (6) | MXFP8 | 259 / 259 |
  | 7 | `causal-few-rola-d2-dmd-cd-sgfplus-extrap.yaml` | 32 / 4 | 600 | `2e-6` / `4e-7` | 48 (6) | MXFP8 | 100 / 100 |

  The released model's stage 1 ran 1000 steps on 32 GPUs; the 400-step stage-1
  recipe here is the one the configs and tests cover. Stages 2-7 match the
  released run.

### Earlier chain

The earlier AV chain (`stage1-av` dense TF-AnyFlow, `stage1r-av` RoLA
post-training, `stage2-av` SGF + DMD) and the standalone CrossDistill run are
not part of this release: they have no configs, and the launcher accepts only
`stage0p5-av`, `all-a` and the stage names of stages 2-7.

## Methods

### RoLA sparse low-rank attention

`backends/minimax_h3/rola.py`, settings in `rola_config.py`, enabled by a
`model.rola` block. For each 5-latent query chunk, attention over
`[prefix | history | chunk]` keys combines a top-k sparse branch (the router
always keeps the condition/audio prefix blocks and selects the top
`topk_ratio` video blocks of size `block_size`) with a trainable low-rank
branch (rank 128) that carries the full MM-RoPE plus PRoPE camera encoding, so
skipped blocks still contribute. Parameter names match the serving
implementation (`sparkstreamer/serving/rola.py`), so trained
weights load into vLLM-Omni.

| Key | Default | Meaning |
|---|---|---|
| `model.rola.topk_ratio` | `0.1` | Share of video key blocks kept by the sparse branch, in (0, 1] |
| `model.rola.rank` | `128` | Low-rank branch rank (at least 128) |
| `model.rola.block_size` | `64` | Key block size |
| `model.rola.sparse_kernel` | `flex` | `flex` (trainable FlexAttention), `reference`, or `dense_masked` (oracle) |
| `model.rola.dense_chunks` | `1` | The first N chunks of a rollout use dense attention; the curriculum uses `2` |
| `train.rola_chunk_checkpoint` | `false` | Activation checkpointing per RoLA chunk (requires `model.rola`) |

Checkpoints record the RoLA version and `dense_chunks`; loading under a
different value fails. With `dense_chunks: 1` the key is not written to the
contract, so older checkpoints remain byte-compatible.

### Causal consistency distillation (stage 4)

`train.objective: causal_cd` with a `train.causal_cd` block
(`causal_cd.py`, `causal_cd_config.py`). A discrete consistency objective in
the style of Causal Forcing distils the multi-step causal model into the
four-step SGF sampler: the four SGF nodes sit on grid points 0, N/4, N/2, 3N/4
of an N-interval grid. The teacher is a frozen dense causal model named by
`checkpoint.initialization.cd_teacher` (a LoRA snapshot swapped onto the
shared frozen base, run with RoLA off); the target is the student's EMA.

| Key | Default | Allowed |
|---|---|---|
| `num_intervals` | `48` | multiple of 4, at least 4 |
| `include_boundary` | `true` | also train the last interval (target = the teacher's Euler point) |
| `teacher_solver` | `euler` | `euler` |
| `teacher_guidance` | `none` | `none` |
| `teacher_placement` | `shared_base` | `shared_base` |
| `target` | `ema` | `ema`, `live` |
| `loss_space` | `x0` | `x0`, `velocity_trigflow` |

Constraints enforced at config load: `model.adapter.dropout` must be 0,
`checkpoint.ema.enabled` must be true, and `train.qat` is not allowed (the
teacher shares the student's modules). `validation.cd` (`node_levels`,
`pair_levels`, `reference_cases`) selects the CD validation metrics (node
error and self-consistency residual).

### SGF and joint audio-video DMD (stage 5)

SGF (Self-Gradient Forcing; the code's `stage2` trainer, `causal_mode: self_gradient_forcing`,
`sgf.py`, `sgf_rollout_av.py`, `stage2_av.py`) rolls the student over its own
history with the four-step sampler (`train.num_denoising_steps: 4`, exit step
drawn per rank) and replays the rollout with gradients. The student loss is
DMD: the difference between a frozen `teacher` (real score) and a trained
`critic` (fake score) evaluated on the student's replayed output. Both score
models run on the full clip with native absolute positions
(`model.score_rope_mode: native_absolute`), while the student uses window-local
positions (`model.student_rope_mode: sliding_local`).

`train.audio_dmd` (`audio_dmd.py`) adds the audio branch:

| Key | Meaning |
|---|---|
| `weight` | Student loss = DMD_video + `weight` * DMD_audio |
| `critic_weight` | Critic loss = FM_video + `critic_weight` * FM_audio |
| `independent_score_fraction` | Share of scoring draws where audio gets its own noise level instead of the paired one |

Audio carries far more gradient per element than video, so tune `weight` from
the measured audio/video LoRA gradient-norm ratio
(`SPARKSTREAMER_H3_AUDIO_DMD_PROBE=1` logs it) rather than setting it to 1.

`train.critic_updates_per_student` (5 in the curriculum) is the number of
critic updates per student update; `train.max_steps` counts critic (outer)
steps, so the student gets about `max_steps / critic_updates_per_student`
updates. The critic has its own optimizer block, `train.critic_optimizer`.

### SGF+ (stage 6)

`model.sgf_plus` (`sgf_plus.py`, `sgf_attention_av.py`) keeps SGF's training,
loss, data and hyperparameters but splits the student into two LoRA adapters
on the same frozen base: a **writer** (PEFT adapter `context`) that encodes
clean chunks into the KV history, and a **denoiser** (adapter `default`) that
denoises. Rollout forwards use one role per forward; replay selects the adapter
per row (clean rows write, noisy rows denoise).

```yaml
model:
  sgf_plus:
    enabled: true             # required explicitly; absent or false = plain SGF
    split_rola: true          # also split RoLA (attn.rola_context for the writer)
    condition_role: per_role  # per_role | context | denoiser
```

`per_role` (default) duplicates the condition rows (text, first frame) so each
role reads conditions computed with its own projections; `context` and
`denoiser` assign them to one role without duplication. Checkpoints and
inference configs must agree on `model.sgf_plus`; a mismatch, or a plain SGF
Stage2 checkpoint given to an SGF+ run, fails at load. The RoLA sidecar export
for serving rejects SGF+ checkpoints. SGF+ adds a full second LoRA plus its
optimizer state per rank, so plan host memory accordingly (see
[Memory options](#memory-and-optimizer-state)). Gradient groups of the writer
are logged with a `writer_` prefix under `train.diagnostics.param_groups`.

### CrossDistill (optional, standalone)

`train.crossdistill` (`crossdistill.py`, `crossdistill_config.py`) adds a PCM
term from a frozen causal trajectory teacher
(`checkpoint.initialization.pcm_teacher`) to SGF + DMD (stages 5-7). It is not part
of the AV curriculum, and this release ships no config or launcher entry
for it. Frozen
teachers may be kept on the host between forwards with
`train.fsdp.cpu_offload_roles: [teacher, pcm_teacher]`, or the PCM teacher may
share the student's base with `train.fsdp.pcm_teacher_placement: shared_base`
(not combinable with `train.qat`).

### MXFP8 quantization-aware training (stages 5 to 7)

`train.qat` (`qat.py`; Triton kernels in `qat_triton.py`) fake-quantizes the
student's LoRA target linears: each computes
`y = Qa(x) @ Qw(W + s * B @ A)^T`, i.e. the frozen base and the LoRA update are
merged before weight quantization, so the deployed model is one quantized GEMM
per linear. A straight-through estimator passes gradients to A and B. Scales
are not learned (absmax per block/row), so deployment kernels recompute them
from the merged BF16 weights without calibration data. Teacher and critic stay
BF16; for SGF+ only the merged denoiser weights are quantized and the writer
correction stays BF16.

```yaml
train:
  qat:
    weight_format: mxfp8       # int8 | fp8_e4m3 | int4 | mxfp8
    activation_format: mxfp8   # must pair with the weight format (or be omitted = weight-only)
```

MXFP8 uses E4M3 values in 32-element blocks along the input dimension with a
shared power-of-two scale. Optional keys: `weight_granularity`,
`weight_group_size`, and `overrides` (per-module-suffix formats). `train.qat`
is accepted for Stage1 and Stage2 routes, not for Stage0.5 or `causal_cd`.
The QAT settings are recorded in the checkpoint manifest and replayed at
inference (`inference.qat: checkpoint`, see [Inference](inference.md#quantization-replay)).
Absent `train.qat`, every forward is bit-identical to BF16 training.

### Length extrapolation (stage 7)

`train.length_extrapolation` (`length_extrapolation.py`; on in the stage-7 configs, off elsewhere)
extends the student's rollout to a drawn horizon longer than the 50-latent
training clip, while every score-model forward keeps the trained 47-latent
document: DMD and the critic loss are computed over sliding 47-latent windows
with absolute rotary positions, and window gradients are overlap-averaged.
Cameras past the clip continue at constant velocity. Self-Forcing++
(arXiv:2510.02283) also trains the student on windows of its own long rollout,
scored by a teacher trained on short clips. In this implementation the rollout
length is drawn anew at every step from several lengths, overlapping windows
cover the whole supervised rollout at the default stride, and audio is scored
together with video.

| Key | Default | Meaning |
|---|---|---|
| `enabled` | - | Enable the block |
| `lengths` | `[50, 75, 100, 145]` | Rollout lengths in latents; whole 5-latent chunks in [50, 200] |
| `probs` | `[1, 1, 1, 1]` | Relative draw weights (normalized) |
| `seed` | `0` | Seed of the length draw |
| `score_stride` | `45` | Window stride, a positive multiple of 5 |

It requires an SGF student (stages 5-7) with `train.audio_layout: chunk_causal` and
`train.audio_dmd`. Longer rollouts cost proportionally more time and memory
per step. Stage 7 sets the defaults above and trains 600 steps from the stage-6
final with the EMA in host memory (`checkpoint.ema.device: cpu`): the fp32 EMA
takes 16.6 GiB per rank, which does not fit on the GPU next to the backward
pass of a 145-latent rollout. The launcher switch `LENGTH_EXTRAP=on` adds the
same block to stages 5 and 6 as well; that is not the released recipe.

## Where the code comes from

The trainer (`sparkstreamer/` without `sparkstreamer/serving/`) started as a
copy of the [SolarWM](https://github.com/Junchao-cs/SolarWM) trainer at commit
`ce1da4e` (Apache-2.0). Every file that contains SolarWM code carries a SolarWM
copyright line and says "Modified from SolarWM" in its header. A trainer file
without that line was written for SparkStreamer. License terms are in `NOTICE`.

**Taken from SolarWM**

- The generic trainer: `__init__.py`, `__main__.py`, `cli.py`, `errors.py`,
  `version.py`, `backends/registry.py`, `config/`, `checkpoint/`, `data/`,
  `preencode/`, `runtime/` (except `media.py`), `inference/` and `training/`.
  Apart from the package rename and the removal of SolarWM's Wan 2.2 and
  LTX-2.5 backends, these files are close to SolarWM's; `cli.py` adds the
  `data mix-h3-av` command.
- The MiniMax-H3 backend files that SolarWM already had
  (`backends/minimax_h3/`): the model wrapper, LoRA, FSDP, codecs, camera
  conditioning with PRoPE, token layout and attention masks, and SolarWM's
  video recipe: Stage0.5 flow matching, Stage1 teacher forcing with AnyFlow,
  and Stage2 Self-Gradient Forcing (see the
  [MiniMax-H3 backend reference](backends/minimax-h3.md)). The curriculum runs
  stage 1 on the Stage0.5 code and stages 5 to 7 on the Stage2 code; stages 2
  to 4 use SolarWM's Stage1 teacher forcing with objectives added here (plain
  flow matching and causal consistency distillation). Many of these files were
  extended for the features below. The largest additions are in `config.py`
  and `stage2_runtime.py`, where most of the code is now new, and in
  `runtime.py` and `artifacts.py`, where close to half is.

**Written for SparkStreamer** (paths relative to `sparkstreamer/backends/minimax_h3/` unless a full path is given)

| Feature | Files | Notes |
|---|---|---|
| RoLA sparse attention on H3 | `rola.py`, `rola_config.py`, `rola_export.py` | Port of the serving RoLA (`sparkstreamer/serving/rola.py`), which applies the RoLa method of SparkDiffusion (`sparkdiffusion/`, the Wan package of this repository; its attention design is adapted from finetrainers) to H3: routing per 5-latent chunk that always keeps the condition and audio blocks, and MM-RoPE plus PRoPE in the low-rank branch. The training port adds a sparse path on PyTorch FlexAttention. |
| MXFP8 quantization-aware training | `qat.py`, `qat_triton.py` | `qat_triton.py` is our Triton kernel. It fake-quantizes a row to MXFP8 in one fused pass instead of the chain of PyTorch operations in `qat.py`, and is used only after it matches that reference bit for bit on the running GPU. |
| Mixed-length rollouts scored in windows (length extrapolation) | `length_extrapolation.py` | See [Length extrapolation](#length-extrapolation-stage-7). |
| Audio generated together with video | `av_layout.py`, `stage1_av.py`, `sgf_attention_av.py`, `sgf_rollout_av.py`, `stage2_av.py`, `audio_dmd.py`, `anyflow_av_config.py`, `av_mix.py` | SolarWM trains H3 on video only and fills its audio input with silent latents. Here audio is generated chunk by chunk with the video, and the SGF stages (5 to 7) add a DMD term for audio. `stage2_av.py` reuses SolarWM's Stage2 input preparation and carries the SolarWM header. |
| Causal consistency distillation (stage 4) | `causal_cd.py`, `causal_cd_config.py` | See [Causal consistency distillation](#causal-consistency-distillation-stage-4). |
| SGF+ (stage 6) | `sgf_plus.py` | Implements SGF+ (arXiv:2610.10429); the two-adapter structure follows `DualLoRALinear` in the [authors' code](https://github.com/Zihan-Su/Self_Gradient_Forcing_Plus). |
| CrossDistill | `crossdistill.py`, `crossdistill_config.py` | The PCM term follows SparkDiffusion's `_compute_pcm_div_loss` (`pcm_fixed`). |
| Curriculum, evaluation and validation | `stage_chain.py`, `infer_settings.py`, `eval_sampler.py`, `checkpoint_eval.py`, `diagnostics.py`, `stage0p5_validation.py`, `stage1_camera_validation.py` | The launcher's stage chain, inference switches, offline evaluation, validation metrics and diagnostics. |
| Training helpers | `stage1_segmented.py`, `flow_matching_loss.py`, `weight_swap.py`, `sparkstreamer/runtime/media.py` | Per-chunk attention for teacher forcing (the form RoLA runs on), the plain flow-matching loss, a guard for swapping teacher or EMA weights into the student in place, and a helper that finds the ffmpeg executable. |

## Data preparation

The curriculum trains on preencoded latents with per-sample audio
(`data.preencode_version: h3.158f.av1`, 158 pixel frames, 47 latents).

1. **Preencode** raw clips with audio. Start from
   `sparkstreamer/configs/preencode-158f.yaml` and add
   `--set preencode.format_version=h3.158f.av1`:

   ```bash
   torchrun --standalone --nproc-per-node=8 -m sparkstreamer preencode \
     --config sparkstreamer/configs/preencode-158f.yaml \
     --set preencode.format_version=h3.158f.av1 \
     --set model.checkpoint_path=/path/to/models/MiniMax-H3-diffusers \
     --set data.transport.root=/path/to/raw-wds --set data.index_root=/path/to/raw-wds \
     --set preencode.output_root=/path/to/pre-av1 \
     --set runtime.output_dir=/path/to/preencode-run
   ```

   Raw rows carry an `audio_member` (32 kHz mono or stereo WAV aligned with
   frame 0); sources must be 24 fps. The preflight, the stored tensors
   (`audio_latents`, `audio_present`) and the encoder contract are described in
   [MiniMax-H3: per-sample audio](backends/minimax-h3.md#per-sample-audio-h3158fav1)
   and the [data contract](data-contract.md).

2. **Mix** (optional) the released video-only corpus with one or more AV
   preencode outputs into one run's indexes:

   ```bash
   sparkstreamer data mix-h3-av --root /path/to/transport-root \
     --video-train-index /path/to/released/train-index.jsonl.gz \
     --video-test-index /path/to/released/test-index.jsonl.gz \
     --video-raw-test-index /path/to/released/raw-test-index.jsonl.gz \
     --av /path/to/pre-av1-batch-1 --av /path/to/pre-av1-batch-2 \
     --av-fraction 0.3 --place copy --dp-world-size 8 --output /path/to/mix-av1
   ```

   Other flags: `--av-dest` (default `av1`), `--av-test-samples` (16),
   `--validation-slots-per-dataset` (2), `--seed` (42), `--shuffle-buffer`
   (4096, must equal the run's `data.shuffle_buffer`). The output holds the
   indexes, `mix-report.json`, and `set-overrides.txt` with the `--set`
   arguments for the data paths, `data.silent_v1_rows` and
   `validation.sample_count`. `--dp-world-size` must be the run's
   `world_size / sequence_parallel_size`.

3. **Point the configs** at the data: `data.transport.root`,
   `data.index_root`, `data.train_index`, `data.test_index`,
   `data.raw_test_index` (when used), `data.silence_latents_path` (the
   preencode output's own `silence/h3-silence-158f.safetensors`) and
   `data.encoder_contract_path`. Keep validation indexes fixed across stages so
   curves are comparable; training and validation source samples must not
   overlap (the launcher preflight checks this).

`sparkstreamer data inspect <index>` and `sparkstreamer data plan <index> --seed
... --pixel-frames 158` show what a reader will see; `sparkstreamer data
warm-cache` optionally prefetches a shard working set.

## Launching

### The launcher

`scripts/sparkstreamer/launch_av_training.sh` runs one stage or a chain on a
multi-node cluster. Run the **same command once per node**; it builds and execs
one `torchrun` per stage.

```bash
export SPARKSTREAMER_TRAIN_ENV=/path/to/envs/sparkstreamer-train   # optional: defaults to the active Conda env / venv
bash scripts/sparkstreamer/launch_av_training.sh <STAGE> --nodes N --run-root /path/to/run [options]
```

`<STAGE>` is `all-a` (stages 2-7), one AV-curriculum stage name
(`causal-multi-dense-fm`, `causal-multi-rola-d2-fm`, `causal-few-rola-d2-cd`,
`causal-few-rola-d2-dmd-cd`, `causal-few-rola-d2-dmd-cd-sgfplus`,
`causal-few-rola-d2-dmd-cd-sgfplus-extrap`),
or `stage0p5-av` (stage 1).

| Option | Meaning |
|---|---|
| `--run-root PATH` | Shared run root (or `SPARKSTREAMER_RUN_ROOT`); required |
| `--check` / `--dry-run` | Resolve configs and probe paths only; prints the plan and the exact `torchrun` command |
| `--smoke` | 21 steps per stage, saves at 20 and 21, outputs under `smoke-<stage>` |
| `--resume CHECKPOINT` | Resume one stage (refused for `all-a`) |
| `--set key=value` | Config override, applied to **every** stage of the launch |
| `--nodes N` | Node count (or `SPARKSTREAMER_NUM_NODES`); required, `1` for a single machine |
| `--gpus-per-node {8,4}` | GPUs per node (or `SPARKSTREAMER_GPUS_PER_NODE`); default 8 |
| `--node-rank`, `--master-addr`, `--master-port` | Manual rendezvous (otherwise read from `RANK`, `MASTER_ADDR`, `MASTER_PORT`) |

Node environment: each node needs `--gpus-per-node` visible GPUs. With
`--nodes 1` the launcher uses node rank 0 and a local master
(`127.0.0.1:29500`). On several machines, run the same command once per node
with `--node-rank`, `--master-addr` and `--master-port`, or let the scheduler
inject `WORLD_SIZE` (node count, not GPU count), `RANK` (node index),
`NPROC_PER_NODE` (GPUs per node), `MASTER_ADDR` and `MASTER_PORT`; command line
> `SPARKSTREAMER_*` > scheduler environment, and `--nodes` / `--gpus-per-node`
must agree with the scheduler when both are given.

Other environment variables:

| Variable | Meaning |
|---|---|
| `SPARKSTREAMER_TRAIN_ENV` | Training environment (Conda or venv directory). Default: the `setup_train_env.sh` environment under `SPARKSTREAMER_ENV_ROOT` (default `~/sparkstreamer-env`) if it exists, else the active Conda environment or virtualenv |
| `SPARKSTREAMER_VALIDATION_ROOT` | Local validation output root (default: a per-run, per-node directory under `$HOME`) |
| `SPARKSTREAMER_NUM_NODES` | Same as `--nodes` |
| `SPARKSTREAMER_GPUS_PER_NODE` | Same as `--gpus-per-node` |
| `LENGTH_EXTRAP` | `on` also adds `train.length_extrapolation` to stages 5 and 6 (stage 7 always has it) |

The launcher exports the numerics environment used for all curriculum runs
(TF32 overrides off, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,...`,
`TORCH_NCCL_AVOID_RECORD_STREAMS=1`).

### Custom GPU counts

Each config is used as is on the GPU count it was written for (stage 1: 3 nodes
/ 24 GPUs; stages 2-7: 4 nodes / 32 GPUs). Any other `--nodes` x
`--gpus-per-node` keeps the config's **global batch**, so the optimization
trajectory is the same; the launcher only adds these overrides:

- `distributed.world_size` = nodes x GPUs per node;
- `train.gradient_accumulation_steps` = global batch / (world size / SP x micro batch);
- `validation.sample_count` rounded up to whole data-parallel waves, if needed;
- `train.fsdp.frozen_base_shard_size` = GPUs per node (stages 5-7, whose frozen
  base is sharded within one node; hence only 8 or 4 GPUs per node).

The rule is `world_size / SP x micro_batch x gradient_accumulation_steps = global_batch_size`.
With 8 GPUs per node:

| GPUs | Stage 1 (SP 2, batch 48) | Stages 2-4 (SP 2, batch 96) | Stages 5-7 (SP 4, batch 48) |
|---|---|---|---|
| 8 (1 node) | GA 12 | GA 24 | GA 24 |
| 16 (2 nodes) | GA 6 | GA 12 | GA 12 |
| 24 (3 nodes) | GA 4 (reference) | GA 8 | GA 8 |
| 32 (4 nodes) | GA 3 | GA 6 (reference) | GA 6 (reference) |
| 48 (6 nodes) | GA 2 | GA 4 | GA 4 |

A count that cannot keep the global batch (for example 40 GPUs) is refused
before anything starts, with the list of counts that can. `--check` marks
derived stages with `(rescaled from N GPUs)` in the `[plan]` line and shows every override
in the printed `torchrun` command. Wall-clock time grows with the accumulation;
only the reference topologies have been run, so check memory on new hardware
with `--smoke` first. To change the global batch itself, pass
`--set train.global_batch_size=... --set train.gradient_accumulation_steps=...`
together with the matching learning-rate changes.

```bash
# one 8-GPU machine, stages 2-7
bash scripts/sparkstreamer/launch_av_training.sh all-a --nodes 1 --run-root /path/to/run --check
# two 4-GPU machines (run once on each, node rank 0 and 1)
bash scripts/sparkstreamer/launch_av_training.sh all-a --nodes 2 --gpus-per-node 4 \
  --node-rank 0 --master-addr HOST0 --master-port 29500 --run-root /shared/run
```

### Dry run first

```bash
bash scripts/sparkstreamer/launch_av_training.sh all-a --check --nodes <N> --run-root /path/to/run
```

For each stage `--check` prints a `[plan]` line and a JSON report: batch
topology (world size, SP, DP, GA, global batch), `max_steps`, optimizer updates
and effective epochs per role, EMA settings, index row counts, validation waves
and cadence, the checkpoint schedule, initialization paths, the final
checkpoint directory and the launch command. Preflight fails (and nothing
starts) on: missing base-model components, missing or incomplete
initialization checkpoints, family/stage mismatch, missing indexes or shards,
train/test overlap, non-empty output directories without `--resume`,
`validation.sample_count` not a multiple of the DP size, an unscheduled final
checkpoint that the next stage needs, or an unresolved handoff placeholder.
Upstream checkpoints that the same launch will produce are reported as
`pending_upstream_checkpoints`, not as errors.

### Stage 1, then the chain

```bash
# Stage 1: bidirectional AV model (fresh LoRA)
bash scripts/sparkstreamer/launch_av_training.sh stage0p5-av --nodes 4 --run-root /path/to/run
# Stages 2-7, chained, under the same --run-root
bash scripts/sparkstreamer/launch_av_training.sh all-a --nodes 4 --run-root /path/to/run
```

The stage-2 student and the stage-5/6/7 teacher and critic read the **stage-1
EMA** of the same `--run-root`: `<run-root>/stage0p5-av/checkpoint_model_<max_steps of stage 1>`
(`checkpoint_model_000400`; `smoke-stage0p5-av/checkpoint_model_000021` under
`--smoke`). Run stage 1 under that run root first. To use another stage-1
checkpoint, launch the stages that read it one at a time with
`--set checkpoint.initialization.<role>.path=...`: under `all-a`, `--set`
applies to every stage, and stages 2-4 reject roles they do not have, such as
`teacher`.

### Handoff between stages

Each stage starts from `checkpoint_model_<max_steps>` of earlier stages under
the same run root (`A_HANDOFFS` in `stage_chain.py`); stage 1 hands over its
EMA, the other stages their live weights:

| Stage | Role | From |
|---|---|---|
| `causal-multi-dense-fm` | `student` | `stage0p5-av` (EMA) |
| `causal-multi-rola-d2-fm` | `student` | `causal-multi-dense-fm` |
| `causal-few-rola-d2-cd` | `student`, `cd_teacher` | `causal-multi-rola-d2-fm`, `causal-multi-dense-fm` |
| `causal-few-rola-d2-dmd-cd` | `student`; `teacher`, `critic` | `causal-few-rola-d2-cd`; `stage0p5-av` (EMA) |
| `causal-few-rola-d2-dmd-cd-sgfplus` | `student`; `teacher`, `critic` | `causal-few-rola-d2-dmd-cd`; `stage0p5-av` (EMA) |
| `causal-few-rola-d2-dmd-cd-sgfplus-extrap` | `student`; `teacher`, `critic` | `causal-few-rola-d2-dmd-cd-sgfplus`; `stage0p5-av` (EMA) |

The configs hold placeholders such as `<STAGE4_HANDOFF_STEP>`. The launcher
replaces them with the upstream config's `train.max_steps` under
`--run-root`, also when a single stage is launched on its own. A placeholder
left unresolved is an error, never a guess. To hand off another checkpoint
(for example one chosen by validation), launch that stage alone with
`--set checkpoint.initialization.<role>.path=/path/to/run/<stage>/checkpoint_model_<step>`.

The final step of every non-final chain stage must be in
`checkpoint.save_steps` or a multiple of `checkpoint.save_every_steps`; the
last step is not saved automatically.

### Without the launcher

A single stage can be run directly with `torchrun`; set the two interpolated
variables and resolve the placeholders yourself:

```bash
export SPARKSTREAMER_RUN_ROOT=/path/to/run SPARKSTREAMER_VALIDATION_ROOT=/path/to/validation
torchrun --nnodes=<N> --node-rank=<i> --nproc-per-node=8 \
  --rdzv-backend=c10d --rdzv-endpoint=<master>:<port> \
  -m sparkstreamer train \
  --config sparkstreamer/configs/<causal-few-rola-d2-cd config>.yaml \
  --set checkpoint.initialization.student.path=/path/to/run/causal-multi-rola-d2-fm/checkpoint_model_<step> \
  --set checkpoint.initialization.cd_teacher.path=/path/to/run/causal-multi-dense-fm/checkpoint_model_<step>
```

Checked-in training and pre-encoding configs under `sparkstreamer/configs/`:

- Pre-encoding: `sparkstreamer/configs/preencode-158f.yaml`
- Training, one per stage: `stage0p5-av.yaml`, `causal-multi-dense-fm.yaml`, `causal-multi-rola-d2-fm.yaml`, `causal-few-rola-d2-cd.yaml`, `causal-few-rola-d2-dmd-cd.yaml`, `causal-few-rola-d2-dmd-cd-sgfplus.yaml`, `causal-few-rola-d2-dmd-cd-sgfplus-extrap.yaml`

## Checkpoints and resume

Each save writes `runtime.output_dir/checkpoint_model_<step:06d>/` with
`adapter.pt` (live trainable weights: LoRA and, when present, RoLA),
`ema.pt` (once the EMA has started), `optimizer.pt`, `scheduler.pt`,
per-rank `rank-state.pt` / `runtime.pt` resume state,
`checkpoint-manifest.json` (contract: family, stage, objective, adapter,
RoLA/SGF+/QAT settings, audio profile) and, last, `COMPLETE.json`. A directory
without `COMPLETE.json` is incomplete and is never read. Schedules:
`checkpoint.save_every_steps` and/or the explicit list `checkpoint.save_steps`.
`checkpoint.save_optimizer` must be `true`.

Two ways to use a checkpoint:

- **Initialization** (`checkpoint.initialization.<role>`: `path`,
  `weight_source: live|ema`, `stage`, and for Stage1 sources
  `stage1_attention: segmented`) starts a new optimization at step 0 from those
  weights. The manifest's family and stage must match `stage`.
- **Resume** (`checkpoint.resume_from`, or the launcher's `--resume`) restores
  weights, optimizer, scheduler, step, EMA, RNG and data-stream state, so the
  resumed run continues the same trajectory. Use the stage's original config
  (the launcher re-resolves it; standalone, use `resolved-config.json`) and
  keep data, topology and `validation.*` unchanged: the frozen validation plan
  key covers the whole `validation` block, so changing it on resume fails.

```bash
bash scripts/sparkstreamer/launch_av_training.sh causal-few-rola-d2-dmd-cd --nodes 4 --run-root /path/to/run \
  --resume /path/to/run/causal-few-rola-d2-dmd-cd/checkpoint_model_<step>
```

On resume the preflight also checks that no future checkpoint target already
exists.

## EMA

`checkpoint.ema` keeps a rank-local FP32 EMA of the trainable parameters
(`ema.py`):

| Key | Meaning |
|---|---|
| `enabled` | Must be `true` for curriculum stages (required by `causal_cd`) |
| `decay` | Validated per stage: Stage0.5 `0.9999`; Stage0.5-AV in [0.5, 0.9999] with `decay ** max_steps <= 0.05`; Stage1 `0.999` (or `0.98` with RoLA); Stage2 `0.99` |
| `start_step` | First step that updates the EMA; checkpoints before it have no `ema.pt` |
| `update_every_steps`, `dtype: float32`, `sharded: true` | Update cadence and storage |
| `device` | `cuda` (default) or `cpu` (host EMA) |

**Host EMA**: `checkpoint.ema.device: cpu` keeps the FP32 shadow in host
memory. The shadow is replicated per rank (LoRA parameters are not sharded),
so on long Stage2 rollouts it can be the difference between fitting and not
fitting the student backward. Storage device is a runtime placement only and is
not part of the resume contract.

The EMA is the stage's averaged model for validation (`validation.passes:
[live, ema]`) and inference. Handoffs inside the chain use live weights; a
short run's EMA mostly still holds its starting point.

## Memory and optimizer state

All of the following are placement-only (the math and checkpoint contracts are
unchanged):

| Key | Effect |
|---|---|
| `train.optimizer.state_device: cpu` | Keep the student's AdamW state (FP32 master + moments, `fp32_master_adamw`) in host memory |
| `train.critic_optimizer.state_device: cpu` | Same for the Stage2 critic |
| `checkpoint.ema.device: cpu` | Host EMA (above) |
| `train.fsdp.frozen_base_shard_size` | Shard the frozen 33B base over the GPUs of a node (`HYBRID_SHARD`); Stage2 requires 8 under the launcher |
| `train.fsdp.activation_checkpointing` | Recompute block activations |
| `train.rola_chunk_checkpoint` | Recompute per RoLA chunk |
| `train.fsdp.activation_input_offload_blocks` | Keep the checkpointed inputs of N (1-50) blocks in pinned host memory (Stage2; Stage1 only with the `stage1_cpu_input_offload_v1` profile) |
| `train.fsdp.cpu_offload_roles` | Stage2: keep frozen `teacher` / `pcm_teacher` base shards on the host between forwards |

Host-resident optimizer states help most after a resume, when restored states
would otherwise land on the GPU before the first backward. SGF+ (stage 6)
roughly doubles the trainable LoRA and its optimizer state per rank; check host
memory per node before launching, and prefer moving state to the host over
changing gradient accumulation (which changes the trajectory).

`train.fsdp.execution_profile: training_cpu_state_v1` is a fixed small-node
profile (4 GPUs, host optimizer state, no prefetch) for single-node
experiments.

`train.diagnostics` (off by default, training only) logs per-parameter-group
gradient norms, parameter change, GPU and host memory peaks, and for
`causal_cd` sampled CD levels.

## Validation during training

Stage1 and Stage2 runs freeze a validation plan at the first validation
(`<stage dir>/validation/frozen-plan.json`: cases, start frames, noise seeds),
balanced across datasets (`validation.balance_by_dataset`). Every later
validation, resume, and offline evaluation with
`scripts/sparkstreamer/eval_checkpoints.py` reuses it, so results are
comparable case by case.

| Key | Meaning |
|---|---|
| `validate_every_steps`, `smoke_step` | Cadence, plus one early smoke validation |
| `sample_count` | Cases; must be a multiple of the DP size (`world_size / sequence_parallel_size`) |
| `passes` | `[live, ema]`; EMA passes are skipped before `checkpoint.ema.start_step` |
| `generate_audio` | Decode and mux audio (required for chunk-causal audio) |
| `history` | KV history for generated videos: `gt` (real latents committed), `self` (generated, as in real inference), `gt_video`, `gt_audio`; a string or a list |
| `eval_sampler` | Multi-step stages: `{name: chunk_euler, num_steps: 29}` |
| `generate_every_validations` | Generate videos only every N validations (losses every time; the final step always generates) |
| `loss_noise_levels` | Noise levels of the held-out flow-matching loss |
| `loss_camera_conditions`, `loss_camera_chunks` | Camera-control probes: loss with `own`, `static`, `reversed`, `stop` cameras on the given chunks |
| `cd` | `causal_cd` metrics (`node_levels`, `pair_levels`, `reference_cases`) |

Defaults in the curriculum: stages 2-4 validate with `history: gt`, stages 5-6
with `self`. A list such as `--set "validation.history=[gt, self]"` produces
one output per weight and history (`step_<n>_live-gt`, `step_<n>_live-self`,
`step_<n>_ema-gt`, `step_<n>_ema-self`) and doubles generation time; with a
single mode the directory stays `step_<n>_live`. Decide before the run starts,
because the plan key covers `validation.*`.

Validation output goes to `runtime.validation_output_dir`, which must support
atomic create-only publication (the launcher probes it). Use a node-local disk
if the shared filesystem does not.

## See also

- [Inference](inference.md): offline evaluation and long-video generation of
  these checkpoints.
- [Deployment](deployment.md): serving the final stages with vLLM-Omni.
- [MiniMax-H3 backend reference](backends/minimax-h3.md): released recipe,
  per-sample audio, chunk-causal audio, joint audio-video DMD.
