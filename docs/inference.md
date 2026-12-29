# Inference

This page covers offline inference of SparkStreamer checkpoints on the
MiniMax-H3 33B base: native inference with `sparkstreamer infer`, checkpoint
evaluation on the frozen validation plan, source-length long videos, QAT replay,
and the unified switchboard `scripts/sparkstreamer/h3_infer.sh` that drives all
of them (and the vLLM-Omni backend) for AV-curriculum checkpoints.

Training and the stage names used below are described in
[Training](training.md). Serving with vLLM-Omni is described in
[Deployment](deployment.md). Plan files and the test-set format are in the
[MiniMax-H3 backend reference](backends/minimax-h3.md#full-length-inference).

## Three ways in

To run the released model, go to [Released weights](#released-weights). The
entries below are for your own training runs.

| Path | Use it for | Entry |
|---|---|---|
| Released weights | The released stage-7 package, vLLM-Omni or native | [Released weights](#released-weights) |
| Native, one config | One checkpoint, one weight source, one history, 158 frames or source length | `sparkstreamer infer --config <infer yaml>` |
| Checkpoint evaluation | Re-running a stage's training validation on saved checkpoints in any weights x history x steps x QAT combination | `scripts/sparkstreamer/eval_checkpoints.py` |
| Unified switchboard | Everything above for AV-curriculum stages 2-7, plus vLLM-Omni, from one set of switches | `scripts/sparkstreamer/h3_infer.sh` |

For checkpoints of your own training runs, `h3_infer.sh` is the recommended
entry: it reads the stage's own `resolved-config.json`, checks that the
requested combination is one the stage was trained for, and then launches the
two lower-level entries.

## Released weights

The release is the **stage 7** model (`causal-few-rola-d2-dmd-cd-sgfplus-extrap`)
at its final step, 600. It is published as
[alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8](https://huggingface.co/alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8). All files sit at the
repository root, so the download directory is itself the checkpoint directory:

```bash
export PKG=/path/to/SparkStreamer-H3-33B-158F-4Step-FP8
# several GPUs: the adapter release at the root (about 8 GB without the EMA copy)
hf download alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8 --local-dir "$PKG" \
  --exclude "merged/*" "ema.pt"
# one 32 GB GPU: add the packed merged transformer (about 52 GiB)
hf download alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8 --local-dir "$PKG" \
  --include "merged/*"
```

The whole repository is about 81 GB: the 56 GB `merged/` and the 16.6 GB
`ema.pt` are only needed for one-GPU serving and EMA comparison.

```
$PKG/                                        # stage 7, step 600
├── COMPLETE.json
├── checkpoint-manifest.json                 # training contract; do not edit (its digest is in COMPLETE.json)
├── adapter.pt                               # live weights: the released model
├── ema.pt                                   # EMA weights, for comparison
├── h3_silence_153_158_170.safetensors       # silence latents of the training data
├── h3_silence_153_158_170.json
├── encoder_contract.json                    # encoder contract of the training data
├── config.json, release.json                # release index
├── README.md, LICENSE, NOTICE, ...          # model card, license and provenance records
└── merged/                                  # one-GPU package: packed merged transformer
    ├── transformer/                         # base + stage-7 LoRA/RoLA merged, MXFP8 codes/scales
    ├── config/sparkstreamer_merged_config.json   # RoLA and audio contract, read by vllm_infer.py
    └── writer/                              # SGF+ writer correction
```

- **Use `live`** (`adapter.pt`): it is the released model. `ema.pt` is included
  for comparison.
- **Use the packaged silence latents and encoder contract.** The model was trained on its own
  pre-encoded data; the silence latents and encoder contract of other data
  (for example SolarWM's) are not guaranteed to match.
- Optimizer, scheduler and critic state are not included, so the package
  cannot resume training (`verify_checkpoint` reports the missing files);
  every inference loader below needs only the four checkpoint files.
- **The MiniMax-H3 base is not in the release.** Convert your own copy of the
  official [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) weights to
  the Diffusers layout with `scripts/sparkstreamer/convert_h3_training_weights.py`
  ([Training](training.md#environment-and-base-weights)); `BASE` below is that
  converted directory.
- **One 32 GB GPU** loads `merged/` (`--merged "$PKG/merged"`), a packed export
  of the same live weights with the base merged in, so it needs only the text
  encoder and VAEs of `BASE`; see
  [Deployment §4.1](deployment.md#41-recipe-a-single-gpu-low-memory-eg-one-32-gb-rtx-5090).
  It needs about 160-180 GiB of host RAM. `merged/README.md` in the repository
  has its own model card.
- The base model and every adapter derived from it are under the
  [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE).

The released model generates a video, with its audio, from a first image, a
camera trajectory and a caption. Inputs are cases of a plan in the
[standalone test set](data-access.md#standalone-test-set) format (see
[Full-length inference](backends/minimax-h3.md#full-length-inference) for how
to write a plan). Set:

```bash
export PKG=/path/to/SparkStreamer-H3-33B-158F-4Step-FP8 BASE=/path/to/converted-MiniMax-H3
export PLAN=/path/to/plan.json TEST_SET=/path/to/test-set WORK=/path/to/work OUT=/path/to/out
CONFIG=sparkstreamer/configs/infer-causal-few-rola-d2-dmd-cd-sgfplus-source-length-sp8.yaml   # SGF+ config, used by stage 7
```

On a four-GPU node use SP4: `--nproc-per-node=4` and
`--set distributed.world_size=4 --set distributed.sequence_parallel_size=4`.

### vLLM-Omni (recommended)

Install the serving environment ([Deployment §2](deployment.md#2-installation)).
`vllm_infer.py` starts from prepared conditions, so first run the native
prepare phase once (text encoding, anchor latent and cameras; no denoising),
then the vLLM rollout:

```bash
# 1. prepare: writes $WORK/cases/<key>/
torchrun --standalone --nproc-per-node=8 -m sparkstreamer infer --config $CONFIG \
  --set model.checkpoint_path=$BASE \
  --set checkpoint.resume_from=$PKG --set checkpoint.weight_source=live \
  --set inference.expected_step=600 --set inference.phase=prepare \
  --set inference.plan=$PLAN --set inference.dataset_root=$TEST_SET --set inference.work_dir=$WORK \
  --set data.silence_latents_path=$PKG/h3_silence_153_158_170.safetensors \
  --set data.encoder_contract_path=$PKG/encoder_contract.json \
  --set runtime.output_dir=$OUT/prepare

# 2. generate on vLLM-Omni (4 GPUs, MXFP8 packed at load time)
export SPARKSTREAMER_QAT_PACK=kernels
export SPARKSTREAMER_VAE_TILING=1 SPARKSTREAMER_VAE_TILES=1 SPARKSTREAMER_VAE_TILES_PIPELINE=1
export SPARKSTREAMER_FAST_VAE_GRAPH=0
torchrun --standalone --nproc-per-node=4 scripts/sparkstreamer/vllm_infer.py \
  --bundle $BASE \
  --checkpoint $PKG --weights live \
  --silence $PKG/h3_silence_153_158_170.safetensors \
  --plan $PLAN --cases $WORK/cases --frames source \
  --tp 4 --sp 1 --quant on --opt on --provider triton \
  --output-dir $OUT/vllm
```

Topologies for other cards and every switch are in
[Deployment §4.2](deployment.md#42-recipe-b-multi-gpu-tensor--sequence-parallel).

### Native

The same config with `inference.phase=all` (the default) prepares and
generates in one launch, on one node:

```bash
torchrun --standalone --nproc-per-node=8 -m sparkstreamer infer --config $CONFIG \
  --set model.checkpoint_path=$BASE \
  --set checkpoint.resume_from=$PKG --set checkpoint.weight_source=live \
  --set inference.expected_step=600 \
  --set inference.plan=$PLAN --set inference.dataset_root=$TEST_SET --set inference.work_dir=$WORK \
  --set data.silence_latents_path=$PKG/h3_silence_153_158_170.safetensors \
  --set data.encoder_contract_path=$PKG/encoder_contract.json \
  --set runtime.output_dir=$OUT/native
```

Outputs per case are `<key>.mp4`, `<key>.wav` and `<key>.av.mp4`
([Long videos](#long-videos-source-length-inference)). `h3_infer.sh` and
`eval_checkpoints.py` work on a training run directory (they read its
`resolved-config.json` and frozen validation plan) and are not used with the
released weights.

## Native inference: `sparkstreamer infer`

```bash
torchrun --standalone --nproc-per-node=<SP size> -m sparkstreamer infer \
  --config sparkstreamer/configs/<infer config>.yaml \
  --set model.checkpoint_path=/path/to/models/MiniMax-H3-diffusers \
  --set checkpoint.resume_from=/path/to/run/<stage>/checkpoint_model_<step> \
  --set checkpoint.weight_source=ema \
  --set runtime.output_dir=/path/to/output
```

Inference configs (`action: infer`) exist for the final stages only, one per
length policy (158-frame clips and source length). Stage 7 has no config of its
own: it is an SGF+ model and uses the SGF+ configs of stage 6 (stage 7 differs
from stage 6 only in training-only keys). Stages 2-4 are sampled with
`h3_infer.sh` / `eval_checkpoints.py` from their run's `resolved-config.json`.
Checked-in inference configs under `sparkstreamer/configs/`:

- `sparkstreamer/configs/infer-causal-few-rola-d2-dmd-cd-158f-sp4.yaml` (Stage 5 SGF, 158 frames, SP4)
- `sparkstreamer/configs/infer-causal-few-rola-d2-dmd-cd-sgfplus-158f-sp4.yaml` (Stages 6–7 SGF+, 158 frames, SP4)
- `sparkstreamer/configs/infer-causal-few-rola-d2-dmd-cd-source-length-sp8.yaml` (Stage 5 SGF, source length, SP8)
- `sparkstreamer/configs/infer-causal-few-rola-d2-dmd-cd-sgfplus-source-length-sp8.yaml` (Stages 6–7 SGF+, source length, SP8)

An inference config must describe the model the checkpoint was trained as:
`model.rola` (including `dense_chunks`), `model.adapter`, `model.sgf_plus`,
the audio layout keys (`train.audio_layout`, `train.audio_lag_latents`,
`train.audio_window_rule`, `train.audio_tail`), timestep shifts, and
`train.num_denoising_steps`. The checkpoint manifest is compared at load and a
mismatch is an error (for example an SGF+ checkpoint under a config without
`model.sgf_plus`). Chunk-causal audio inference requires
`validation.generate_audio: true`.

Checkpoint selection:

| Key | Meaning |
|---|---|
| `checkpoint.resume_from` | The `checkpoint_model_<step>` directory to sample (must hold `COMPLETE.json`) |
| `checkpoint.weight_source` | `live` (trained adapter, `adapter.pt`) or `ema` (`ema.pt`) |
| `checkpoint.cross_generation_eval` | `true` to evaluate av1-trained weights on a v1 test set or the reverse |

`sparkstreamer infer` generates one weight source with one KV history per
launch, on the cases of `validation.*` (selection seed, noise seed,
`sample_count`). Outputs go to `runtime.output_dir` with `resolved-config.json`,
`launch-manifest.json` and `run-result.json`.

### Live vs EMA

Every curriculum checkpoint stores the live adapter; the EMA (`ema.pt`) exists
only from `checkpoint.ema.start_step` on. Live is what the next stage was
trained from, and the live weights of stage 7 at its final step are the
released model; EMA is the averaged model, worth comparing. Evaluate both: `h3_infer.sh` and `eval_checkpoints.py` default to
`live ema` and skip EMA for checkpoints saved before the EMA started.

### History modes

The KV history is what each chunk is conditioned on:

| Mode | History committed after each chunk |
|---|---|
| `gt` | The real video and audio latents (teacher-forced, as stages 2-4 train) |
| `self` | What the model generated (real autoregressive inference) |
| `gt_video` | Real video latents, generated audio |
| `gt_audio` | Real audio latents (when the sample has audio), generated video |

`self` is the only meaningful history for deployment and the only history of a
long video (nothing real exists past the first clip). `gt` isolates per-chunk
quality from error accumulation. Defaults follow each stage's
`validation.history`: `gt` for stages 2-4, `self` for stages 5-7.

### Samplers and steps

| Stage | Sampler | Steps |
|---|---|---|
| 2, 3 (`flow_matching`) | `chunk_euler`: N Euler steps per chunk (video shift 12, audio shift 3) | `validation.eval_sampler.num_steps` (29 = H3's 30-point grid); any of 2-64 for evaluation |
| 4 (`causal_cd`) | Four-step SGF sampler | 4 only |
| 5, 6 (SGF / SGF+) | Four-step SGF sampler | 4 only |

### Quantization replay

Quantization is trained (`train.qat`, see
[Training: MXFP8 QAT](training.md#mxfp8-quantization-aware-training-stages-5-to-7)),
never applied after the fact. At inference:

| `inference.qat` | Behaviour |
|---|---|
| `checkpoint` (default) | Fake-quantize exactly as recorded in the checkpoint's `checkpoint-manifest.json` (`train.qat`); BF16 if the checkpoint was trained without QAT |
| `off` | BF16, also for a QAT-trained checkpoint |

Any other value (including preset names or format mappings) is rejected. For
SGF+ only the merged denoiser weights are quantized; the writer correction
stays BF16, as in training. With quantization off, the installed quantizer is
bit-identical to not installing it. Fast quantized GEMM kernels for serving are
covered in [Deployment](deployment.md).

### `inference.use_rola`

`inference.use_rola` (default `true`) is read by the source-length path
(`full_inference.py`): `false` runs the student's rollout with dense attention
instead of RoLA, keeping the same RoLA-trained weights. It is a diagnostic for
the effect of sparse attention on a long video; the trained model expects
RoLA. The 158-frame paths always run the attention the stage was trained with.

## Long videos: source-length inference

Stages 5, 6 and 7 can generate the whole length of a source video, with audio
produced chunk by chunk together with the video
(`inference.length_policy: source`, `backends/minimax_h3/full_inference.py`).
By default each chunk is computed exactly as in the 158-frame rollout (KV window of the 5
most recent clean chunks, window-local positions, audio `time_trim`); at 158
frames the result is bit-identical to the 158-frame sampler.

```yaml
inference:
  length_policy: source       # fixed (default) | source
  fps_policy: source          # required for source
  plan: /path/to/test-plan.json
  dataset_root: /path/to/test-set
  work_dir: /path/to/source-length-cache   # condition cache
  expected_step: <step of checkpoint.resume_from>
  phase: all                  # all | prepare | generate
  stream_decode: true         # recommended for long videos
  save_latents: false
checkpoint:
  resume_from: /path/to/run/causal-few-rola-d2-dmd-cd-sgfplus/checkpoint_model_<step>
  weight_source: ema          # must be explicit: live or ema
```

- Source-length inference is for SGF checkpoints only (curriculum stages 5-7;
  the code calls this trainer `stage2`) and requires an explicit
  `checkpoint.weight_source` and a positive `inference.expected_step`.
- `phase: prepare` only writes the condition cache under `work_dir`;
  `generate` reuses it. The cache does not depend on `model.rola` or
  `model.sgf_plus`, so SGF and SGF+ runs can share it; result caches include
  the model identity and are never mixed.
- The default schedule uses one sequence-parallel group per node:
  `distributed.world_size = distributed.sequence_parallel_size` = GPUs per node
  (4 or 8). The frozen base is sharded over the node
  (`train.fsdp.frozen_base_shard_size`); loading still materializes the base
  per GPU before sharding, so GPUs need room for it.
- Outputs per case: `<key>.mp4` (exported fps, silent), `<key>.wav`, and
  `<key>.av.mp4` (the same frames on H3's 24 fps clock with an AAC track);
  `save_latents: true` also stores video and audio latents.
- Enable `inference.stream_decode` for long inputs; without it rank 0 decodes
  the whole video at once.

Reference 20 s (481-frame, 29-chunk, 1344x768 @ 24 fps) per-chunk serving timings via vLLM-Omni:

- **4x H800 GPUs (Stage 7 release candidate, FP8 + TMA):** **1.14 s/chunk** DiT (33.0 s total, 14.6 fps; 22.0x in DiT time vs. 50-step native H3 BF16 at 726.9 s on the same GPUs), 62.8 GiB/GPU peak.
- **4x RTX 5090 (Stage 5 MXFP8, GPU KV + serial tile VAE):** **2.76 s/chunk** average DiT (**2.83 s/chunk** flat steady state across chunks 7–29) and **0.44 s/chunk** video VAE, **96.62 s** end to end (5.70 s first video pixels; 23.3x end to end vs. 50-step native H3 BF16 at 2,250 s on the same GPUs), 31.06 GiB/GPU peak (803 MiB headroom).

See [Deployment](deployment.md#94-performance) for full breakdowns and 158-frame results.

### StepRelay

[StepRelay](https://github.com/MelonGroup-MM/StepRelay) is an experimental,
training-free schedule for **native source-length AV inference** with the
four-step SGF or SGF+ student (stages 5–7, self history). It is off by default.
After the first clean audio-video prediction is re-encoded, the next chunk
can start on another group of GPUs. Later steps read refreshed KV entries
from the five-chunk history window. See the [paper](https://arxiv.org/abs/2612.41961).

Install the optional scheduler in the native inference environment.

```bash
python -m pip install 'steprelay-video @ git+https://github.com/MelonGroup-MM/StepRelay.git@v0.8.2#subdirectory=steprelay'
```

For the released weights, use the variables from [Released weights](#released-weights).
This example splits eight GPUs into two pipeline stages of four GPUs each.

```bash
torchrun --standalone --nnodes=1 --node-rank=0 --nproc-per-node=8 -m sparkstreamer infer --config "$CONFIG" \
  --set model.checkpoint_path="$BASE" \
  --set checkpoint.resume_from="$PKG" --set checkpoint.weight_source=live \
  --set inference.expected_step=600 --set inference.steprelay_stages=2 \
  --set distributed.world_size=8 --set distributed.sequence_parallel_size=4 \
  --set inference.plan="$PLAN" --set inference.dataset_root="$TEST_SET" --set inference.work_dir="$WORK" \
  --set data.silence_latents_path="$PKG/h3_silence_153_158_170.safetensors" \
  --set data.encoder_contract_path="$PKG/encoder_contract.json" \
  --set runtime.output_dir="$OUT/steprelay-2-sp4"
```

For training runs, add `BACKEND=native FRAMES=source NPROC=8 STEPRELAY_STAGES=2`
to the existing `h3_infer.sh` command. The launcher derives the group size
and writes results to a separate directory. Use `DRY_RUN=1` to inspect it.

- Choose 2, 3 or 4 stages on one node. The GPU count must equal the number of
  stages times the SP size (1, 2, 4 or 8). Each stage holds a model replica
  sharded within its own group. If set, `train.fsdp.frozen_base_shard_size`
  must equal the SP size. With SP1 the full 33B replica and its KV cache
  can exceed 80 GiB per GPU even with native fake quantization.
- Extra writer passes and inter-stage KV transfers cost memory and time.
  Benchmark against the default on the same hardware and compare both audio
  and video with matched seeds. Later chunks can differ from standard decoding.
  The vLLM-Omni timings above do not measure StepRelay.
- To restore the default, omit the option or set it to 1 and restore the
  single SP group. Fixed-length inference, training and vLLM-Omni are unchanged.

## Checkpoint evaluation: `eval_checkpoints.py`

`scripts/sparkstreamer/eval_checkpoints.py` re-runs a stage's training validation
on saved checkpoints of stages 2-7: same frozen plan (cases and noise seeds),
same sampler, jointly decoded audio. The base model and the cases are loaded
once; each checkpoint and weight source once.

```bash
torchrun --standalone --nproc-per-node=8 scripts/sparkstreamer/eval_checkpoints.py \
  --config /path/to/run/causal-multi-rola-d2-fm/resolved-config.json \
  --checkpoint /path/to/run/causal-multi-rola-d2-fm/checkpoint_model_<step-a> \
  --checkpoint /path/to/run/causal-multi-rola-d2-fm/checkpoint_model_<step-b> \
  --weights live ema --history gt self --sample-count 8 \
  --output-dir /path/to/run/causal-multi-rola-d2-fm/offline-eval
```

| Flag | Meaning | Default |
|---|---|---|
| `--config` | The stage's training config (use its `resolved-config.json`) | required |
| `--checkpoint` | Checkpoint directory; repeatable | required |
| `--output-dir` | Root of `<checkpoint>/<weights>-<history>-<N>step[-qat]/` | required |
| `--weights` | `live` and/or `ema` | `live ema` |
| `--history` | `gt`, `self`, `gt_video`, `gt_audio`; several allowed | the config's `validation.history` |
| `--steps` | Euler steps per chunk, stages 2-3 only (2-64) | the config's |
| `--qat` | `auto`, `off`, `on`; `off on` runs both | `auto` |
| `--sample-count` | Cases from the frozen plan | 4 |
| `--plan` | Frozen plan | `<stage dir>/validation/frozen-plan.json` |
| `--noise-seed-offset` | Added to each case's noise seed; non-zero adds `-seed+K` to the run name | 0 |
| `--training-shards` | Logical DP size of the training that froze the plan | `world_size / sequence_parallel_size` of the config |
| `--staging-root` | Node-local staging for create-only publication | unset |
| `--fsdp-frozen-base-shard-size` | Frozen-base shard size | config |
| `--export-vllm-cases`, `--prepare-only` | Export frozen conditions and GT for vLLM parity, without sampling | - |
| `--set` | Config overrides (do not use it for `validation.*`, which changes the plan key) | - |

`--qat auto` samples a QAT-trained checkpoint fake-quantized and any other in
BF16, exactly as its training validation did; `on` skips checkpoints trained
without QAT and is refused for stage 4. All QAT checkpoints in one launch must
share one QAT setting. Finished runs (with `COMPLETE.json`) are skipped on
re-launch; move partial run directories away first. CrossDistill checkpoints
are not supported. If the output directory cannot publish create-only
directories (some shared filesystems), set `--staging-root` (or
`SPARKSTREAMER_INFER_STAGING_ROOT`) to a node-local path.

## Unified entry: `h3_infer.sh`

```bash
# Print the resolved settings and commands only (no GPU)
bash scripts/sparkstreamer/h3_infer.sh STAGE=5 RUN_ROOT=/path/to/run QUANT=both HISTORY="gt self" DRY_RUN=1
# Two stage-3 checkpoints with 8 Euler steps per chunk
bash scripts/sparkstreamer/h3_infer.sh STAGE=3 RUN_ROOT=/path/to/run CKPT="<step-a> <step-b>" STEPS=8
# Stage-6 long videos: every checkpoint x live/ema
bash scripts/sparkstreamer/h3_infer.sh STAGE=6 RUN_ROOT=/path/to/run FRAMES=source \
  TEST_PLAN=/path/to/test-plan.json TEST_SET_ROOT=/path/to/test-set
```

Switches are `KEY=VALUE` arguments or environment variables. The rules live in
`sparkstreamer/backends/minimax_h3/infer_settings.py` (no torch
import, so `DRY_RUN=1` runs anywhere). It prints every switch with the value
chosen and why, the settings fixed by training (sampler, RoLA, LoRA rank,
SGF+, audio layout, resolution), and the launch commands. Python is `$PYTHON`,
else `$SPARKSTREAMER_TRAIN_ENV/bin/python`, else `python` on `PATH`; `torchrun`
is taken from the same directory unless `TORCHRUN` is set.

### Stages

| `STAGE` | Stage directory | Kind |
|---|---|---|
| `2` | `causal-multi-dense-fm` | Multi-step flow matching, dense |
| `3` | `causal-multi-rola-d2-fm` | Multi-step flow matching, RoLA (first 2 chunks dense) |
| `4` | `causal-few-rola-d2-cd` | Causal CD, four-step SGF sampler |
| `5` | `causal-few-rola-d2-dmd-cd` | SGF (DMD) + QAT, four steps, self history (final) |
| `6` | `causal-few-rola-d2-dmd-cd-sgfplus` | SGF+ + QAT (final) |
| `7` | `causal-few-rola-d2-dmd-cd-sgfplus-extrap` | Stage 6 + mixed-length rollouts: the released model (final; uses the stage-6 inference configs) |

The stage directory is `<RUN_ROOT>/<stage directory>` (or `STAGE_DIR`). Its
`resolved-config.json` (or `CONFIG`) must be a config of that stage, otherwise
the run stops.

### Switches

| Switch | Values | Default | Notes |
|---|---|---|---|
| `STAGE` | `2` `3` `4` `5` `6` `7` | required | |
| `RUN_ROOT` / `STAGE_DIR` | path | - | One of them is required |
| `CONFIG` | path | `<stage dir>/resolved-config.json` | The stage's training config |
| `CKPT` | `last`, `all`, steps (`"206 412"`), checkpoint dirs | `last` | Only directories with `COMPLETE.json` |
| `WEIGHTS` | `live`, `ema`, or both | `live ema` | EMA skipped before `checkpoint.ema.start_step` |
| `HISTORY` | `gt`, `self`, `gt_video`, `gt_audio`; one or several | the stage's | Long video: `self` only |
| `STEPS` | 2-64 | the stage's (29) | Stages 2-3 only |
| `QUANT` | `auto`, `off`, `on`, `both` | `auto` (as trained) | `on` / `both` only for stages 5 to 7 and only for QAT-trained checkpoints (others are skipped); stages 2-4 accept `auto` / `off` |
| `BACKEND` | `auto`, `native`, `vllm` | `auto` (= `native`) | `native`: every stage; `vllm`: final stages 5/6/7 (long-video path) and stages 2-7 with `VLLM_CASES` (158-frame parity; stage 7 is served as the SGF+ form of stage 6) |
| `OPT` | `off`, `on` | `off` | vLLM optimisation bundle; requires `BACKEND=vllm` and stage 5/6/7 |
| `FRAMES` | `158`, `source` | `158` | `source` = whole source length, stages 5/6/7 only |
| `SAMPLES` | integer | 8 | 158 frames: cases from the frozen plan |
| `PLAN` | path | `<stage dir>/validation/frozen-plan.json` | 158 frames |
| `SEED_OFFSET` | integer | 0 | 158 frames; 0 = the training validation's noise |
| `TRAINING_SHARDS` | integer | training `world_size / SP` | 158 frames: logical DP size that froze the plan |
| `TEST_PLAN`, `TEST_SET_ROOT` | paths | - | Source length: long-video plan and dataset root |
| `SEED` | integer | config's (42) | Source length: noise seed of plan rows without their own |
| `STREAM_DECODE` | `auto`, `0`, `1` | `auto` | Source length; `auto` turns it on above 960 frames (required there) |
| `SAVE_LATENTS` | `0`, `1` | `0` | Source length |
| `WORK_DIR` | path | `<OUT>/condition-cache` | Source length: condition cache |
| `BASE_MODEL`, `DATA_ROOT` | paths | the run's | Override `model.checkpoint_path` / data roots |
| `NPROC` | integer | 8 | GPUs on this node |
| `STEPRELAY_STAGES` | 1, 2, 3 or 4 | 1 (off) | [StepRelay](#steprelay) pipeline stages for native source-length AV inference |
| `SHARD` | integer | `NPROC` by default | GPUs per frozen-base shard group. With StepRelay use `NPROC / STEPRELAY_STAGES` |
| `OUT` | path | `<stage dir>/offline-eval` (158), `<stage dir>/long-video` (source) | Output root |
| `STAGING` | path | unset | Node-local staging for create-only publication |
| `MACHINE` | `default`, `a100` | `default` | Launch environment: `default` sets the same TF32/NCCL/allocator variables as the training launcher; `a100` adds the NCCL and allocator limits used on 4-GPU A100 nodes |
| `TORCHRUN` | path | `torchrun` | |
| `SETS` | `"a.b=1; c=2"` | - | Extra config overrides, `;`-separated |
| `DRY_RUN` | `0`, `1` | `0` | Print settings and commands only |
| `TP`, `SP` | integers, `TP x SP = NPROC` | `TP = NPROC/2` | vLLM only; TP x SP must divide the 56 attention heads |
| `VLLM_PYTHON`, `VLLM_TORCHRUN` | paths | `python`; `torchrun` beside `VLLM_PYTHON` | vLLM only: the vLLM-Omni environment |
| `ROLA_PROVIDER` | `auto`, `triton`, `flashinfer`, `torch` | `auto` | vLLM only |
| `VLLM_CASES` | path | - | vLLM 158-frame parity: directory exported with `eval_checkpoints.py --prepare-only --export-vllm-cases` |

Switches of the wrong path are refused rather than ignored (for example
`TEST_PLAN` with `FRAMES=158`, `STEPS` for stages 4-6, `TP` with
`BACKEND=native`).

### What it runs

- `FRAMES=158`: one `eval_checkpoints.py` launch covering all selected
  checkpoints, weights, histories and QAT modes (`QUANT=both` maps to
  `--qat off on`).
- `FRAMES=source`: one `sparkstreamer infer` launch per checkpoint x weight x
  QAT mode, from the stage's source-length template config with
  `checkpoint.resume_from`, `checkpoint.weight_source`,
  `inference.expected_step`, `inference.plan`, `inference.dataset_root`,
  `inference.work_dir`, `inference.qat` (`checkpoint` or `off`),
  `inference.stream_decode`, `inference.save_latents`, the node's SP size and
  shard size set from the switches. Before launching, the template is compared
  with the run's training config on `model.rola`, `model.adapter`,
  `model.sgf_plus`, `model.student_rope_mode`,
  `model.camera_translation_transform`, the audio layout keys, timestep shifts,
  `train.num_denoising_steps` and `train.keyframe_noise_augmentation`; any
  difference stops the run.
- QAT-on runs are named with a `-qat` suffix; combinations the checkpoint was
  not trained for are listed as `skip` with the reason.

## Native vs vLLM-Omni

`BACKEND=vllm` runs the same cases through vLLM-Omni with the SparkStreamer
plugin (`scripts/sparkstreamer/vllm_infer.py`), so outputs of the two backends can
be compared case by case:

- **Final stages, TEST_PLAN cases** (`STAGE=5|6|7 BACKEND=vllm`): whole source
  length (`FRAMES=source`) or the first 158 frames, live and/or EMA, self
  history, tensor x Ulysses parallel over the node (`TP`, `SP`). The native
  prepare phase first writes the condition cache that native long-video runs
  also use, so both backends start each case from identical conditions.
  `QUANT` replays the checkpoint's QAT as in native inference; `OPT=on` adds
  the vLLM fast path and fused kernels.
- **158-frame parity, stages 2-7**: export the frozen validation conditions and
  GT once with native
  `eval_checkpoints.py --prepare-only --export-vllm-cases /path/to/cases`,
  then run `h3_infer.sh STAGE=<n> BACKEND=vllm VLLM_CASES=/path/to/cases`.
  Outputs go to `<stage dir>/vllm-eval` by default.

A typical comparison:

```bash
# Native reference
bash scripts/sparkstreamer/h3_infer.sh STAGE=6 RUN_ROOT=/path/to/run WEIGHTS=ema FRAMES=source \
  TEST_PLAN=/path/to/test-plan.json TEST_SET_ROOT=/path/to/test-set
# vLLM-Omni, same cases and conditions
bash scripts/sparkstreamer/h3_infer.sh STAGE=6 RUN_ROOT=/path/to/run WEIGHTS=ema FRAMES=source BACKEND=vllm \
  TEST_PLAN=/path/to/test-plan.json TEST_SET_ROOT=/path/to/test-set \
  VLLM_PYTHON=/path/to/vllm-env/bin/python TP=4 SP=2
```

Installing the vLLM-Omni environment, serving deployment, RoLA providers,
quantized kernels and the optimisation flags are covered in
[Deployment](deployment.md).

Parity and throughput summary for the vLLM-Omni serving path (see [Deployment](deployment.md#94-performance) for full tables):

- **Numerical parity:** Repeated runs produce bit-identical latent/pixel SHA-256 digests; the Triton block-sparse kernel at `topk=1` matches dense attention to 0.31% per operation; MXFP8 quantization measures 3.78% relative RMS (4.48% on the Hopper FP8 fast path).
- **Throughput (1344x768 @ 24 fps, stereo audio):** The four-GPU Hopper test system (Stage 7) finishes 20 s (481 frames) DiT in **33.0 s** (14.6 fps; 22.0x over 50-step native H3 BF16 DiT at 726.9 s); 4x RTX 5090 (Stage 5) finishes 20 s end to end in **96.62 s** (23.3x over 50-step native H3 BF16 end to end at 2,250 s; 25.0x in DiT, 79.98 s vs. 2,000 s) and 6.6 s (158 frames) in **30.65 s** (2.70x over a 4-step BF16 run at 82.8 s); 1x RTX 5090 finishes 6.6 s in **126.7 s** within 29.1 GiB.

## Troubleshooting

| Symptom | Cause |
|---|---|
| `... is a stage-<k> config, not stage <n>` | `STAGE` does not match the stage directory or `CONFIG` |
| `no complete checkpoint_model_* under ...` | No checkpoint with `COMPLETE.json` yet |
| `complete logical-DP waves` | `TRAINING_SHARDS` / `--training-shards` differs from the DP size that froze the plan |
| plan key mismatch | `validation.*` was changed with `--set`/`SETS`; use the switches instead |
| `cannot publish create-only directories` | Output on a filesystem without atomic create-only publication; set `STAGING` |
| `<template> differs from the run's training config` | Source-length template disagrees with the training config; fix the template, not the check |
| `inference.qat must be checkpoint (as trained) or off` | Post-training quantization is not supported; train with `train.qat` |
