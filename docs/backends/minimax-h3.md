# MiniMax-H3

`minimax_h3` is SparkStreamer's only backend. On top of the upstream SolarWM
H3 trainer it adds per-sample audio latents, chunk-causal audio, joint
audio-video DMD, RoLA sparse attention, MXFP8 QAT and the seven-stage AV
curriculum. Training and fixed 158-frame inference use
[preencoded data](../latent-wds.md); the final stages also support
source-length inference from a first image and a camera trajectory.

This page is the backend reference: data formats, audio options and the
stage chain. Step-by-step commands are in [Training](../training.md) (the
multi-node launcher), [Inference](../inference.md) (`h3_infer.sh` and
`sparkstreamer infer`) and [Deployment](../deployment.md).

The upstream SolarWM video-only recipe (Stage0.5 / Stage1 / Stage2 configs and
its `SolarWM-h3-33B-*` weight packages) is not shipped with this repository;
those packages use the pre-rename `solarwm` format and do not match the AV
curriculum configs here.

The released stage-7 model (live adapter, step 600) is
[alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8](https://huggingface.co/alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8)
(MiniMax H3 Community License); download commands are in
[Released weights](../inference.md#released-weights). The converted base
Diffusers bundle is not released; prepare it locally as described in
[Training](../training.md#environment-and-base-weights).

## Setup

Activate the trainer environment from
[Runtime environments](../environments/README.md), then set the paths used on
this page:

```bash
export REPO_ROOT=/path/to/SparkDiffusion
export H3_BASE=/path/to/models/MiniMax-H3-diffusers     # Diffusers bundle of the H3 base
export DATA_ROOT=/path/to/data                       # preencoded index / transport root
export OUTPUT_ROOT=/path/to/outputs
cd "$REPO_ROOT"
```

Multi-node commands also need `NNODES`, `NODE_RANK` (set separately on each
node), `MASTER_ADDR` and `MASTER_PORT`.

## Training

Train the AV curriculum with `scripts/sparkstreamer/launch_av_training.sh`
(stage 1 `stage0p5-av`, then `all-a` for stages 2-7). Run it with `--check`
first; it resolves every stage config and probes the paths without starting a
job. Topologies, hand-off between stages and per-stage settings are in
[Training](../training.md#launching).

## Resume training

Use the original resolved configuration and a complete training checkpoint:

```bash
export H3_PREVIOUS_RUN="$OUTPUT_ROOT/<stage>"

torchrun --nnodes="$NNODES" --node-rank="$NODE_RANK" --nproc-per-node=8 \
  --rdzv-backend=c10d --rdzv-endpoint="$MASTER_ADDR:$MASTER_PORT" \
  -m sparkstreamer train \
  --config "$H3_PREVIOUS_RUN/resolved-config.json" \
  --set checkpoint.resume_from="$H3_PREVIOUS_RUN/checkpoint_model_000200" \
  --set runtime.output_dir="$OUTPUT_ROOT/<stage>-resumed"
```

## Inference

Inference configs exist for the final stages:
`sparkstreamer/configs/infer-causal-few-rola-d2-dmd-cd-158f-sp4.yaml` (plain SGF, stage 5)
and `sparkstreamer/configs/infer-causal-few-rola-d2-dmd-cd-sgfplus-158f-sp4.yaml` (SGF+,
stages 6 and 7), each with a `-source-length-sp8` variant. For curriculum
checkpoints, `scripts/sparkstreamer/h3_infer.sh` picks the matching config and
checks the combination; see [Inference](../inference.md).

### Full-length inference

Generate each test video at its original length and frame rate from its first
image and camera trajectory (`FRAMES=source` in `h3_infer.sh`, or the
`-source-length-sp8` configs with `sparkstreamer infer`). Download the
[standalone test set](../data-access.md#standalone-test-set) first and set
`TEST_ROOT` to its directory.

Create a one-case plan from its index; select more complete rows for a larger run:

```bash
export H3_TEST_PLAN="$OUTPUT_ROOT/h3-test-plan.json"
python - <<'PY'
import gzip
import json
import os
from pathlib import Path

index = Path(os.environ["TEST_ROOT"]) / "indexes/all.jsonl.gz"
with gzip.open(index, "rt") as handle:
    rows = [next(json.loads(line) for line in handle if line.strip())]
plan = Path(os.environ["H3_TEST_PLAN"])
plan.parent.mkdir(parents=True, exist_ok=True)
plan.write_text(json.dumps(rows, indent=2) + "\n")
PY
```

Pass the plan as `TEST_PLAN="$H3_TEST_PLAN" TEST_SET_ROOT="$TEST_ROOT"` to
`h3_infer.sh` (or `inference.plan` / `inference.dataset_root` to
`sparkstreamer infer`). The dataset root can be a local path or a `gs://` URI.

Keep every selected row intact. The reader uses these index fields:

| Fields | Meaning |
|---|---|
| `sample_id`, `key`, `dataset` | Sample identity; each `key` must be unique in the plan |
| `num_frames`, `fps`, `height`, `width`, `caption` | Source geometry, playback rate, and prompt |
| `shard`, `shard_size` | Archive path relative to the dataset root and its byte size |
| `video_member`, `camera_member`, `intrinsics_member`, `manifest_member` | Member paths within the archive |
| `shard_generation` | Also required for GCS inputs |

The camera member contains absolute `c2w` matrices, one per source frame;
intrinsics use the source image coordinates. Results include videos, comparison
previews and FPS measurements. For videos longer than 960 frames, add
`--set inference.stream_decode=true`.

## Optional preencoding

To prepare a new latent generation from [raw-WDS](../data-access.md). For
your own clips rather than the released corpus, first build the raw-WDS tree
with the [private data pipeline](../private-data.md):

```bash
torchrun --standalone --nproc-per-node=8 -m sparkstreamer preencode \
  --config sparkstreamer/configs/preencode-158f.yaml \
  --set model.checkpoint_path="$H3_BASE" \
  --set data.index_root="$DATA_ROOT" \
  --set data.transport.root="$DATA_ROOT" \
  --set preencode.output_root="$OUTPUT_ROOT/preencoded/<generation>" \
  --set runtime.output_dir="$OUTPUT_ROOT/h3-preencode-158f"
```

### Per-sample audio (`h3.158f.av1`)

The released generation, `h3.158f.v1`, stores no audio: every stage conditions
on one shared encoded-silence artifact. `h3.158f.av1` keeps every v1 tensor and
adds, per sample:

| Tensor | Shape | dtype | Meaning |
|---|---|---|---|
| `audio_latents` | `[2,32,263]` | BF16 | AudioVAE latents of this training window |
| `audio_present` | scalar | uint8 | `1` real audio; `0` no audio, `audio_latents` holds the shared silence bit-for-bit |

The encoder contract records the encoding in `extras.audio_encoding_profile`:
AudioVAE posterior mode, `latents_mean_std` normalization, FP32 weights with
TF32 disabled for matmuls and cuDNN (real windows and the silence alike), 32
kHz, hop 800, left/right channels encoded as a batch, no loudness
normalization, and one independent encode of exactly `263 * 800` samples per
training window. The AudioVAE encoder attends causally over its whole input, so
a window must never be sliced from a longer encode.

**Producing it.** Set `--set preencode.format_version=h3.158f.av1`. Raw index
rows may carry `audio_member` (a 32 kHz mono or stereo WAV whose sample 0 aligns
with frame 0) and optionally `audio_sample_offset`/`audio_latents`. Before any
encode, a preflight reads each WAV header and member length and rejects, listing
every bad row:

- sources that are not a known 24 fps (row `fps`, else the manifest's
  `video.fps`, within 1e-3), since frames are never retimed;
- starts off the three-frame grid (offset `start_frame * 4000 / 3`), index
  offsets or latent counts that disagree, non-32 kHz or non-mono/stereo audio;
- windows more than 800 samples short of `[offset, offset + 263 * 800)`
  (shorter tails are zero-padded and recorded as `right_pad_samples`);
- streamed WAVs (data size `0xFFFFFFFF`), RF64/BW64 and missing members;
- rows that set `audio_sample_offset`/`audio_latents` without a member, and an
  index with no audio member at all (unless `preencode.allow_silent_corpus:
  true`). Other rows without `audio_member` become `audio_present=0`.

The av1 preencode loads the AudioVAE in FP32, and every rank stores rank zero's
published silence. Each sample manifest records the window (offset, padding,
channel policy such as `mono_duplicated_to_stereo`, source fps), its RMS level
in dBFS (`rms_dbfs`, plus `lufs` with `pyloudnorm`; never normalized), and
`audio_mono`: identical waveform channels, or latent channels within 1e-2
relative L2. Latents of real audio are only ever compared with that tolerance
(re-encoding at another batch size moves them by up to ~3e-4); the shared
silence is compared bit for bit.

**Training on it.** Set `data.preencode_version: h3.158f.av1` (Stage0.5, or
Stage1-R with chunk-causal audio, below) and point `data.silence_latents_path` at the preencode output's own
`silence/h3-silence-158f.safetensors`. The released `h3_silence_153_158_170`
file is a different encode; the contract records the digest of the silence
stored in `audio_present=0` rows and startup rejects any other file.

`train.audio_condition` selects what the audio rows are conditioned on (training
validation uses the same condition and records it in provenance):

- `data` (av1 default): each sample's stored latents, i.e. its real audio, or
  the silence when `audio_present=0`. This changes the video objective even at
  `audio_loss_weight: 0` (audio as a condition only).
- `silence` (the only value for v1): every sample conditions on the shared
  silence; with `audio_loss_weight: 0` this is bit-identical to the released
  objective, also on av1 data.

`train.audio_loss_weight > 0` requires `audio_condition: data`. The audio flow
loss is multiplied by `audio_present`, so silent samples still condition on
silence but add no audio loss; the logged `audio_flow_matching` is the mean over
the step's samples with audio. To continue from the released Stage0.5 adapter
instead of a fresh LoRA, add `checkpoint.initialization.student: {path:
<Stage0.5 package>, weight_source: ema, stage: stage0p5}`; only the LoRA
weights are loaded (use `checkpoint.resume_from` for an exact resume).

**Stage0.5-AV with a free schedule.** The released Stage0.5 recipe is pinned
(LR 1e-4, warmup 500, GA 1, EMA 0.9999), which suits runs of the released
length (about 10500 steps of 128 samples); an audio-aware Stage0.5 on the
released schedule needs no extra key. For much shorter runs one of two
mutually exclusive keys frees the schedule:

- `train.stage0p5_av_scratch: true`: a fresh LoRA on the H3 base, as the
  released Stage0.5 started, so `checkpoint.initialization` must be absent.
  `sparkstreamer/configs/stage0p5-av.yaml` (24 GPUs) uses it:
  400 steps, GA 4, batch 48, LR 1.0e-4, warmup 20, `min_lr_ratio` 0.1, EMA 0.99;
- `train.stage0p5_av_finetune: true`: a short continuation of a Stage0.5
  adapter named by `checkpoint.initialization.student` (e.g. the released EMA
  at LR 3.0e-5, EMA 0.985).

Both share these rules:

- av1 data, `audio_condition: data` and `audio_loss_weight > 0`;
- learning rate in (0, 1e-4], integer warmup in `[0, max_steps)`, explicit
  `min_lr_ratio` in [0, 1], GA at most 64 (the CPU-state profile keeps global
  batch 2, so GA 1 on 4xA100); betas, epsilon, weight decay and clipping stay
  at the released values;
- EMA decay in [0.5, 0.9999] with `decay**max_steps <= 0.05`: the EMA starts
  at the starting adapter (the warm start, or the fresh LoRA, i.e. the bare
  base) without bias correction, so 0.9999 over 400 steps would still be 96%
  that start. A window of about a quarter of the run, `d = 1 - 4/N`, leaves
  e^-4 = 0.018 (400/1000/2000 steps: 0.99/0.996/0.998);
- the keys are rejected anywhere but Stage0.5 training, even as `false`, since
  Stage1/Stage2 contracts record the whole train section. Absent or `false`
  keeps every released pin, and the Stage0.5 contract is unchanged;
- the contract records `resume_semantics.stage0p5_av_scratch` or
  `.stage0p5_av_finetune` (version, GA, EMA decay and start), so an exact
  resume cannot change them. Inference views drop `resume_semantics`, so the
  checkpoint loads like any Stage0.5 package;
- a downstream EMA read of such a checkpoint is refused while
  `decay**num_updates > 0.05`. Stage1-AV students, Stage2 teachers and critics
  read it as EMA only, so at 0.99 use step 299 or later; inference may read
  `live` from earlier checkpoints.

Dense Stage1-AV (segmented, chunk-causal audio, no RoLA) may start from such a
Stage0.5(-AV) EMA (`checkpoint.initialization.student.stage: stage0p5`), as the
released Stage1 started from Stage0.5. Stage1-R(-AV) still starts from a
Stage1 checkpoint. (The launcher runs only the released curriculum, so set
these initializations in the config or with `--set`.)

Stage2 with `train.audio_dmd` (below) scores the student's audio with a
Stage0.5-AV teacher. Before using one, check that its audio prediction
actually uses the video, for example by comparing its audio loss when the
video is removed, swapped, or shifted against the audio, with the H3 base and
the released Stage0.5 as references. (A dedicated coupling-probe script is not
included in this repository.)

Write every `--set` number with a decimal point (`3.0e-5`, not `3e-5`): PyYAML
reads `3e-5` as a string. The multi-node launcher runs it as its own stage,
`bash scripts/sparkstreamer/launch_av_training.sh stage0p5-av --nodes N --run-root ...` (`--smoke`: 21 steps,
EMA 0.86); stages 2-7 then run with `all-a`. Start it from a checkout other
than the one a running chain uses. See [Training](../training.md) for node counts and launcher
options.

**Fixed-seed loss validation.** `validation.stage0p5_loss` (Stage0.5 training
only; the mapping is the switch) replaces validation generation by fixed-seed
flow-matching losses, or adds them when `skip_generation: false`. Every case
keeps its validation noise seed and is scored at each video sigma in
`noise_levels`, paired with `audio_noise_levels[k]` when given (a diagonal
slice through one raw `u`, not the training draw), for each of `passes` (live,
EMA) and `audio_conditions` (`data`: the case's audio, audio loss for cases
with audio; `silence`: video loss only). `disable_prope: true` scores without
camera rotation (with no initialization, the base model).
`camera_conditions` (default `[own]`) adds camera following: under the first
audio condition the video loss is scored again with the camera path made
`static` (every latent takes latent 0's camera) or `reversed`; a model that
follows its camera loses accuracy, the bare base does not. The report holds
per-level means, `video_data_minus_silence`, `camera.<kind>.relative` (change
against `own`), `ema_residual`, the case list and per-case values; non-finite
values are written as `null` and counted. The
settings are not part of the resume contract (with `skip_generation: true` no
frozen generation plan is written either), so keep them unchanged across
resumes.

The reader rejects indexes or runs that mix v1 and av1 samples (unless
`data.silent_v1_rows: true`, below), encoder contracts whose audio profile
differs, and resumes across generations or audio objectives. Inference is equally strict by default; set
`checkpoint.cross_generation_eval: true` to evaluate av1-trained weights on a
v1 test set (or the reverse). It ignores only the generation and the
per-sample-audio fields of the checkpoint contract.

**Released v1 rows in an av1 run.** `data.silent_v1_rows: true` (av1 only)
admits rows indexed as `h3.158f.v1`, or unlabelled like the released indexes,
into the same index: they are read with the run's bound silence and
`audio_present=0`, so the released corpus mixes in without re-encoding. Each
such row must hold exactly the v1 tensors; av1 rows keep every check. The flag
is recorded in the checkpoint's `audio_profile` and ignored at inference.

**Mixing the released corpus with AV preencode outputs.** A run reads one
transport root and one train index, and the node-shard sampler shuffles whole
shards through `data.shuffle_buffer` (4096) shards and emits each shard's
occurrences back to back. AV rows appended after the released index would
therefore arrive only at the end of an epoch, and `epoch_repeats` would emit one
AV shard's repeats as a burst. `sparkstreamer data mix-h3-av` writes the run's
indexes instead:

```bash
sparkstreamer data mix-h3-av --root /path/to/SolarWM-Data/releases-v1 \
  --video-train-index /path/to/.../minimax-h3-158f-768p-nomind-v1/train-index.jsonl.gz \
  --video-test-index /path/to/.../minimax-h3-158f-768p-nomind-v1/test-index.jsonl.gz \
  --video-raw-test-index /path/to/SolarWM-Data/releases-v1/recipes/clean-153f/raw-wds/test-index.jsonl.gz \
  --av /path/to/av-batch-1/pre-av1 --av /path/to/av-batch-2/pre-av1 \
  --av-fraction 0.3 --place copy --dp-world-size 4 --output /path/to/mix-av1
```

- Each `--av` is a finished av1 preencode output (`COMPLETE.json`, index,
  contract, silence) plus a `raw-index.jsonl.gz` beside it, which the
  preencode step does not write: copy in the raw WDS index of the same
  samples (for data from `sparkstreamer ingest`, its
  `raw-wds/<dataset>/meta.jsonl.gz`). All parts must share one encoder contract.
  They are placed at `<root>/<--av-dest>/partNN/` (`copy`, `hardlink`, or
  `none` to verify an existing placement): the local resolver rejects shards
  that resolve outside the root, so symbolic links do not work.
- `--av-test-samples` (16) whole AV samples with 170 raw frames are held out
  for validation and leave the train index.
- Every AV shard is listed as whole copies, each its own shard run, spread
  evenly between the released shards (copies of one shard are kept apart), so
  that AV rows are `--av-fraction` of the train index. Copy `r > 0` of a
  sample is the virtual row `<sample_id>~rNNN` (`mix_copy_of` names the
  original); it reads the same tensor member. If the AV rows alone already
  exceed the share, each is listed once and the report warns.
- The test index is the released test index plus the held-out AV rows, and the
  raw test index adds their raw rows. Balanced validation needs one slot per
  dataset, so the tool reports `validation_sample_count`: two slots per
  dataset (`--validation-slots-per-dataset`), rounded up to whole DP waves
  (`--dp-world-size`, 4 for 8 GPUs at SP2).
- The output holds the three indexes, a copy of the contract and silence,
  `mix-report.json` (counts, achieved share, AV share per tenth of epoch 0,
  validation slots) and `set-overrides.txt` with the `--set` arguments for the
  data paths, `data.silent_v1_rows`, and `validation.sample_count`. Before it
  writes anything it reads the indexes back through the runtime's checks and
  resolves every training, test, and validation raw shard beneath the root.

### Chunk-causal audio in Stage1-R (`train.audio_layout: chunk_causal`)

The released layouts keep the whole audio track in the prefix, so every video
chunk sees future audio and audio never sees video. With
`train.audio_layout: chunk_causal` (Stage1 with `stage1_attention: segmented`
and av1 data; `objective: flow_matching` for Stage1-R-AV, or the released
Stage1's `anyflow_forward_map` for the dense Stage1-AV) audio is taught like
video:

- The replay document is `[text | anchor | clean audio | noisy audio | clean
  video | noisy video]`, audio rows chunk-major (left then right channel per
  chunk). Audio latent `j` belongs to the video chunk it ends in,
  `train.audio_lag_latents` early (required, 0–20; 12 = 300 ms covers the
  AudioVAE encoder's measured look-ahead), and the tail past the last chunk is
  dropped (243 of the 263 latents for 45 video latents). The video VAE encodes
  each 17-frame chunk on its own, so video needs no lag.
- Clean audio and video see the clean chunks of their window; noisy audio and
  video also see their own chunk's noisy audio and video (joint denoising).
  `train.audio_window_rule: time_trim` (default) drops the window-start
  chunk's audio before the window's first video latent. Window positions shift
  audio time like video's local positions. Audio queries are dense; RoLA routes
  video queries and treats the window's audio keys as prefix rows.
- Audio gets its own flow-matching loss at a shift-3 level drawn independently
  of the video's, multiplied by `audio_present`.
- The objective follows `train.objective`. `flow_matching` (Stage1-R-AV)
  weights both losses with `train.flow_matching.weighting`.
  `anyflow_forward_map` (dense Stage1-AV, only without `model.rola`) is the
  released Stage1 loss (AnyFlow v1.5, its pinned settings) extended to the joint
  state by `train.anyflow_av` (`anyflow_av_config.py`):
  - `coupling: joint`: video and audio share one progress path `u` (video sigma
    `shift12(u)`, audio `shift3(u)`, H3's own joint sampling path), audio rows
    carry their own `(t_a, r_a)`, and the finite difference moves both
    modalities, using the released video window `sigma_v +- 0.005` mapped
    through `u` to audio, each modality dividing by its own window. Each
    modality gets the released residual and Gaussian weights with its shift;
    audio is rescaled against diffusion samples that have audio. Silent samples
    keep their audio fixed (`r_a = t_a`). `frozen_warmup_steps` trains the
    frozen form first, so the audio velocity that drives the joint target is
    trained before it shapes the video target.
  - `coupling: frozen`: the released Stage1 with an audio head: independent
    audio level, `r_a = t_a`, audio fixed across the four evaluations, plain
    unweighted audio flow matching.
  Validation losses run at `r = t` (raw MSE; joint runs score audio at the
  level paired with the video level). Joint runs sample with flow-map jumps on
  the path (`inference.eval_sampler: {name: chunk_flowmap, num_steps: 4, grid:
  video_uniform|progress_uniform}`);
  Stage1-R-AV, the Stage2 PCM teacher and r = t inference load the weights
  without AnyFlow. AnyFlow makes four forwards per sample (three without
  gradients); logs add the raw residuals per sample type and modality
  (`anyflow_video_residual_<type>`, `anyflow_audio_residual_<type>`), reduced
  over all ranks.
- Sampling (`generate`) runs Stage2's four-step sampler for both modalities
  chunk by chunk with an audio-and-video raw-KV cache; it reproduces replay
  chunk by chunk. Inference (`validation.generate_audio: true`) decodes the
  audio with the AudioVAE and muxes it into the output video (evaluate Stage 2-4
  checkpoints with `scripts/sparkstreamer/eval_checkpoints.py`, and Stage 5-7
  checkpoints with `infer-causal-few-rola-d2-dmd-cd-158f-sp4.yaml` or
  `infer-causal-few-rola-d2-dmd-cd-sgfplus-158f-sp4.yaml`).
- Evaluation only: `sparkstreamer infer` with `inference.eval_sampler: {name:
  chunk_euler, num_steps: N}` (default N=29, at most 64) samples each chunk
  with N deterministic Euler steps on H3's own grids (video shift 12, audio
  shift 3, N+1 points ending at sigma 0; N=29 is H3's native 30-point grid)
  and commits the sigma-0 result, instead of the four SGF steps (which commit
  the estimates at video sigma 0.8 / audio sigma 0.5). Same starting noise per
  seed; about (N+1)/5 times the generation time. Manifests record
  `sample_solver: chunk_euler`, `num_inference_steps: N` and the grids. The
  validator rejects the block everywhere else (training, training validation,
  Stage0.5, Stage2, video-only Stage1). It enters no checkpoint contract and no
  validation-plan key. Older upstream code without this option ignores the
  block silently and samples four SGF steps, so check `sample_solver` in the manifest.

Without the key nothing changes: Stage1-R contracts and checkpoints are
byte-identical.

The released AV curriculum chains the chunk-causal audio configs in order
(`stage0p5-av.yaml` -> `causal-multi-dense-fm.yaml`
-> `causal-multi-rola-d2-fm.yaml` -> `causal-few-rola-d2-cd.yaml`
-> `causal-few-rola-d2-dmd-cd.yaml`, plus the SGF+ / extrapolation configs
listed in [AV curriculum](#av-curriculum)).

**Joint audio-video DMD (`train.audio_dmd`, Stage2 with chunk-causal audio).**
Released Stage2 scores the student's video against noised silence. With an
audio-trained Stage0.5 (a Stage0.5-AV run) as teacher and critic, the scorer
instead sees the student's own replayed audio (its first 263 latents, packed
like the encoded silence) next to its video, the critic fits both modalities,
and the student gets a DMD gradient on both:

- `audio_condition_policy: student_audio_per_rollout` must accompany the block
  (`fixed_noised_silence_per_rollout` without it); `audio_dmd` requires
  `audio_layout: chunk_causal` and is rejected outside Stage2;
- `weight` (required): student loss = DMD_video + weight * DMD_audio, both the
  0.5 * mean surrogate. Each modality's gradient is normalized by its own mean
  |x0 - teacher|. Per element, audio then weighs ~270 times video
  (4,548,096 / 16,832 elements), so set it from the two terms' measured LoRA
  gradient norms; `causal-few-rola-d2-dmd-cd.yaml` uses 0.2;
- `critic_weight` (default 1.0): critic loss = FM_video + critic_weight *
  FM_audio; keep it equal to the teacher's Stage0.5-AV `audio_loss_weight`;
- `independent_score_fraction` (default 0): share of scoring draws in which
  audio takes its own raw noise level instead of the paired one (shift 12 /
  shift 3 of one raw level). The paired draw never scores clean-video /
  noisy-audio pairs, where the audio-given-video signal is strongest;
- `require_audio_teacher` (default true): both scorer sources must be
  checkpoints whose contract records `audio_loss_weight > 0` with
  `audio_condition: data`; false only for a plumbing smoke with a stand-in.

Without the block nothing changes: scoring, RNG order and contracts are the
released ones. `causal-few-rola-d2-dmd-cd.yaml` runs native
SGF + joint AV DMD (exits 0-3 with fresh noise) and
`infer-causal-few-rola-d2-dmd-cd-158f-sp4.yaml` is its 158-frame inference. Logged per student
update: `loss_student_video` / `loss_student_audio`, the unnormalized
`dmd_*_gap` and the normalizers, `student_audio_rms`, the scoring sigmas; per
critic update `loss_critic_video` / `loss_critic_audio` (rank 0's samples).
To set `weight`, run a few student updates with `SPARKSTREAMER_H3_AUDIO_DMD_PROBE=1`:
each student sample then also backpropagates the two terms alone (two extra
replays; the update itself is unchanged) and logs their synchronized LoRA
gradient norms, `probe_grad_ratio_audio_video` (audio / video at weight 1) and
`probe_grad_cosine`; audio's share of the update is weight * ratio.

## AV curriculum

The AV curriculum is a six-stage chain of block-causal audio-video configs,
each starting from the previous stage's final live checkpoint (the launcher
and the config comments number them stages 2-7):

1. `causal-multi-dense-fm`: multi-step dense flow matching;
2. `causal-multi-rola-d2-fm`: adds RoLA sparse attention;
3. `causal-few-rola-d2-cd`: few-step causal distillation
   (`train.objective: causal_cd`);
4. `causal-few-rola-d2-dmd-cd`: adds DMD (plain SGF) with MXFP8 QAT;
5. `causal-few-rola-d2-dmd-cd-sgfplus`: SGF+ with MXFP8 QAT;
6. `causal-few-rola-d2-dmd-cd-sgfplus-extrap`: SGF+ with mixed-length
   rollouts (`train.length_extrapolation`), the released model.

Each is one config, `sparkstreamer/configs/<stage>.yaml`, written for 32 GPUs (the launcher
rescales other GPU counts). The last has no inference config of its own: it is an SGF+ model
and infers with the `infer-causal-few-rola-d2-dmd-cd-sgfplus-*` configs.
`launch_av_training.sh all-a` runs the chain;
`LENGTH_EXTRAP=on` also adds `train.length_extrapolation` to the plain SGF and
SGF+ stages. The procedure, node counts, and checkpoint evaluation are in
[Training](../training.md) and [Inference](../inference.md).
Speed of the released model is in the
[SparkStreamer README](../../sparkstreamer/README.md#benchmarks) and
[Deployment](../deployment.md#94-performance); quality results are in the paper.

## License

The MiniMax-H3 base model and every adapter or checkpoint derived from it,
including the upstream `SolarWM-h3-33B-*` packages and checkpoints you train
with SparkStreamer, remain subject to the
[MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)
included with the model packages. It is not Apache-2.0 and contains
territorial restrictions; review its terms before download, use, or
redistribution. SparkStreamer's Apache-2.0 code license does not replace or
relicense it.
