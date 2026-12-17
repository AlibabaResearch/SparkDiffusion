# Deployment

This page covers serving SparkStreamer checkpoints of MiniMax-H3 (33B) through
[vLLM-Omni](https://github.com/vllm-project/vllm-omni). SparkStreamer plugs into
vLLM-Omni as a plugin. It does not fork the engine. This page explains what the
serving path does, how to install it, the two supported deployment recipes,
every switch that changes a deployment decision, and how to check that a
deployment still computes what the native reference computes.

The serving code lives in `sparkstreamer/serving/`:

| Path | Role |
|---|---|
| `serving/plugin.py` | `register()`: adds the pipeline, the vLLM-Omni stage config (`model_type: sparkstreamer_h3`) and the `qat` / `qat_noop` quantization methods to vLLM-Omni through the `vllm_omni.general_plugins` entry point |
| `serving/pipeline.py` | `SparkARPipeline`: session state, the chunk loop, sampling, checkpoint loading and contract checks, fake-quant replay, stage detection, the single-card path |
| `serving/transformer.py` | `SparkARTransformer`: the 33B backbone, camera (PRoPE) and token layout, audio-video rows, AdaLN precompute |
| `serving/attention.py` | Attention forward, chunk-causal windowing, the fast path (cached condition K/V and prefix), fused transforms |
| `serving/cache.py` | KV layout, raw KV history, host offload and window staging |
| `serving/rola.py`, `serving/rola_sparse_exact.py` | RoLA (`SparkARServingRoLa`) and its block-sparse Triton kernel |
| `serving/hopper_kernels.py` | The Hopper TMA variant of the block-sparse attention kernel |
| `serving/vae.py` | Streaming VAE decode: tiling, layerwise, graph and tile-parallel variants |
| `serving/quantization.py` | Packed QAT weights: linear methods, GEMM backend choice, block-scaled GEMMs, the Hopper FP8 path, packing a merged projection |
| `serving/deploy/sparkstreamer_h3.yaml` | Reference vLLM-Omni deploy config |

Scripts in `scripts/sparkstreamer/`: `install_serving.sh` (environment),
`vllm_infer.py` (batch runner), `h3_infer.sh` (one entry point for the native
and vLLM backends; switches in
`sparkstreamer/backends/minimax_h3/infer_settings.py`) and
`check_qat_backend.py` (packed-GEMM backend check).

> **Identifiers.** The pipeline registers under the architecture string
> `SparkStreamerH3Pipeline` and the model type `sparkstreamer_h3`, and the
> `model_config` keys use the `sparkstreamer_*` prefix. Checkpoints and configs
> written before the rename carry `solarwm` names; convert a copy with
> `scripts/sparkstreamer/convert_pre_rename_checkpoint.py` (see
> [Compatibility identifiers](README.md#compatibility-identifiers)). Environment
> variables use the `SPARKSTREAMER_*` prefix; the earlier `SPARKSTREAM_*` names
> are still read, with a warning. The pipeline refuses the removed
> `SPARKSTREAMER_PTQ` switch.

> **Released weights.** The release,
> [alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8](https://huggingface.co/alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8),
> is the stage-7 adapter checkpoint (live weights, step 600) with its silence /
> encoder-contract files; the MiniMax-H3 base is converted by you. Commands are
> in [Released weights](inference.md#released-weights). It serves with Recipe B
> (§4.2). Its `merged/` subfolder is the packed merged transformer that
> Recipe A (one 32 GB GPU, §4.1) loads.

---

## 1. How the serving path works

### Request flow

```
prompt + first frame + camera trajectory
  -> text encoding (Qwen3-VL, once per session) + anchor VAE encoding
  -> packed layout: text | anchor | audio | video rows
  -> for each chunk (5 latent frames):
       4 denoising forwards (four-step SGF; Euler stages use N steps)
       1 commit forward at t=1 -> writes the chunk's raw K/V into the history cache
       decode the committed chunk (sync, async on its own stream, or tile-split)
       chunk-causal AV: the chunk's own audio rows are generated alongside
  -> concatenate frames; decode audio with the audio VAE; return the payload
```

The payload holds `payload["video"]` and, for AV checkpoints,
`payload["audio"]` (stereo, `(2, N)`, with
`metadata["audio"]["sample_rate"]` = 32 kHz). At the release geometry
(1344x768, 158 frames) a request is 10 chunks.

### Chunk-causal streaming

- **Causality.** A chunk attends to the conditioning prefix, to at most
  `HISTORY_CHUNKS` = 5 committed chunks (`serving/cache.py`) and to itself.
  It never attends to a later chunk. The history window is part of the
  training contract (`window_chunks` = 6 = 5 history + current). The pipeline
  refuses a checkpoint whose causal geometry differs.
- **Streaming.** Chunk *i* is decoded while chunk *i+1* is generated, when the
  decode strategy allows it (§3.1). Frames are published chunk by chunk and do
  not wait for the whole clip.
- **Commit forward.** The extra t=1 forward at the end of each chunk produces
  only the K/V that later chunks read. It must run every block. For this
  reason the plugin adds the architecture to vLLM-Omni's
  no-cache-acceleration set, and step-skipping caches (cache_dit, TeaCache)
  never apply.

### What is cached, and why none of it changes the math

| Cache | Where | What it holds |
|---|---|---|
| Raw K/V history | `cache.py` | Committed K/V per layer for the history window. Device-resident by default; optionally on the host with pinned double-buffered prefetch (`SPARKSTREAMER_KV_OFFLOAD`) |
| Prefix K/V (fast path) | `attention.py` (fast path) | Text, anchor and audio-condition rows never attend to video and keep fixed timesteps, so their K/V is recorded once and every later forward computes only the current video rows |
| AdaLN projections | `transformer.py` | The AdaLN modulation depends only on the timestep, so it is precomputed per schedule position |
| Prefix MLP / segment caches | `attention.py` | Optional caches of prefix rows, keyed by SGF+ role (writer vs denoiser) |

Every mechanism above changes *when* data is moved or computed. None changes
*what* is computed. Quantization is the only sanctioned numerical change
(§7).

---

## 2. Installation

```bash
# Inside a fresh virtualenv (Python >= 3.10), from the repository root.
bash scripts/sparkstreamer/install_serving.sh
```

The installer:

1. clones vLLM-Omni into `third_party/vllm-omni` and checks out the pinned
   commit `639abb2a9`, unless `VLLM_OMNI_SRC` points to an existing checkout
   of that commit;
2. applies `patches/vllm-omni-639abb2a9.patch`, or skips this step if the
   patch is already applied (the patch adds an exact projection cache and
   touches vLLM-Omni's MiniMax-H3 transformer);
3. installs `vllm==0.31.0`, then installs vLLM-Omni and this repository in
   editable mode. It uses `uv pip` with `--torch-backend=auto` when `uv` is
   on `PATH`. Otherwise it uses the active environment’s `python -m pip`.

```bash
# Reuse an existing vLLM-Omni checkout (must be at 639abb2a9):
VLLM_OMNI_SRC=/path/to/vllm-omni bash scripts/sparkstreamer/install_serving.sh
```

Installing this repository registers the plugin. vLLM-Omni then calls
`sparkstreamer.serving.plugin:register` in every process (front
end, engine core, diffusion workers).

Check the GPU before you run anything else:

```bash
python scripts/sparkstreamer/check_qat_backend.py            # which packed-GEMM backend this card gets
python scripts/sparkstreamer/check_qat_backend.py --verify   # also run and time one MXFP8 GEMM vs BF16
cd tests && python -m pytest serving -q        # CPU-runnable unit tests of the serving path
```

---

## 3. Inputs and outputs

`vllm_infer.py` does not run the 31B text encoder. It starts from the
conditions that the native backend prepares, so a vLLM rollout and a native
rollout of the same case start from identical prompt embeddings, anchor
latent and cameras.

**Inputs**

- `--bundle`: the converted base directory (`transformer/`, `text_encoder/`,
  `vae/`, `audio_vae/`, ...), for example the output of
  `convert_h3_training_weights.py`, or a models directory that holds it as
  `SolarWM-h3-33B-base/`.
- `--silence`: the silence latents of the training data
  (`h3_silence_153_158_170.safetensors`, at the root of the released weights).
  Without it the pipeline encodes silence with the base's audio VAE.
- `--checkpoint` (an adapter checkpoint directory: the released
  `SparkStreamer-H3-33B-158F-4Step-FP8/` or a `checkpoint_model_<step>` of your own run) **or** `--merged` (a pre-merged deployment transformer
  directory). You must pass exactly one of them.
- `--cases`: `<work_dir>/cases/<key>/` with `condition.safetensors`,
  `first.png` and `READY.json`. These are written by the native prepare phase
  (`sparkstreamer infer` with `inference.phase=prepare`). For 158-frame parity
  runs they are written by
  `scripts/sparkstreamer/eval_checkpoints.py --prepare-only --export-vllm-cases <dir>`.
- `--plan`: a non-empty JSON array of `{"key", "dataset", "num_frames", "fps"}`
  rows. `vllm_infer.py` reads `key`, `num_frames` and `fps` (default 24); the
  native prepare phase that writes `--cases` from the same plan also requires
  `dataset` and `fps`, so write all four.
  `--frames 158` truncates each case to the release length. `--frames source`
  uses the plan length.

**Outputs** (per case, in `--output-dir`). The runner writes the JSON last.
On rerun, it skips matching cases whose requested files are present and
regenerates cases with missing outputs. Use a separate output directory for a
different configuration. Older JSON records omit the input digest and video
dimensions. Reuse them with the original inputs at the default 1344×768
resolution. Choose a fresh output directory for other inputs or resolutions.

```
<key>.mp4                 generated frames at the exported FPS, silent
<key>.wav                 generated stereo audio, 32 kHz
<key>.av.mp4              frames at 24 fps + AAC audio (H3's audio clock)
<key>.json                run settings, quantization summary, peak memory, video hash, deployment switches
<key>.latents.safetensors with --save-latents: generated_latents / generated_audio_latents
```

`--output-type latent` skips the VAE decode. Use it for DiT-only timing and
for latent hashes.

---

## 4. Deployment recipes

Both recipes use placeholder paths. Pick the recipe that matches your memory
budget. The two recipes are **separate code paths**, not one configuration
scaled up or down: the single-card path streams weights and forces the fast
path off, and the multi-GPU path keeps weights resident and uses the fast path.

### 4.1 Recipe A: single GPU, low memory (e.g. one 32 GB RTX 5090)

For a single AMD Radeon AI PRO R9700 (gfx1201), see the [ROCm installation, 158-frame run and resource measurements](rocm.md).

Requirements:

- **Packed, pre-merged QAT weights** (`weight_codes` / `weight_scales` on
  disk): the released `merged/` subfolder
  ([Released weights](inference.md#released-weights)), or an export of your own
  checkpoint (`scripts/sparkstreamer/export_packed_merged.py`). An adapter checkpoint needs the full BF16 base (about 66 GB) at load
  time, and a merged BF16 transformer does not fit either. AdaLN host offload,
  which this recipe needs, also requires merged weights.
- A GPU with a packed-GEMM backend (§5.3).
- Host RAM: the text encoder, VAE decoder, AdaLN weights and streamed blocks
  sit in pinned host memory. Peak use at 158 frames is about 181 GiB, or about
  159 GiB with `PYTORCH_ALLOC_CONF=pinned_max_round_threshold_mb:64`.

```bash
export SPARKSTREAMER_SINGLE_CARD=1                 # stream everything, fast path forced off
export SPARKSTREAMER_VIDEO_VAE_DTYPE=float16       # optional: halves VAE residency (default float32)
export PYTORCH_ALLOC_CONF=pinned_max_round_threshold_mb:64   # optional: about 23 GiB less host RAM

torchrun --standalone --nproc-per-node=1 scripts/sparkstreamer/vllm_infer.py \
    --bundle /path/to/models \
    --merged /path/to/SparkStreamer-H3-33B-158F-4Step-FP8/merged \
    --silence /path/to/SparkStreamer-H3-33B-158F-4Step-FP8/h3_silence_153_158_170.safetensors \
    --plan /path/to/plan.json --cases /path/to/work/cases \
    --frames 158 --tp 1 --sp 1 \
    --provider triton --opt on \
    --output-dir /path/to/out
```

Notes:

- `vllm_infer.py` reads the package's sidecars: `config/sparkstreamer_merged_config.json`
  (RoLA contract, audio layout `chunk_causal`, audio lag 12 and window rule)
  and, if present, `writer/` as `SPARKSTREAMER_SGF_PLUS_WRITER` (the SGF+
  writer correction of a stage-7 package). Environment variables you set
  yourself win. For a merged directory without these sidecars, set
  `SPARKSTREAMER_AUDIO_LAYOUT`, `SPARKSTREAMER_AUDIO_LAG` and
  `SPARKSTREAMER_SGF_PLUS_WRITER` by hand.
- `vllm_infer.py` detects packed weights from the shard index and sets
  `--quantization qat` itself. Pass `--quantization qat` explicitly to be sure.
  Do not combine packed weights with fake quantization (`--quant on`): the
  pipeline refuses that combination.
- `SPARKSTREAMER_SINGLE_CARD=1` runs `single_card.configure()` before anything
  reads the switches. It forces `SPARKSTREAMER_FAST=0` and sets AdaLN offload +
  precompute, a layerwise text encoder, a layerwise VAE, all 50 DiT blocks
  streamed (`SPARKSTREAMER_OFFLOAD_BLOCKS=50`, `SPARKSTREAMER_OFFLOAD_MODE=streaming`)
  and synchronous decode. If you left `SPARKSTREAMER_KV_OFFLOAD` unset, it
  becomes `auto` (the raw K/V history moves to the host only when it does not
  fit). The log line `[single-card] ...` lists what was overridden.
- With `--opt on` on one card, only the fused rope+PRoPE kernel takes effect,
  because the fast path is off. `--provider triton` is what reaches the
  block-sparse kernel for RoLA checkpoints (§5.2).
- The merged path skips checkpoint manifest validation. You are trusting that
  the merged directory matches the training contract.

### 4.2 Recipe B: multi-GPU, tensor / sequence parallel

TP x SP must equal the number of launched ranks and must divide the 56
attention heads. TP > 1 needs `SPARKSTREAMER_ALLOW_TP=1`. `vllm_infer.py` sets
it when `--tp > 1`.

**Choose the topology from memory per card:**

| Cards | Topology | Why |
|---|---|---|
| 4 x 32 GB (RTX 5090) | **TP4 x SP1** | Only TP4 splits the weights finely enough. TP2 x SP2 does not fit at native resolution and has an unexplained numeric gap (§10) |
| 4-8 GPUs (A100 or Hopper, 80 GB or more per GPU) | TP4 x SP1, TP4 x SP2, or TP2 x SP2 | Memory allows larger SP. Validate the layout as in §9 before relying on it |

**Weights.** Use either option:

- a QAT-trained **adapter** checkpoint, with `SPARKSTREAMER_QAT_PACK=kernels`.
  At load time the LoRA is merged and packed straight from BF16, and the BF16
  copy is released. This needs the TP-sharded base, so it is a multi-GPU path
  only; or
- a **packed merged** checkpoint (`--merged ... --quantization qat`). In this
  case do not set `SPARKSTREAMER_QAT_PACK`.

**Direct runner (4 GPUs, adapter + packing, tile-parallel decode):**

```bash
export SPARKSTREAMER_QAT_PACK=kernels       # QAT adapter -> packed MXFP8 kernels at load time
export SPARKSTREAMER_VAE_TILING=1 SPARKSTREAMER_VAE_TILES=1 SPARKSTREAMER_VAE_TILES_PIPELINE=1
export SPARKSTREAMER_FAST_VAE_GRAPH=0       # see §11 (VAE CUDA graphs with streamed/async decode)
unset NCCL_SHM_DISABLE NCCL_SOCKET_IFNAME # single host: keep NCCL's peer transport

torchrun --standalone --nproc-per-node=4 scripts/sparkstreamer/vllm_infer.py \
    --bundle /path/to/models \
    --checkpoint /path/to/SparkStreamer-H3-33B-158F-4Step-FP8 --weights live \
    --plan /path/to/plan.json --cases /path/to/work/cases \
    --frames 158 --tp 4 --sp 1 \
    --quant on --opt on --provider triton \
    --output-dir /path/to/out
```

**Unified entry (`h3_infer.sh`)**, for a training run directory
(`<RUN_ROOT>/<stage dir>/resolved-config.json` + checkpoints). With
`BACKEND=vllm` and no `VLLM_CASES`, it first runs the native prepare phase for
`TEST_PLAN`, and then one `vllm_infer.py` launch per checkpoint x weights x
quantization mode:

```bash
# SPARKSTREAMER_* exported beforehand reach the pipeline unchanged; prefix DRY_RUN=1 to print the commands only.
export SPARKSTREAMER_QAT_PACK=kernels SPARKSTREAMER_VAE_TILING=1 SPARKSTREAMER_VAE_TILES=1 \
       SPARKSTREAMER_VAE_TILES_PIPELINE=1 SPARKSTREAMER_FAST_VAE_GRAPH=0
bash scripts/sparkstreamer/h3_infer.sh STAGE=5 RUN_ROOT=/path/to/run \
    BACKEND=vllm QUANT=on OPT=on FRAMES=158 NPROC=4 TP=4 SP=1 ROLA_PROVIDER=triton \
    VLLM_PYTHON=/path/to/vllm-env/bin/python \
    TEST_PLAN=/path/to/plan.json TEST_SET_ROOT=/path/to/test-set
```

`h3_infer.sh` switches are environment variables or `KEY=VALUE` arguments.
Arguments win. The full table is in the docstring of `infer_settings.py`.
The switches that matter for vLLM are:

| Switch | Values | Notes |
|---|---|---|
| `BACKEND` | `auto` \| `native` \| `vllm` | `auto` = `native` |
| `STAGE` | `2` \| `3` \| `4` \| `5` \| `6` \| `7` | 5 (SGF + QAT), 6 (SGF+) and 7 (SGF+, mixed length; served as 6) are the deployable final stages |
| `OPT` | `off` \| `on` | `on` = `SPARKSTREAMER_FAST=1` + `SPARKSTREAMER_FUSE_ROPE_PROPE=1`; stages 5/6 with `BACKEND=vllm` only |
| `QUANT` | `auto` \| `off` \| `on` \| `both` | Replay of the trained QAT record (§6); `on`/`both` need a QAT-trained checkpoint |
| `NPROC`, `TP`, `SP` | integers | `TP x SP = NPROC`; default `TP = NPROC/2` |
| `ROLA_PROVIDER` | `auto` \| `triton` \| `flashinfer` \| `torch` | See §5.2 |
| `VLLM_PYTHON` | path | The vLLM-Omni environment's python; `torchrun` next to it is used |
| `VLLM_CASES` | dir | Use pre-exported cases (`plan.json` + `cases/`) instead of the prepare phase; required for stages 2-4 |
| `FRAMES` | `158` \| `source` | Truncate to the release length, or use the plan length |
| `DRY_RUN` | `1` | Print settings and commands only |

Only `OPT` sets switches for you. Decode, KV, packing and single-card switches
must be exported before the call.

### 4.3 Reference vLLM-Omni deploy config

`serving/deploy/sparkstreamer_h3.yaml` is a stage config for vLLM-Omni's AR
diffusion engine (`ARDiffusionEngine`, `step_execution: true`,
`streaming_output: true`, eager, BF16, `max_num_seqs: 1`). It runs one stage
on four devices with pure Ulysses (`ulysses_degree: 4`, TP1) at 1344x768, 158
frames, 4 steps, `guidance_scale` 1.0. Put deployment switches in its
`model_config` (§8.2), and set exactly one of `sparkstreamer_checkpoint_path`
(a stage 5, 6 or 7 checkpoint directory, for example the released
`/path/to/SparkStreamer-H3-33B-158F-4Step-FP8` or `/path/to/run/causal-few-rola-d2-dmd-cd-sgfplus-extrap/checkpoint_model_<step>`;
stage 7 is served in the SGF+ form of stage 6) or
`sparkstreamer_merged_transformer` to your weights. There is no default
checkpoint: the pipeline refuses to start without one. The batch runner above is the
path that has been validated end to end. Treat the YAML as a starting point
for online serving.

---

## 5. Deployment decisions

Each run makes four choices. Check them first when a number looks wrong.

### 5.1 Decode strategy

| Strategy | Switches | Trade-off |
|---|---|---|
| One VAE, synchronous | default | Simplest; decode adds to wall time |
| One VAE, async on its own stream | `SPARKSTREAMER_DECODE_ASYNC=1` | Decode of chunk *i* overlaps generation of chunk *i+1* on the same card |
| Layerwise VAE | `SPARKSTREAMER_VAE_LAYERWISE=1` | Streams the decoder blocks; small residency, serialized decode. Needed on 32 GB cards without tile split |
| Tile-parallel across DiT ranks | `SPARKSTREAMER_VAE_TILING=1 SPARKSTREAMER_VAE_TILES=1` (+ `SPARKSTREAMER_VAE_TILES_PIPELINE=1`) | Every DiT rank holds a VAE copy and decodes a share of the spatial tiles. With `_PIPELINE=1` the tile fan-in gets its own NCCL communicator, so decode overlaps the next chunk. Costs one VAE copy per rank |
| Separate decode GPU | `--vae-device cuda:N` (a card outside the DiT ranks) | Keeps decode off the DiT cards |

Rules:

- `SPARKSTREAMER_VAE_TILES=1` without `SPARKSTREAMER_VAE_TILING=1` raises. Tile
  split installs only on a tiling VAE.
- Do not combine `VAE_LAYERWISE` and `VAE_TILES`. They are opposite trades for
  the same memory.
- Tile-parallel stores the decoder's Linear/Conv3d weights in FP16 by default
  (`SPARKSTREAMER_VAE_NARROW_HALF=1`). The decode already runs under an FP16
  autocast, so the pixels are unchanged and only the per-rank residency halves
  (~4.85 GiB vs ~9.7 GiB FP32).
- Tiled decode is the checkpoint's own tiling layout. Its pixels differ from
  untiled decode at tile seams, while latents are unaffected. Compare runs with
  the same tiling setting.
- `SPARKSTREAMER_VAE_TILES_PENDING` (default 2) bounds the number of clips in
  flight in pipeline mode.

### 5.2 Attention provider (RoLA sparse attention)

RoLA is switched on by the checkpoint. If the manifest's contract has
`extras.rola`, the pipeline enables RoLA with the trained rank, top-k, block
size and dense chunks (`checkpoint.trained_rola_model_config`), with
`fallback=error`. It refuses runtime values that differ from training. A
checkpoint without `extras.rola` runs dense, which is correct and not a silent
downgrade.

The provider decides which kernel runs the sparse attention:

| Provider | Kernel |
|---|---|
| `triton` | The compact-LUT block-sparse Triton kernel (`rola_sparse_exact.py`). **The only provider that reaches it**, and the one the fast path requires |
| `flashinfer` | vLLM-Omni's FlashInfer block-sparse op (block 64), with the configured fallback |
| `auto` | In `vllm_infer.py` / `h3_infer.sh`: FlashInfer on SM120, Triton elsewhere. Inside the pipeline, `auto` takes the unoptimized FlashInfer/torch route |
| `torch` | Reference implementation (slow) |

If sparse timings look dense, pass `--provider triton` (`ROLA_PROVIDER=triton`)
and check the log line `[sparkstreamer] RoLA on: provider=triton ...`.

On Hopper GPUs, a TMA/wgmma variant of the sparse kernel
(`serving/hopper_kernels.py`, `SPARKSTREAMER_BSA_TMA=1`) handles block sizes 64
and 128. `vllm_infer.py --opt on` enables it on Hopper GPUs. The Hopper
benchmarks in this guide used this variant. Set `SPARKSTREAMER_BSA_TMA=0`
to fall back to the Triton kernel. Only enable it on Hopper GPUs.

### 5.3 GEMM backend for packed weights (chosen from the card)

`sparkstreamer.serving.quantization._select_backend` picks the backend from the compute capability.
`SPARKSTREAMER_QAT_GEMM` (default `auto`) can override it within limits:

| GPU capability / examples | `auto` selects | What runs |
|---|---|---|
| Block-scaled MMA devices (e.g. RTX 5090 / SM120) | `native` | MXFP8 codes feed the block-scaled tensor-core MMA directly |
| Ada or Hopper GPUs with FP8 tensor cores | `fp8` | Codes are decoded to e4m3 with the per-32-element block scale folded into a per-tensor scale. Then a per-tensor FP8 GEMM runs (`torch._scaled_mm`, FlashInfer fallback) |
| below SM89 (e.g. A100) | refused | No packed kernel exists; packed weights will not load |

The named GPUs are examples, not an exhaustive list of devices selected by
the dispatch conditions. Selection uses compute capability; it does not probe
kernel compilation or establish numerical accuracy or end-to-end validation.
Measurements for specific configurations are listed in [Performance](#94-performance).

- `SPARKSTREAMER_QAT_GEMM=native` on a Hopper GPU is corrected to `fp8`. It
  does not silently run something else. `fp8` on a card without FP8 tensor
  cores raises.
- `emulate` runs the same kernels with the codes decoded to BF16 in registers,
  on any GPU. It is for numerics only and is not faster than BF16.
- The dequantize-to-BF16 backend (`fake`) was removed. A card without a packed
  kernel fails at selection, so it cannot look like "quantization is slow".
- **The FP8 path's accuracy differs from the native block-scaled path.** Without
  block-scaled MMA, the `fp8` path replaces the 32-element block scales with
  per-token (activation) and per-channel (weight) scales, or one per-tensor
  scale when rowwise scaling is unavailable, and loses dynamic range. With the
  earlier per-tensor bridge, `check_qat_backend.py --verify` measured 5.6%
  relative RMS against BF16 on the tested Hopper GPU; the check fails above 6%. Measure
  accuracy on the Hopper card itself rather than carrying over SM120 results.
- Training produces MXFP8 only (`train.qat.weight_format`), and the released
  model is MXFP8. The serving code still carries NVFP4 packing and GEMM kernels;
  no training run produces NVFP4 checkpoints and they are not validated end to
  end, so treat them as experimental and unsupported.

Check which backend the card picked:

```bash
python scripts/sparkstreamer/check_qat_backend.py
# device   : Hopper
# requested: SPARKSTREAMER_QAT_GEMM='auto'
# native   : False  (block-scaled MMA, e.g. RTX 5090)
# fp8      : True   (e4m3 tensor core, SM89+)
# selected : fp8

python scripts/sparkstreamer/check_qat_backend.py --verify --rows 5040 --k 5376 --n 7168
```

At load time, the run log prints the backend once per linear method, for
example `QATMXFP8LinearMethod:native active: ...`.

### 5.4 Fast path

`--opt on` (`OPT=on`) sets `SPARKSTREAMER_FAST=1` and
`SPARKSTREAMER_FUSE_ROPE_PROPE=1`. The fast path records the prefix K/V in one
full forward and computes only the current video rows in every later forward.
It keeps a persistent transformed K/V window per layer and packs each
all-to-all once. For chunk-causal AV it uses `predict_av_fast`.

`fastpath.supported()` turns it off with a logged reason
(`[sparkstreamer] SPARKSTREAMER_FAST=1 ignored: <reason>`) in these cases:

- block offload is active (so the fast path is always off on one card, and
  the single-card path in `pipeline.py` forces it off explicitly);
- CrossDistill relay sampling (`relay_steps > 0`);
- for the video-only path: host K/V offload, `SPARKSTREAMER_FUSE_ROPE_PROPE=0`,
  RoLA with rank != 128 or provider != `triton`, non-BF16 activations, AdaLN
  offload without its projection cache, or a non-standard head layout.

Course stages 2-4 never use the fast path. They are parity targets, not
deployment targets.

---

## 6. Quantization: replay of QAT only

There is no post-training quantization. Quantization is learned during
training (`train.qat`, AV-curriculum stages 5 to 7; in stages 6 and 7 only the
student is quantized, and the writer correction stays BF16). The checkpoint
contract records it as `extras.qat`. Inference only replays that record.

`--quant` (`vllm_infer.py`), `sparkstreamer_quant` (`model_config`),
`SPARKSTREAMER_QUANT` (environment), and `QUANT` (`h3_infer.sh`, which also
accepts `both`) take these values:

| Value | Meaning |
|---|---|
| `auto` (default) | As trained: quantize if the checkpoint carries `extras.qat`, otherwise BF16 |
| `off` | BF16 |
| `on` | Quantize as trained. A checkpoint without `extras.qat` fails with `sparkstreamer_quant=on needs a QAT-trained checkpoint (contract extras.qat)` |

How the replay runs depends on the weights:

| Weights | Switches | What runs |
|---|---|---|
| QAT adapter | `--quant auto/on` | **Fake quantization** (`pipeline.py`). The merged weights are quantized and written back as BF16. Numerics match the trained model, speed is BF16 |
| QAT adapter, real kernels | `--quant auto/on` + `SPARKSTREAMER_QAT_PACK=kernels` | Merge LoRA, then pack straight from BF16 into MXFP8 codes/scales (`install_merged_fake_quant(pack=True)` -> `quantize_projection`). BF16 weights are released. Needs a TP-sharded base (multi-GPU) |
| Packed merged export | `--merged <dir> --quantization qat` (auto-detected) | Codes/scales already on disk; the backend follows `SPARKSTREAMER_QAT_GEMM` |
| Not QAT-trained | `--quant auto/off` | BF16 only |

Rules:

- Fake quantization (`sparkstreamer_quant`) and packed kernels
  (`quantization=qat`) exclude each other.
- `SPARKSTREAMER_QAT_PACK=kernels` needs a QAT-trained **adapter**. It refuses a
  merged transformer.
- Never re-pack fake-quantized weights. MXFP8 is not idempotent: the E8M0
  block scale can drop one step. Pack from the merged BF16 weights, which is
  what `QAT_PACK=kernels` does.
- `pipeline._sync_packed_parameters()` moves packed codes/scales to the
  compute device when a session is created, and skips the blocks that the
  block stager owns. Do not remove it. Without it, the run fails with
  `Expected all tensors to be on the same device`.

---

## 7. Audio (chunk-causal AV)

AV-curriculum checkpoints generate audio with every chunk: each chunk has its
own audio rows (a small fraction of the video rows), and the audio VAE decodes
once at the end.

- **Layout source.** An adapter checkpoint declares
  `contract.extras.training_profile.audio_layout == "chunk_causal"`. A merged
  checkpoint has no manifest, so set `SPARKSTREAMER_AUDIO_LAYOUT=chunk_causal`
  (optionally `SPARKSTREAMER_AUDIO_LAG`, default 0, and
  `SPARKSTREAMER_AUDIO_WINDOW`, default `time_trim`) to the values the weights
  were trained with.
- **Attention order** (`attention._av_groups`) is fixed:
  condition -> audio window -> own audio -> video history -> current video.
- **Timesteps.** Video uses shift 12 and audio uses shift 3
  (`sampling.stage2_timesteps` / `stage2_audio_timesteps`). The audio tail is
  trimmed as in the reference.
- **Host K/V.** With `SPARKSTREAMER_KV_OFFLOAD=1` only the video history goes to
  the host, and the audio window stays resident. On multi-GPU runs host K/V is
  allowed only for chunk-causal AV, and `auto` stays off there.
- `vllm_infer.py` refuses a checkpoint that is not chunk-causal AV unless you
  pass `--allow-video-only` (for benchmarking prefix-audio checkpoints).
- Prefix-audio checkpoints use the bundle's silence profile
  (`support/h3_silence_153_158_170.safetensors`, overridable with `--silence`).
  Chunk-causal AV does not use it.

---

## 8. Reference: switches

### 8.1 Environment variables

Defaults are the values used when the variable is unset. Variables marked
*debug/tuning* are not needed for a normal deployment. The complete set can
be listed with `grep -rhoE 'SPARKSTREAMER_[A-Z0-9_]+' sparkstreamer/serving | sort -u`.

| Variable | Default | Effect |
|---|---|---|
| **Topology and stage** | | |
| `SPARKSTREAMER_SINGLE_CARD` | `0` | Single-card plan (§4.1) |
| `SPARKSTREAMER_ALLOW_TP` | `0` | Allow `tensor_parallel_size > 1` (set by `vllm_infer.py` when `--tp > 1`) |
| `SPARKSTREAMER_STAGE` / `SPARKSTREAMER_STAGE_STEPS` | `auto` / the stage's | Course stage to sample (`auto`, `2`-`6`, `1r`) and Euler steps (2-64, stages 2-3). Set by `--stage` / `--steps`; checked against the manifest |
| `SPARKSTREAMER_HISTORY` | `self` | Default of `--history` (`self`, `gt`, `gt_video`, `gt_audio`) |
| **Weights and quantization** | | |
| `SPARKSTREAMER_MERGED_TRANSFORMER` | unset | Same as `sparkstreamer_merged_transformer` |
| `SPARKSTREAMER_CHECKPOINT_WEIGHTS` | `ema` | `ema` or `live` adapter weights |
| `SPARKSTREAMER_QUANT` | `auto` | QAT replay (§6), if `sparkstreamer_quant` is unset |
| `SPARKSTREAMER_QAT_PACK` | `0` | `kernels`: pack a QAT adapter into real kernels |
| `SPARKSTREAMER_QAT_GEMM` | `auto` | `auto` \| `native` \| `fp8` \| `emulate` (§5.3) |
| `SPARKSTREAMER_SGF_PLUS_WRITER` | unset | Directory of an SGF+ writer-correction sidecar (for checkpoints that do not carry their writer; not combinable with fake quantization) |
| **Fast path and attention** | | |
| `SPARKSTREAMER_FAST` | `0` | Fast path (§5.4); read at import |
| `SPARKSTREAMER_FUSE_ROPE_PROPE` | `0` | Fused rope+PRoPE Triton kernel; required by the video-only fast path |
| `SPARKSTREAMER_ROLA_ENABLED` and `_RANK` / `_TOPK` / `_BLOCK` / `_PROVIDER` / `_FALLBACK` | `0`; 128 / 0.1 / 64 / `triton` / `error` | Force RoLA on for checkpoints without a trained contract (benchmarking with a sidecar only) |
| `SPARKSTREAMER_ROLA_LOWRANK` | `1` | `0` drops RoLA's low-rank branch. Refused for trained RoLA checkpoints |
| `SPARKSTREAMER_ROLA_DENSE_CHUNKS` | `1` | Leading dense chunks, if not set by the contract |
| **Memory: weights, KV, encoder** | | |
| `SPARKSTREAMER_OFFLOAD_BLOCKS` / `SPARKSTREAMER_OFFLOAD_MODE` | `0` / `sync` | DiT blocks kept on the host; `streaming` = double-buffered prefetch |
| `SPARKSTREAMER_ADALN_OFFLOAD` / `SPARKSTREAMER_ADALN_PRECOMPUTE` | `0` / `1` | AdaLN weights on the host (merged weights only) / precomputed AdaLN projections |
| `SPARKSTREAMER_KV_OFFLOAD` | `0` | `0` \| `1` \| `auto`: raw K/V history on the host. One card, or multi-GPU chunk-causal AV only |
| `SPARKSTREAMER_KV_GPU_CHUNKS` | `1` | Committed chunks kept on the device when the history is on the host |
| `SPARKSTREAMER_HISTORY_CHUNKS` | `5` | History window. **A training contract value: do not change it** |
| `SPARKSTREAMER_ENCODER_LAYERWISE` / `_RESIDENT` / `_DEVICE` | `0` / - / - | Text encoder streaming, residency, device |
| `SPARKSTREAMER_PREFIX_MLP_CACHE` / `SPARKSTREAMER_SEGMENT_CACHE` / `SPARKSTREAMER_VISIBLE_BUFFER` | `0` / `0` / `0` | *tuning*: prefix caches; `VISIBLE_BUFFER` cannot be combined with host K/V |
| **Decode** | | |
| `SPARKSTREAMER_DECODE_ASYNC` | `0` | Async decode on its own stream (multi-GPU) |
| `SPARKSTREAMER_VAE_LAYERWISE` | `0` | Layerwise VAE decode |
| `SPARKSTREAMER_VAE_TILING` / `SPARKSTREAMER_VAE_TILES` / `SPARKSTREAMER_VAE_TILES_PIPELINE` | `0` / `0` / `0` | Tile-parallel decode (§5.1) |
| `SPARKSTREAMER_VIDEO_VAE_DEVICE` / `SPARKSTREAMER_VIDEO_VAE_DTYPE` | DiT device / `float32` | VAE placement and precision (`float16` for deployment) |
| `SPARKSTREAMER_FAST_VAE_GRAPH` / `SPARKSTREAMER_FAST_VAE_SPREAD` / `SPARKSTREAMER_FAST_VAE_DEVICES` | `1` / `1` / empty | *tuning*: VAE CUDA graphs on the fast path, spreading the last clips over idle cards, extra media devices |
| **Audio** | | |
| `SPARKSTREAMER_AUDIO_LAYOUT` / `SPARKSTREAMER_AUDIO_LAG` / `SPARKSTREAMER_AUDIO_WINDOW` | unset / `0` / `time_trim` | Audio contract for merged checkpoints (§7) |
| **Diagnostics** | | |
| `SPARKSTREAMER_WARMUP` | `1` | *debug*: warm-up forward before the first request |
| `SPARKSTREAMER_MEM_REPORT`, `SPARKSTREAMER_NVTX`, `SPARKSTREAMER_TOOL_CHUNK_TIME`, `SPARKSTREAMER_OFFLOAD_PROFILE` | off | *debug*: memory report, NVTX ranges, per-chunk timing (`vllm_infer.py`), stager report |

### 8.2 `model_config` keys

The pipeline reads these from `OmniDiffusionConfig.model_config`
(`vllm_infer.py` builds them from its flags):

| Key | Meaning |
|---|---|
| `sparkstreamer_checkpoint_path` / `sparkstreamer_checkpoint_weights` | Adapter checkpoint directory / `live` (default, `adapter.pt`) or `ema` |
| `sparkstreamer_merged_transformer` | Merged transformer directory. If set, the adapter path is not used |
| `sparkstreamer_quant` | `auto` \| `off` \| `on` (§6) |
| `sparkstreamer_rola_enabled`, `_rank`, `_topk_ratio`, `_block_size`, `_provider`, `_fallback`, `_dense_chunks`, `_force_current_block`, `_checkpoint_path` | RoLA (normally filled from the checkpoint contract; explicit values must match training) |
| `sparkstreamer_sgf_plus_split_rola` | Set automatically when an SGF+ writer carries its own RoLA |
| `sparkstreamer_text_encoder_device` / `sparkstreamer_text_encoder_resident` | Text encoder placement |
| `sparkstreamer_video_vae_device` | VAE device (rank 0 decodes) |
| `sparkstreamer_adaln_offload` / `sparkstreamer_offload_blocks` | Same as the corresponding environment variables |
| `sparkstreamer_silence_path` | Silence profile for prefix-audio checkpoints |
| `sparkstreamer_max_text_tokens` | Text token limit (default 4096) |
| `ar_diffusion_height` / `ar_diffusion_width` | Geometry (default 768 x 1344; multiples of 32; must match the training contract) |
| `ar_diffusion_session_capacity` | Concurrent sessions (default 1) |

---

## 9. Validation

### 9.1 The bit-exactness rule

Within one TP x SP layout and one quantization setting, turning any
optimization on or off must leave the output **bit-identical**. This covers
the fast path, K/V host offload, block streaming mode, async decode, and
layerwise VAE. Compare the `video_sha256` field of `<key>.json`. With
`--output-type latent` it hashes the latents, which isolates the DiT from the
decoder.

| Comparison | Expected | If not |
|---|---|---|
| Same layout + quantization, one optimization switch toggled | identical hashes | **Bug**: the optimization changed the math |
| Different TP / SP layout | hashes may differ | Not a bug: reduction order changed. Compare numerically |
| Quantized vs BF16 | different | Expected; judge per forward (below) |
| Tiled vs untiled decode | same latents, different pixels at seams | Expected |
| Two runs of the same configuration | identical | Seed, layout or quantization changed |

Recommended order when bringing up a new machine: start with every
optimization off, then turn on one switch at a time and check the hash each
time. A good order is weights -> `--opt on` -> decode strategy -> host K/V ->
packed quantization.

### 9.2 Comparing against the native reference

The native backend (this repository's trainer stack) is the reference for what
a checkpoint computes. To compare against it:

1. Export frozen 158-frame cases, with ground truth, from the native side:

   ```bash
   torchrun --standalone --nproc-per-node=1 scripts/sparkstreamer/eval_checkpoints.py \
       --config /path/to/stage-training-config.yaml \
       --checkpoint /path/to/run/<stage>/checkpoint_model_<step> \
       --plan /path/to/run/<stage>/validation/frozen-plan.json \
       --output-dir /path/to/unused --prepare-only --export-vllm-cases /path/to/cases
   ```

2. Run both backends on those cases with the same seed, weights, step count
   and history mode. `HISTORY=gt` commits ground-truth latents into the K/V
   history (the generated output stays generated), which matches training
   validation and keeps the two rollouts from drifting apart:

   ```bash
   BACKEND=native STAGE=5 RUN_ROOT=/path/to/run FRAMES=158 WEIGHTS=ema HISTORY="gt self" NPROC=4 \
       bash scripts/sparkstreamer/h3_infer.sh
   BACKEND=vllm STAGE=5 RUN_ROOT=/path/to/run FRAMES=158 WEIGHTS=ema HISTORY="gt self" \
       VLLM_CASES=/path/to/cases VLLM_PYTHON=/path/to/vllm-env/bin/python NPROC=4 TP=4 SP=1 \
       SAVE_LATENTS=1 bash scripts/sparkstreamer/h3_infer.sh
   ```

3. Compare latents (`--save-latents` /
   `<key>.latents.safetensors`) **per forward**, not end to end. As a guide,
   per-forward relative error is about 1% unquantized and about 5% quantized.
   End-to-end latents of a few-step autoregressive rollout can differ by much
   more without any bug (§10), so an end-to-end gap alone does not prove a
   problem.

Course stages 2-4 (`STAGE=2|3|4`, `VLLM_CASES` required) exist for this kind
of parity check. Stages 2/3 sample with N-step Euler (default 29; `STEPS`
2-64), and stage 4 with the four-step SGF sampler. The fast path and packed
quantization stay off for them.

### 9.3 Acceptance checklist

1. Smoke test: one case, `--output-type latent`, then a full decode. Check the
   five output files, 158 frames, and 32 kHz stereo audio of matching length.
2. Bit-exactness A/B for every optimization you enable (§9.1).
3. Per-forward parity against native (§9.2), unquantized and quantized.
4. Memory: record `peak_allocated_gib` from `<key>.json`. Keep headroom below
   the card limit, because the history window grows until chunk 5.
5. Quality: run your own evaluation. The serving path makes no claim about
   output quality.

### 9.4 Performance

All timings below are measured at 1344x768, 24 fps, stereo audio (TP4xSP1 on 4 GPUs, TP1 on 1 GPU, Triton RoLA, 4-step SGF + MXFP8). DiT time runs from the start of generation to the last latent; end to end adds video and audio decoding. The Hopper results are from the third request on one four-GPU system after two warm-ups. The RTX 5090 rows time the Stage-5 4-step MXFP8 model with randomly initialized RoLA weights and load-time MXFP8 packing (same architecture, format and 10% routing budget as the release); the Stage-7 release has not been timed on these cards.

#### Deployment Summary

| GPUs | Configuration | Frames (dur.) | First chunk | DiT | DiT / chunk | End to end (incl. decode) | Peak mem / GPU |
|---|---|---|---:|---:|---:|---:|---:|
| 4x H800 GPUs | Stage 7 release candidate (FP8 + TMA) | 481 (20 s, 29 chunks) | ~2.2 s | **33.0 s** (14.6 fps) | **1.14 s** | ~34.5 s | 62.8 GiB |
| 4x RTX 5090 | Stage 5 MXFP8, GPU KV + serial tile VAE | 481 (20 s, 29 chunks) | 5.70 s | 79.98 s | 2.76 s (2.83 s steady, chunks 7-29) | **96.62 s** | 31.06 GiB (803 MiB headroom) |
| 4x RTX 5090 | Stage 5 MXFP8, GPU KV + concurrent tile VAE | 158 (6.6 s, 10 chunks) | ~5.7 s | 28.46 s | 2.85 s | **30.65 s** (vs. 82.8 s for a 4-step BF16 run, 2.70x) | 31.35 GiB |
| 1x RTX 5090 | Stage 5 MXFP8, host KV + streamed blocks | 158 (6.6 s, 10 chunks) | ~21 s | 106.9 s | 10.69 s | **126.7 s** (vs. 175.1 s for the dense, unfused path) | 29.1 GiB |

#### Speedup over native H3

Against official 50-step native MiniMax-H3 (BF16, bidirectional, its own pipeline from prompt and first frame) on the same GPUs, 20 s (481-frame) rollout:

| GPUs | Scope | Native H3 | SparkStreamer | Speedup |
|---|---|---:|---:|---:|
| 4x Hopper GPUs | DiT | 726.9 s | 33.0 s (Stage 7) | 22.0x |
| 4x RTX 5090 | DiT | 2,000 s | 79.98 s (Stage 5) | 25.0x |
| 4x RTX 5090 | End to end | 2,250 s | 96.62 s (Stage 5) | 23.3x |

#### Four-GPU Hopper system, 20 s (481-frame) DiT-Only Ablation (`--output-type latent`, Stage 7 live)

| Attention | Weights | DiT time | FPS | vs. dense BF16 | vs. native H3 (726.9 s) | Peak mem / GPU |
|---|---|---:|---:|---:|---:|---:|
| dense (topk 1.0) | BF16 | 52.4 s | 9.2 | 1.00x | 13.87x | 58.1 GiB |
| sparse (topk 0.1) | BF16 | 38.2 s | 12.6 | 1.37x | 19.03x | 58.1 GiB |
| dense (topk 1.0) | MXFP8 (Hopper FP8) | 47.0 s | 10.2 | 1.12x | 15.47x | 62.8 GiB |
| **sparse (topk 0.1)** | **MXFP8 (Hopper FP8)** | **33.0 s** | **14.6** | **1.59x** | **22.03x** | **62.8 GiB** |

Notes:
- 4x RTX 5090 20 s breakdown (warm run after a 158-frame warm-up, excluding model load and FFmpeg write): DiT 79.98 s CPU wall clock / 80.91 s CUDA stream span (64.72 s denoising + 16.12 s KV commit on CUDA stream), video VAE 13.24 s (0.44 s/chunk), audio VAE 0.64 s, pixel conversion/transfer 2.29 s.
- On 4x RTX 5090 6.6 s, concurrent tile VAE cuts exposed decode from 16.67 s to 2.19 s (44.68 s -> 30.65 s end to end).
- On a single RTX 5090 block benchmark (TP4 per-rank shapes, synthetic top-0.1 routing), block-sparse attention + native MXFP8 cuts block time from 10.965 ms to 3.637 ms (-66.8%: attention 6.63 -> 1.50 ms, projections 4.34 -> 2.13 ms).

---

## 10. Known limitations

- **TP2 x SP2 on 4 x RTX 5090.** It ran to completion with host K/V, but its
  end-to-end latents differed from TP4 x SP1 by far more than reduction order
  explains. The video-latent relative RMS was about 42%. This is unexplained,
  so use TP4 x SP1 on 32 GB cards. Per-forward parity of TP2 x SP2 against
  native on other hardware was in the normal range. Validate any layout with
  §9 before you deploy it.
- **End-to-end amplification.** Kernels that agree per operation can still
  diverge end to end. The block-sparse Triton kernel at `topk=1` (all blocks
  selected) differs from dense attention by about 0.3% per operation, and
  about 0.1% per layer against SDPA. Yet a full 158-frame trajectory compared
  with a FlashAttention reference differed by about 20% relative RMS. The
  analysis attributes most of this to accumulation across the 50 layers x 5
  forwards inside a chunk, not to a kernel bug or to cross-chunk feedback.
  This is not fully closed. Use per-forward comparisons as the correctness
  criterion.
- **Hopper FP8 path.** The FP8 bridge changes the arithmetic (the block scale
  becomes a per-tensor scale). Its accuracy and speed must be measured on
  the target Hopper GPU independently of SM120 results. Before a full run, confirm
  that `torch._scaled_mm` or FlashInfer FP8 is available in your vLLM build
  (`check_qat_backend.py --verify`).
- **No packed kernels below SM89** (A100 and older). Those cards can run BF16
  or fake-quantized replay only. `emulate` is for numerics, not speed.
- **Packing an adapter needs multiple GPUs.** `SPARKSTREAMER_QAT_PACK=kernels`
  needs a TP-sharded base. A single card needs a packed merged export: use the
  released `merged/`, or write one from your own checkpoint with
  `scripts/sparkstreamer/export_packed_merged.py` (through the serving stack) or
  `export_packed_merged_offline.py` (no vLLM needed).
- **Stages.** vLLM serves AV-curriculum stages 2-6 (5 and 6 for deployment)
  and Stage1-R. A stage-7 checkpoint (the released model) has the SGF+ form
  of stage 6 and is served as stage 6. Bidirectional stage-0.5 and teacher-forcing stage-1
  checkpoints are refused at load time.
- **Online serving.** The reference deploy YAML runs one session at a time
  (`max_num_seqs: 1`, session capacity 1).

---

## 11. Troubleshooting

Start with the startup log. These lines identify most integration problems:
`[single-card] ...` (mode), `[sparkstreamer] raw KV on the host ...` (K/V plan),
`[sparkstreamer] staged N transformer blocks on the host` (streaming),
`[sparkstreamer] VAE layerwise ...`, `[sparkstreamer] VAE tiles split over N ranks`,
`[sparkstreamer] adaln precompute patched N projections`,
`QAT...:native|fp8|emulate active` (GEMM backend),
`[sparkstreamer] RoLA on: provider=...`, and
`[sparkstreamer] SPARKSTREAMER_FAST=1 ignored: <reason>`. `<key>.json` records
the deployment switches used for the run.

### Checkpoint and contract

| Symptom | Cause | Fix |
|---|---|---|
| `... checkpoint causal geometry or RoPE mode differs` | `chunk_latents` / `window_chunks` / `rollout_latents` / RoPE mode differ from what serving expects | Use the real checkpoint; never change `SPARKSTREAMER_HISTORY_CHUNKS` |
| `unsupported SparkStreamer audio layout: ...` | Manifest audio layout is neither prefix nor `chunk_causal` | Fix the manifest; set `SPARKSTREAMER_AUDIO_LAYOUT` for merged weights |
| No `audio` in the payload | AV path not active | Adapter manifest, or `SPARKSTREAMER_AUDIO_LAYOUT=chunk_causal` for merged weights |
| `SparkStreamer RoLA ... differs from the trained ...` | Runtime RoLA value differs from the contract | Remove the override or align rank/topk/block/dense chunks |
| `trained SparkStreamer RoLa needs its low-rank branch` | `SPARKSTREAMER_ROLA_LOWRANK=0` on a RoLA checkpoint | Unset it |
| `SPARKSTREAMER_STAGE=... needs ...` | Requested stage does not match the manifest | Use `--stage auto` or the stage the checkpoint was trained as |
| `SPARKSTREAMER_SGF_PLUS_WRITER adds a writer correction to a checkpoint that carries its writer` | Both a sidecar and a built-in writer | Use only one |

### Quantization

| Symptom | Cause | Fix |
|---|---|---|
| `sparkstreamer_quant=on needs a QAT-trained checkpoint (contract extras.qat)` | `on` with a checkpoint that was not QAT-trained | Use a QAT checkpoint, or `auto`/`off` |
| `sparkstreamer_quant (fake quantization) and quantization=qat (packed kernels) exclude each other` | Packed weights plus fake quantization | Use only one (§6) |
| `SPARKSTREAMER_QAT_PACK=kernels packs the QAT adapter path; ...` | Merged weights, or no QAT record | Use a QAT adapter, or a packed merged export without `QAT_PACK` |
| `this card (sm_XX) has no packed GEMM kernel` | Card below SM89 | Use SM89+ for packed weights, or BF16 / fake replay |
| `Expected all tensors to be on the same device ...` after packing | Packed codes not moved | Keep `_sync_packed_parameters()`; do not bypass session creation |
| OOM while packing on one card | Full BF16 base plus codes | Pack on TP-sharded multi-GPU, or use a packed merged export |
| Packed weights fail to load (missing `weight`) | Engine not told the weights are packed | Pass `--quantization qat` |

### Memory

| Symptom | Cause | Fix |
|---|---|---|
| 4 x 32 GB OOM at native resolution | TP2 x SP2 or BF16 weights | TP4 x SP1 with packed weights; layerwise or tile-parallel VAE |
| 1 x 32 GB OOM | Single-card mode off, or adapter/BF16 weights | `SPARKSTREAMER_SINGLE_CARD=1` with a packed merged export |
| `SparkStreamer AdaLN weight offload requires pre-merged transformer weights` | AdaLN offload on an adapter checkpoint | Use merged weights or turn AdaLN offload off |
| `SPARKSTREAMER_VISIBLE_BUFFER ... defeats SPARKSTREAMER_KV_OFFLOAD` | Mutually exclusive switches | Turn off `VISIBLE_BUFFER` |
| `SPARKSTREAMER_KV_OFFLOAD is a one-card plan; ...` | Host K/V on a multi-GPU video-only run | Only chunk-causal AV supports multi-GPU host K/V |
| Multi-GPU BF16 OOM after chunk 5 | The history window filled up | Packed weights, or (AV) `SPARKSTREAMER_KV_OFFLOAD=1 SPARKSTREAMER_KV_GPU_CHUNKS=1` |
| OOM at the first commit with tile-parallel decode | FP32 VAE copy per rank | Keep `SPARKSTREAMER_VAE_NARROW_HALF=1` |

### Decode and audio

| Symptom | Cause | Fix |
|---|---|---|
| `SPARKSTREAMER_VAE_TILES=1 was requested but tile-parallel decode was not installed` | `SPARKSTREAMER_VAE_TILING` unset | Set `SPARKSTREAMER_VAE_TILING=1` |
| Decode errors inside a VAE CUDA graph (e.g. a zero-size norm weight) with layerwise VAE + async decode + `--opt on` | VAE graph capture with streamed decoder weights | `SPARKSTREAMER_FAST_VAE_GRAPH=0` |
| Decode not hidden (time = DiT + decode) | Sync decode, or tile fan-in sharing the DiT communicator | `SPARKSTREAMER_DECODE_ASYNC=1`, or tile-parallel with `SPARKSTREAMER_VAE_TILES_PIPELINE=1` |

### Attention, cache and fast path

| Symptom | Cause | Fix |
|---|---|---|
| `SPARKSTREAMER_FAST=1 ignored: <reason>` | A gate in `fastpath.supported()` | Fix the named reason (§5.4) |
| Sparse checkpoint runs at dense speed | Provider is not `triton` | `--provider triton` |
| `SparkStreamer RoLA has no sparse kernel for this input ...` | `triton` asked for an unsupported dtype/head dim | Must be BF16 with head dim 64/128 |
| `SparkStreamer RoLA sparse provider failed ...` | FlashInfer op unavailable, `fallback=error` | Use `--provider triton` |
| `SparkStreamer fast path expects prefix + one five-frame chunk` | Layout is not prefix + current chunk | Check the geometry and request frames |
| `SparkStreamer raw KV history differs at layer=..., chunk=...` | History order broken | Do not skip chunks or change `HISTORY_CHUNKS` |
| `SparkStreamer requires 128-channel heads and 96-channel native MM-RoPE` | Model config differs from the release | 56 heads, head dim 128, patch (1,2,2) |
| SGF+ output drifts after commit | Prefix caches shared between writer and denoiser roles | Keep the role-keyed caches in `attention.py` |

### Communication

If the log shows `NCCL_SHM_DISABLE=1 disables the peer transport`, or NCCL
reports `nNodes=<world> localRanks=1` on one host, the ranks are talking over
TCP and TP collectives can cost seconds per chunk. Unset `NCCL_SHM_DISABLE`,
and on a single host also unset `NCCL_SOCKET_IFNAME`.

Do not change the reference semantics to make a run pass: the RoLA block map
rule (`rola.build_rola_block_map`), the role-keyed prefix caches, the
`attention._av_groups` key order, the row timesteps (`layout.build_row_timesteps`),
the SGF noise schedule (`sampling.sample_chunk`), `HISTORY_CHUNKS = 5`, and
byte-exact host K/V copies all define the trained model.
