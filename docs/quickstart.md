# Quickstart

This guide sets up SparkStreamer, checks a training plan for the AV curriculum
and runs inference on a curriculum checkpoint. Training needs audio-video
latents preencoded as `h3.158f.av1`; inference of a final stage needs the
MiniMax-H3 base bundle and the stage checkpoint.

For inference without a training run of your own,
[Released weights](inference.md#released-weights) downloads the released
stage-7 model,
[alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8](https://huggingface.co/alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8)
(gated, MiniMax H3 Community License); the MiniMax-H3 base bundle is
converted locally (step 2), and preencoded data is prepared from
[SolarWM-Data](datasets.md) or your own clips.

## 1. Set up the H3 environment

Follow [Runtime environments](environments/README.md), activate the
environment, and install SparkStreamer from the SparkDiffusion repository root:

```bash
export REPO_ROOT=/path/to/SparkDiffusion
cd "$REPO_ROOT"
python -m pip install -e .
sparkstreamer environment probe
```

Without an editable install, put the repository root on `PYTHONPATH` and use
`python -m sparkstreamer` wherever this guide writes
`sparkstreamer`.

## 2. Prepare the base model and data

- **Base model**: the MiniMax-H3 33B Diffusers bundle; every config reads it
  from `model.checkpoint_path`.
- **Training data**: audio-video latents in the `h3.158f.av1` format. Prepare
  them from raw clips with `sparkstreamer preencode`, as described in
  [Training: data preparation](training.md#data-preparation) and
  [per-sample audio](backends/minimax-h3.md#per-sample-audio-h3158fav1).
- **Checkpoints**: for inference only, the `checkpoint_model_<step>` directory
  of a final stage (5, 6 or 7).

## 3. Check a training plan

The launcher resolves every stage config and probes the paths without starting
a job. `--nodes` is required. Each stage has one config (stage 1 written for
24 GPUs, stages 2-7 for 32); other counts such as `--nodes 1` keep the global
batch with more gradient accumulation (see
[Custom GPU counts](training.md#custom-gpu-counts)):

```bash
export SPARKSTREAMER_TRAIN_ENV=/path/to/envs/sparkstreamer-train   # optional: defaults to the active Conda env / venv
bash scripts/sparkstreamer/launch_av_training.sh stage0p5-av --run-root /path/to/run --check --nodes 4
bash scripts/sparkstreamer/launch_av_training.sh all-a --run-root /path/to/run --check --nodes 4
```

Point the configs at your base model and data with `--set key=value`
(`model.checkpoint_path`, `data.index_root`, `data.transport.root`,
`data.silence_latents_path`, `data.encoder_contract_path`), then drop
`--check` to train. Topologies, stage hand-off, resume and memory options are
in [Training](training.md).

## 4. Run inference

**Released model.** Download the stage-7 weights and follow
[Released weights](inference.md#released-weights): one native prepare launch,
then `vllm_infer.py` on vLLM-Omni (or the native backend alone). The release
brings the checkpoint and the silence / encoder-contract files the model needs;
the MiniMax-H3 base is converted from the official weights.

**Your own runs.** `scripts/sparkstreamer/h3_infer.sh` runs any curriculum
stage from its run directory. Print the resolved settings and commands first,
then drop `DRY_RUN=1`:

```bash
bash scripts/sparkstreamer/h3_infer.sh STAGE=7 RUN_ROOT=/path/to/run DRY_RUN=1
```

`FRAMES=source` with `TEST_PLAN` / `TEST_SET_ROOT` generates source-length
videos; `BACKEND=vllm` runs stages 5-7 on vLLM-Omni. All switches are in
[Inference](inference.md); serving is in [Deployment](deployment.md).

## Next steps

- [Training](training.md): the AV curriculum, each method, and multi-node
  launches.
- [Inference](inference.md) and [Deployment](deployment.md).
- [MiniMax-H3 backend reference](backends/minimax-h3.md): checkpoint resume,
  full-length inference, preencoding, and audio options.
- [Dataset access](data-access.md): raw-WDS and preencoded latent options.

## License

The MiniMax-H3 base model and every adapter or checkpoint derived from it are subject to the
[MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE),
not to SparkStreamer's Apache-2.0 code license. It includes territorial
restrictions; review it before download, use, or redistribution.
