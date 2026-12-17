# SparkStreamer documentation

SparkStreamer (`sparkstreamer/`) is SparkDiffusion's trainer and
inference runtime for block-causal autoregressive (AR) audio-video generation
on MiniMax-H3. It is a modified copy of the
[SolarWM](https://github.com/Junchao-cs/SolarWM) trainer (Apache-2.0, by
Junchao Huang et al.), extended with chunk-causal audio, RoLA sparse attention,
causal distillation, QAT, and a vLLM-Omni serving path. Several pages here are
adapted from SolarWM's documentation.

MiniMax-H3 (`minimax_h3`) is the only backend in this repository. The Wan 2.2
and LTX-2.5 backends of upstream SolarWM are not included.

## Run

```bash
# From the repository root, with the H3 environment active.
python -m pip install -e .        # or: export PYTHONPATH="$PWD"
sparkstreamer environment probe     # same as: python -m sparkstreamer environment probe
```

Configs live in `sparkstreamer/configs/`, helper scripts in
`scripts/sparkstreamer/`, and tests in `tests/`:

```bash
cd tests && python -m pytest
```

## Pages

Getting started

- [Quickstart](quickstart.md): environment, checking a curriculum training
  plan, and inference of a curriculum checkpoint.
- [Runtime environments](environments/README.md): the H3 Python/CUDA stack.

Training, inference, and serving

- [Training](training.md): stage recipes, the AV curriculum, and the
  multi-node launcher.
- [Inference](inference.md): checkpoint evaluation and offline generation.
- [Deployment](deployment.md): serving with vLLM-Omni.
- [MiniMax-H3 backend reference](backends/minimax-h3.md): stage commands,
  per-sample audio, chunk-causal audio, and joint audio-video DMD.

Design and data

- [Architecture](architecture.md)
- [Data contract](data-contract.md)
- [Private data pipeline](private-data.md): turn your own AV clips and prompts
  into training/inference-ready raw-WDS and run indexes.
- [SolarWM-Data overview](datasets.md) (external dataset)
- [Dataset access](data-access.md) (external dataset)
- [Latent-WDS releases](latent-wds.md) (external dataset)

## Compatibility identifiers

Persisted identifiers use the `sparkstreamer` prefix: schema strings such as
`sparkstreamer.run.v1` and `sparkstreamer.checkpoint.v2`,
`checkpoint.format: sparkstreamer`, and the H3 `model_type` `sparkstreamer_h3`.
The stage names (`stage0p5`, `stage1`, `stage2`) are unchanged. Checkpoints
and run configs written under the earlier `solarwm` names, including the
upstream SolarWM weight packages, are not read directly; convert a copy with

```bash
python scripts/sparkstreamer/convert_pre_rename_checkpoint.py OLD_DIR NEW_DIR --check
python scripts/sparkstreamer/convert_pre_rename_checkpoint.py --yaml OLD.yaml NEW.yaml
```

The conversion renames format names and keys only; tensors are copied byte for
byte and paths are left as they are. Preencoded data written under the earlier
names (including SolarWM-Data latents) is not converted yet.

## License

SparkStreamer code is Apache-2.0; see [LICENSE](../LICENSE.txt) and
[NOTICE](../NOTICE). The MiniMax-H3 base model, and any adapters or
checkpoints derived from it (including the SolarWM-H3 weights), are **not**
covered by the Apache-2.0 code license. They remain subject to the
[MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE),
which includes territorial restrictions. Review it before download, use, or
redistribution. SolarWM-Data and its source datasets carry their own terms;
see the `licenses/` directory of that release.
