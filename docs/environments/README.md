# Runtime environments

SparkStreamer needs its own environments. Do not reuse the SparkDiffusion DiT
environment from `requirements.txt`, and do not mix the two SparkStreamer
environments below:

| Environment | Used for | Pinned by |
|---|---|---|
| Trainer | `sparkstreamer train`, `infer`, `preencode`, tests | `requirements-sparkstreamer.txt` (Python 3.10) plus FlashAttention 2.8.3 |
| Serving | vLLM-Omni deployment | `scripts/sparkstreamer/install_serving.sh` |

The exact package versions are the ones in `requirements-sparkstreamer.txt` and
`scripts/sparkstreamer/install_serving.sh`; nearby compatible versions may work
but are not what the configs were run with.

## Trainer environment

### With the setup script

`scripts/sparkstreamer/setup_train_env.sh` creates a Conda environment from
`requirements-sparkstreamer.txt`, installs FlashAttention after PyTorch with
build isolation disabled, installs this repository in editable mode, and checks
the imports. It requires Linux x86_64 and is meant to run once on one node of
a shared filesystem; the multi-node launcher never installs anything.

```bash
export SPARKSTREAMER_ENV_ROOT=/path/to/shared/conda-env   # Conda root, caches, lock (default ~/sparkstreamer-env)
bash scripts/sparkstreamer/setup_train_env.sh --install
bash scripts/sparkstreamer/setup_train_env.sh --check      # default: verify only
bash scripts/sparkstreamer/setup_train_env.sh --gpu-check  # also a CUDA FlashAttention forward/backward
```

Other path overrides: `SPARKSTREAMER_CONDA_ROOT`, `SPARKSTREAMER_TRAIN_ENV` (the
environment prefix), `SPARKSTREAMER_ENV_NAME`, and `SPARKSTREAMER_CODE_ROOT`.

`launch_av_training.sh` picks the training Python in this order:
`SPARKSTREAMER_TRAIN_ENV`; the environment this script prepares (when it exists,
or when one of `SPARKSTREAMER_ENV_ROOT` / `SPARKSTREAMER_CONDA_ROOT` /
`SPARKSTREAMER_ENV_NAME` is set); the active Conda environment (`$CONDA_PREFIX`);
the active virtualenv (`$VIRTUAL_ENV`). With none of these it stops and says so.

### Manually

Install PyTorch first, then the rest of the requirements, then FlashAttention
with build isolation disabled (its build step imports the already installed
PyTorch), then this repository:

```bash
cd /path/to/SparkDiffusion
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip 'setuptools>=77' wheel packaging ninja
python -m pip install -r requirements-sparkstreamer.txt
python -m pip install --no-build-isolation 'flash-attn==2.8.3.post1'
python -m pip install --no-deps -e .
sparkstreamer environment probe
```

If PyTorch must come from a specific CUDA wheel index, install the
`torch`/`torchvision` versions pinned in `requirements-sparkstreamer.txt` from
that index before the `-r` step.

If the environment is managed by `uv` and intentionally has no pip module:

```bash
uv pip install --python /path/to/environment/bin/python --no-deps -e /path/to/SparkDiffusion
/path/to/environment/bin/python -m sparkstreamer environment probe
```

Without an editable install, `export PYTHONPATH=/path/to/SparkDiffusion` is enough for
`python -m sparkstreamer`.

**ARM hosts (Linux aarch64, e.g. GH200 / GB200).** PyPI has `decord` wheels for
x86_64 only, so the requirements skip it on aarch64. Training on pre-encoded
latents and vLLM serving do not use it. Raw-video paths do: preencoding,
`sparkstreamer ingest`, and source-length inference (`FRAMES=source`) fail with
an import error that names `decord`. For those, build decord from source with
FFmpeg development libraries installed, following
[its install guide](https://github.com/dmlc/decord#install-from-source), or run
those steps on an x86_64 host. `setup_train_env.sh` itself supports x86_64
only.

### Checks

```bash
sparkstreamer environment probe
(cd tests && python -m pytest -q)
```

Serving tests under `tests/serving/` are skipped unless vLLM-Omni
is importable.

## Serving environment

`scripts/sparkstreamer/install_serving.sh` installs into the active virtual
environment: vLLM, vLLM-Omni at a pinned commit with the patch from
`patches/`, and this repository, which registers the SparkStreamer vLLM-Omni
plugin.

```bash
python -m venv /path/to/venv-serving
source /path/to/venv-serving/bin/activate
bash scripts/sparkstreamer/install_serving.sh
# Reuse an existing vLLM-Omni checkout at the pinned commit instead of cloning:
VLLM_OMNI_SRC=/path/to/vllm-omni bash scripts/sparkstreamer/install_serving.sh
```

See [Deployment](../deployment.md) for running the server.
