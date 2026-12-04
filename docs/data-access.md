# Dataset access

SparkStreamer's H3 recipes train on **SolarWM-Data**, a dataset published by the
upstream SolarWM project. It is external to this repository: SparkDiffusion
does not host or redistribute it, and its terms are set by its publishers and
by the licenses of its source datasets. Adapted from SolarWM's dataset access
guide.

SolarWM-Data is distributed through several repositories because the complete
video and latent payloads are much larger than the release controls. Start
with the main dataset repository, then add the payload your workflow needs.

For the released H3 recipes, which use preencoded data, the simplest route is
to download the matching latent generation. Raw-WDS is not required for those
training runs; it is needed only for full raw-video access, H3 Stage1
validation over complete camera trajectories, or workflows that encode directly
from source videos.

Training or sampling on your own AV clips instead? See the
[private data pipeline](private-data.md): `sparkstreamer ingest` packages
private clips plus prompts into the same raw-WDS format, and
`sparkstreamer data split-index` produces the train/test/inference indexes a
run config consumes.

## Start here

| Goal | Download |
|---|---|
| Train a released H3 preencoded recipe | Main repository plus `minimax-h3-158f-768p-nomind-v1` |
| Inspect schemas or test the reader | Main SolarWM-Data repository only |
| Access the full video corpus or create new latents | Main repository plus `raw-wds/` |
| Run periodic validation or standalone inference | The payload referenced by the selected validation/inference index |
| Run H3 inference at the original test-video length | [Standalone test set v1](#standalone-test-set) |

The main release repository is available on
[Hugging Face](https://huggingface.co/datasets/junchaoh-cs/SolarWM-Data) and
[ModelScope](https://modelscope.cn/datasets/junchao2003/SolarWM-Data).
It contains the release metadata, licenses, recipe indexes, test-set controls,
the small self-contained `releases-v1/example/` catalog, and the optional
`SolarWM-Data-Annotation/` reconstruction package. It does **not** contain the
full `releases-v1/raw-wds/` or `releases-v1/latent-wds/` payloads.

```bash
python -m pip install --upgrade huggingface_hub
export DATA_HOME=/path/to/SolarWM-Data

hf download junchaoh-cs/SolarWM-Data \
  --repo-type dataset \
  --exclude "SolarWM-Data-Annotation/**" \
  --local-dir "$DATA_HOME"

export DATA_ROOT="$DATA_HOME/releases-v1"
```

The example archives are enough for schema inspection and reader/preencoding
smoke tests. They deliberately contain only one record per format and are not
a training corpus.

## Getting preencoded latents

Each latent generation is published in a separate dataset repository. Links
are in the [latent-WDS release list](latent-wds.md), including the
MiniMax-H3 158f generation used by the [quickstart](quickstart.md).

Keep the downloaded generation at `$DATA_ROOT/latent-wds/<generation>/`. The
main SolarWM-Data repository contains the matching recipe indexes; no raw-WDS
download is needed for a latent-only training run.

H3 validation selects cases automatically. Stage1 additionally reads the raw
test cameras to cover the complete rollout; Stage2 uses latent-WDS only. See
the [H3 backend reference](backends/minimax-h3.md).

## Getting raw-WDS

Raw-WDS provides the full processed video corpus. Download or reconstruct it
only when you need the raw videos, your own latent generation, or an index
that points to `raw-wds/`. Choose either reconstruction from the annotation
release or assisted access from the dataset publishers.

### Reconstruct from annotations

The annotation package is the
[`SolarWM-Data-Annotation/`](https://huggingface.co/datasets/junchaoh-cs/SolarWM-Data/tree/main/SolarWM-Data-Annotation)
directory in the same SolarWM-Data repository. Its reconstruction tools are
part of that external package, not of SparkStreamer. Download it without
fetching the rest of the data repository:

```bash
hf download junchaoh-cs/SolarWM-Data \
  --repo-type dataset \
  --include "SolarWM-Data-Annotation/**" \
  --local-dir "$DATA_HOME"

export ANNOTATION_REPO="$DATA_HOME/SolarWM-Data-Annotation"
```

This is an annotation-only release and contains no videos. It provides the
released camera trajectories, captions, metadata, public source identities,
and reconstruction tools for the complete corpus. Follow
`$ANNOTATION_REPO/README.md` to obtain the original videos from their source
publishers under the applicable terms and process them into the `raw-wds/`
layout.

Use the recipe indexes emitted by the reconstruction tools. Do not pair a
newly packed tar with an index for a separately distributed shard: local reads
check the declared byte size as well as the relative path.

### Request access assistance

If reconstructing the source media is impractical, the SolarWM-Data publishers
accept requests through their
[Dataset Access Form](https://docs.google.com/forms/d/e/1FAIpQLSfS-SLOiSRVDWwZ2kPl9ywN27aB6QplN0jpdKaBu-gG8aNsvQ/viewform).
This form is operated by the upstream project, not by SparkDiffusion.
Submission does not replace any upstream license or usage restriction.

## Standalone test set

The [SolarWM standalone test set v1](https://huggingface.co/datasets/junchaoh-cs/SolarWM-Data_test-set-v1)
contains raw test videos, captions, and full camera trajectories. Accept its
access terms on Hugging Face and authenticate before downloading:

```bash
hf auth login
export TEST_ROOT=/path/to/SolarWM-Data_test-set-v1
hf download junchaoh-cs/SolarWM-Data_test-set-v1 \
  --repo-type dataset --local-dir "$TEST_ROOT"
```

Keep `indexes/all.jsonl.gz` and `wds/` under this root. Use it as
`inference.dataset_root` for
[full-length H3 inference](backends/minimax-h3.md#full-length-inference).
This standalone package is separate from `releases-v1/test-set/`, which holds
the main release's test-index controls.

## Portable local layout

After combining the controls and the payloads you need, the relevant portion
of the tree looks like this:

```text
SolarWM-Data/
|-- SolarWM-Data-Annotation/  # optional raw-WDS reconstruction package
`-- releases-v1/
    |-- release.json
    |-- recipes/
    |-- test-set/
    |-- example/
    |-- licenses/
    |-- raw-wds/               # obtained through one raw-data route, when needed
    `-- latent-wds/            # one or more separately downloaded generations
```

Index rows use paths relative to `releases-v1/`; the same assembled tree can
be mounted at any local path. See the [data contract](data-contract.md) for
the runtime storage and integrity rules.

The standalone test set has its own root:

```text
SolarWM-Data_test-set-v1/
|-- indexes/all.jsonl.gz
`-- wds/
```

## Object-store streaming and optional cache warmup

Index rows always contain POSIX shard keys relative to the release directory,
so local and bucket reads differ only in the transport root:

```yaml
# Locally mounted storage
data:
  index_root: /path/to/SolarWM-Data/releases-v1
  transport:
    kind: local
    root: /path/to/SolarWM-Data/releases-v1
---
# GCS streaming: same release-relative rows, a local copy of the controls.
data:
  index_root: /path/to/SolarWM-Data/releases-v1
  transport:
    kind: gcs
    root: gs://your-bucket/SolarWM-Data/releases-v1
    cache_dir: /path/to/sparkstreamer-cache
    cache_max_gib: 256
```

Training uses on-demand reads and configured background prefetch by default.
To prepare GCS shards before starting training, use this optional command with
an explicit recipe index or a node-specific planned subset:

```bash
sparkstreamer data warm-cache /path/to/planned-index.jsonl.gz \
  --root gs://your-bucket/SolarWM-Data/releases-v1 \
  --cache-dir /path/to/sparkstreamer-cache --max-gib 4096
```

Use the same cache directory and capacity for training. The command uses four
download workers by default (`--workers`), reuses existing cache entries, and
retries transient timeouts for up to two hours by default
(`--timeout-seconds 7200`). It never advances training RNGs or sampler
cursors. The working set must fit in the cache; oversized indexes are rejected
before download. For a resume, provide the upcoming working set rather than
starting again from the beginning. Source data is never modified. Omitting
this step preserves the normal training path.
