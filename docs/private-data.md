# Private data pipeline

SparkStreamer ships indexes and docs for the external SolarWM-Data corpus, but
the released recipes do not cover one on-ramp: turning your own AV clips (at least 158 frames,
6.6 s at 24 fps; test clips 170) and prompts into the same raw-WDS rows that preencoding, training, and
inference consume. This page documents that pipeline, which lives entirely in
`sparkstreamer/ingest/` and `sparkstreamer/data/split_index.py`:

```text
your AV clips + prompts
        │  sparkstreamer ingest
        ▼
raw-wds/<dataset>/  +  meta.jsonl.gz
        │  torchrun -m sparkstreamer preencode   (existing, released path)
        ▼
preencode output (index.jsonl, COMPLETE.json, encoder-contract.json, silence)
        │  sparkstreamer data split-index
        ▼
train-index / test-index / raw-test-index / inference-plan + set-overrides.txt
        │
        ├── training: pass set-overrides.txt to launch_av_training.sh
        └── inference: full-length inference plan (inference-plan.json)
```

It is the mirror image of the released data flow: ingest replaces
downloading released `raw-wds/`, and `split-index` replaces downloading the
released recipe indexes. Everything downstream (preencode, train, infer) is
unchanged and does not know the data is private.

## 1. Ingest: clips and prompts become raw-WDS

Write a manifest — a JSON array or a JSONL file — with one object per clip:

```json
{
  "key": "clip_0012",
  "video": "/data/private/clip_0012.mp4",
  "prompt": {"text": "a person walking in a garden, gentle camera pan"},
  "camera": "/data/private/clip_0012/camera.npz",
  "intrinsics": "/data/private/clip_0012/intrinsics.npy",
  "audio": "/data/private/clip_0012/audio.wav",
  "scene": "indoor",
  "split": "train"
}
```

| Field | Required | Notes |
|---|---|---|
| `key` | yes | one path component; becomes the row `key` and member-name prefix |
| `video` | yes | any container `decord` can open, with **at least 158 frames** (training); test clips need **at least 170** (stage-1 validation reads a 170-frame camera trajectory) |
| `caption` / `prompt` / `prompt.text` | no | row caption; `prompt` may be a string or `{"text": ...}` |
| `camera` | per frame, optional | NPZ with `c2w`, `w2c`, or `vipe_*` of shape `[T,4,4]`, `T >=` the clip's frame count; without it the sample gets a static identity track recorded as `default_static` |
| `intrinsics` | optional | NPY/NPZ with a `[3,3]` K, per-frame `[T,3,3]`, or a `[T,4]`/`[4]` `fx,fy,cx,cy` vector; pixel or normalized focal units are both handled |
| `audio` | optional | any audio ffmpeg reads; converted to the reader's 32 kHz mono/stereo WAV. Rows with audio must come from a **24 fps** source |
| `scene` | optional | row `scene`; falls back to the dataset name |
| `split` | optional | `train` or `test` (`test` needs 170 frames); when omitted, a salted hash of `key` assigns it (`--test-percent` controls the share), and clips shorter than 170 frames always go to `train` |

Run it (the output must be on a local filesystem; the final rename uses
`renameat2(RENAME_NOREPLACE)`, which network mounts do not support):

```bash
sparkstreamer ingest \
  --manifest manifest.json \
  --output /data/private/raw \
  --dataset custom \
  --samples-per-shard 8 \
  --workers 4 \
  --check
```

Ingest needs `decord` and Pillow (install `requirements-sparkstreamer.txt`)
plus a ffmpeg executable (`imageio-ffmpeg` is used when no other is found).

The result under `--output`:

- `raw-wds/<dataset>/<dataset>-raw-NNNNN-of-NNNNN.tar` — deterministic
  uncompressed tar shards (mtime 0, mode `0644`) with the `video_member`,
  `camera_member`, `manifest_member` naming the reader expects, plus
  `audio_member`/`intrinsics_member` when provided;
- `raw-wds/<dataset>/meta.jsonl.gz` — the canonical index, one row per sample
  with `sample_id`, `split`, `shard` identity fields, and per-member digests;
- `raw-wds/<dataset>/ingest-report.json` — a receipt with sample/split counts
  and the index/manifest digests.

Rows follow the [data contract](data-contract.md) exactly, which is what lets
`--check` replay the preencoder's real decoders (video resize/crop, camera
inversion, WAV windowing) over every staged sample before anything is
published.

## 2. Preencode the raw tree

Run the standard preencoder against the ingested index instead of a released
one; use `h3.158f.av1` as the format version when your clips have audio. Put
its output next to the ingest output, under the same parent directory: that
parent becomes the run's transport root in step 3.

```bash
torchrun --standalone --nproc-per-node=8 -m sparkstreamer preencode \
  --config sparkstreamer/configs/preencode-158f.yaml \
  --set model.checkpoint_path="$H3_BASE" \
  --set data.transport.kind=local \
  --set data.transport.root=/data/private/raw \
  --set data.index_root=/data/private/raw \
  --set data.index=raw-wds/custom/meta.jsonl.gz \
  --set preencode.format_version=h3.158f.av1 \
  --set preencode.output_root=/data/private/latent/custom-158f-av1 \
  --set runtime.output_dir=/data/private/runs/preencode-158f
```

The preencoder is unchanged: it reads the same raw-WDS contract as the
released data and writes the same `h3.158f.av1` artifacts (`index.jsonl`,
`COMPLETE.json`, `encoder-contract.json`, `silence/h3-silence-158f.safetensors`,
and latent shards under `shards/`).

## 3. Split indexes for training and inference

A run reads every shard through one transport root, but ingest writes raw
shard paths relative to its output (`raw-wds/...`) and the preencoder writes
latent shard paths relative to its own (`shards/...`). `split-index` rebases
both onto `--root`: a tree beneath the root is used in place and its rows'
`shard` gain the tree's path under the root (`raw/raw-wds/...`,
`latent/custom-158f-av1/shards/...`); a tree elsewhere is refused unless
`--place hardlink` or `--place copy` puts it under `<root>/<raw|latent>/<name>/`
(the same placement `data mix` uses).

```bash
sparkstreamer data split-index \
  --raw-index /data/private/raw/raw-wds/custom/meta.jsonl.gz \
  --latent-index /data/private/latent/custom-158f-av1/index.jsonl \
  --root /data/private \
  --output /data/private/indexes
```

It checks the two indexes agree (`COMPLETE.json` sample count, identical
`sample_id` sets, contract/silence files present), checks every shard resolves
beneath the root, and writes:

- `train-index.jsonl.gz` / `test-index.jsonl.gz` — latent rows split by the
  raw `split` field;
- `raw-test-index.jsonl.gz` — raw test rows (stage-1 validation reads their
  camera trajectories and skips rows shorter than 170 frames);
- `inference-plan.json` — a full-length plan over the raw test rows;
- copies of `encoder-contract.json` and `silence/h3-silence-158f.safetensors`;
- `set-overrides.txt` — `--set` lines for the transport root, `data.index_root`,
  the three indexes, the contract and silence paths, `data.preencode_version`
  and `validation.balance_by_dataset`;
- `split-report.json` — counts, placement, digests, warnings, and the config
  overrides as JSON.

Validation size: the released configs validate 12 cases (stage 1) and 48
(stages 2-7), and each case needs its own test clip per dataset. The report
warns when the test split is smaller; then lower the count with
`--set validation.sample_count=N`. The launcher rounds `N` up to whole
data-parallel waves for each stage (for example 12 on 24 GPUs with SP2, 16 on
32 GPUs with SP2), so keep at least that many test clips.

Run without `--latent-index` for a raw-only inference seam: `split-index`
then writes just `raw-test-index.jsonl.gz`, `inference-plan.json`, and the
report.

## 4. Consume the split

Train: launch any stage with the overrides file. The launcher applies `--set`
to every stage it runs:

```bash
bash scripts/sparkstreamer/launch_av_training.sh stage0p5-av --nodes 3 \
  --run-root /data/private/runs/custom \
  $(cat /data/private/indexes/set-overrides.txt)
```

Infer: long-video inference reads `inference-plan.json` with the transport
root as its dataset root, for example
`scripts/sparkstreamer/h3_infer.sh … FRAMES=source TEST_PLAN=/data/private/indexes/inference-plan.json TEST_SET_ROOT=/data/private`.
