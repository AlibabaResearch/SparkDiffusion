# SparkStreamer on Radeon AI PRO R9700

One Radeon AI PRO R9700 (gfx1201, 29.86 GiB visible VRAM) completed one 158-frame Stage 7 request using CPU offload. The run used the released packed MXFP8 transformer, its SGF+ writer correction and the raw image/caption path below. The card was dedicated to this single request.

| Measurement | Result |
| --- | ---: |
| Video checked by decoding the muxed MP4 | 158 frames at 1344 × 768, 24 fps, 6.583 s |
| Audio checked in the muxed MP4 | 32 kHz, stereo AAC |
| Model loading | 45.7 s |
| Generation including conditioning and decoding | 827.9 s |
| Process wall time including startup and writing media | 900.2 s |
| Peak GPU tensor allocation reported by PyTorch | 23.37 GiB |
| Peak whole-card VRAM sampled at 1 s intervals | 28.79 GiB |
| Peak host process RSS | 161.23 GiB |

The cold process used PyTorch 2.13.0+git733fca1, HIP 7.2.53211, Triton 3.8.0 and vLLM 0.31.0+rocm723. The image digest was `sha256:749f6f3f944f12af49966ac523c1f8573e4b229594b541954bd5f879b4496b1f`. In this environment 396 serving, conversion and runner tests passed and six tests were skipped.

The sample used seed 42. The SHA-256 of the muxed MP4 was `40f3686905e2bc700d6c7551eb427eb5153d98fc635503fa80e1b3aa28f591cc`. The Stage 7 transformer shards and writer correction matched the release provenance, and the VAE and text encoder source weights matched the pinned base release. This single-case run establishes resource use and media decoding. Numerical comparison with an NVIDIA end-to-end reference remains open.

## Operator checks

Select the render node by PCI bus ID. On a shared host, check both GPU reservations and current memory usage. The container receives only the specified render node and sees it as device zero.

```bash
rocm-smi --showbus --showmeminfo vram
ls -l /dev/dri/by-path/*-render
export RENDER_NODE=/dev/dri/by-path/pci-0000:23:00.0-render  # replace with your assigned device
export RENDER_NODE=$(readlink -f "$RENDER_NODE")
export IMAGE=vllm/vllm-openai-rocm:nightly-6d4562c59b97b4e35d459ff9389e71b6fe4995de
docker run --rm --device=/dev/kfd --device="$RENDER_NODE" \
  -v "$PWD:/work:ro" -w /work -e PYTHONPATH=/work -e PYTHONDONTWRITEBYTECODE=1 \
  --entrypoint bash "$IMAGE" -ec '
    python -c "import torch; assert torch.version.hip and torch.cuda.device_count() == 1"
    python scripts/sparkstreamer/check_qat_backend.py --verify
    python -m pytest --noconftest -p no:cacheprovider -qs tests/serving/test_r9700.py tests/serving/test_qat_backend.py
  '
```

On gfx1201, automatic GEMM dispatch uses the `emulate` kernel. It stores block-scaled MXFP8 codes, decodes one tile into BF16 at a time, and accumulates the product in FP32. Automatic RoLA dispatch uses the Triton block-sparse kernel.

| Single-card check | Reference | Relative RMS error |
| --- | --- | ---: |
| Packed projection through the vLLM linear method, including ragged dimensions | CPU FP32 product of the decoded operands | 0.166% |
| Released block 0 key projection, 16 × 5376 input and 7168 outputs | CPU FP32 product of the decoded operands | 0.166% |
| Routed attention with partial blocks and a prefix | CPU FP32 scaled dot-product attention with the same mask | 0.217% |
| MXFP8 GEMM, 512 × 5376 input and 7168 output features | Unquantized BF16 linear | 3.772% |

These measurements used PyTorch 2.12.0+git6bbd260, HIP 7.2.53211, Triton 3.7.1 and vLLM 0.28.1rc1.dev87. The projection benchmark measured 1.184 ms for packed GEMM and 0.339 ms for BF16, excluding activation quantization. The end-to-end serving environment uses the upstream vLLM 0.31.0 pin.

## Single-card Stage 7 run

Use the ROCm vLLM 0.31.0 image for the complete pipeline. The nightly image used for the first GEMM measurements has an older multimodal API. Mount the repository, a writable run directory, and both model directories. The example assumes `RENDER_NODE` was resolved above and the three host directories already exist.

```bash
export RUN=/path/to/sparkstreamer-run
export BASE=/path/to/MiniMax-H3-serving
export STAGE7=/path/to/SparkStreamer-H3-Stage7
docker run --rm -it --device=/dev/kfd --device="$RENDER_NODE" \
  --group-add "$(stat -c %g "$RENDER_NODE")" --user "$(id -u):$(id -g)" \
  --ulimit memlock=-1:-1 --shm-size=8g \
  -v "$PWD:/work" -v "$RUN:/run/h3" -v "$BASE:/base" -v "$STAGE7:/stage7" \
  -e HOME=/run/h3 -e USER=runner -w /work \
  --entrypoint bash vllm/vllm-openai-rocm:v0.31.0
```

Inside the container, create a virtual environment that inherits the ROCm binaries. The installer applies the pinned vLLM-Omni patches and installs the serving plugin.

```bash
python -m venv --system-site-packages /run/h3/venv
source /run/h3/venv/bin/activate
VLLM_OMNI_SRC=/run/h3/vllm-omni bash scripts/sparkstreamer/install_serving.sh --rocm
python -c 'import torch; assert torch.version.hip and torch.cuda.device_count() == 1; print(torch.cuda.get_device_properties(0))'
```

Fetch the release components under the MiniMax H3 Community License. The `--merged-components-only` conversion links the base encoders, schedulers and configuration into the runtime bundle and writes the corrected VAE decoder alongside them. Keep the base mounted at the same path on later runs.

```bash
hf download alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8 \
  --revision 266c899f3824b9a664d954240eab07ffb4035d83 --local-dir /stage7 \
  --include 'merged/*' 'h3_silence*' encoder_contract.json LICENSE NOTICE PROVENANCE.json config.json
hf download MiniMaxAI/MiniMax-H3 \
  --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc --local-dir /base \
  --include model_index.json 'text_encoder/*' 'vae/*' 'tokenizer/*' 'audio_vae/*' \
  'processor/*' 'scheduler/*' 'audio_scheduler/*' transformer/config.json LICENSE \
  'FL2VA/video_vae/source/*.safetensors'
python scripts/sparkstreamer/convert_h3_training_weights.py --merged-components-only \
  --source /base/FL2VA --compat /base --output /run/h3/bundle
```

To reproduce the 158-frame input, extract a frame from the repository demo and supply a stationary camera in pixel coordinates. A raw case exercises the text and first-frame encoders during inference.

```bash
python - <<'PY'
import json
import subprocess
from pathlib import Path

from imageio_ffmpeg import get_ffmpeg_exe

run = Path("/run/h3")
key = "r9700-158f"
case = run / "cases" / key
case.mkdir(parents=True, exist_ok=True)
subprocess.run([get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-y", "-ss", "5",
                "-i", "assets/sparkstreamer-demo.mp4", "-frames:v", "1", "-vf",
                "scale=1344:768:force_original_aspect_ratio=increase,crop=1344:768",
                str(case / "first.png")], check=True)
identity = [[int(i == j) for j in range(4)] for i in range(4)]
camera = {"schema": "sparkstreamer.camera_trajectory.v1", "c2w": [identity] * 158,
          "intrinsics": [[1050, 0, 672], [0, 1050, 384], [0, 0, 1]]}
(case / "camera.json").write_text(json.dumps(camera))
plan = [{"key": key, "num_frames": 158, "fps": 24, "validation_noise_seed": 42,
         "caption": "Continue the scene from the reference image, with a steady camera and natural ambient sound."}]
(run / "plan.json").write_text(json.dumps(plan))
PY

export SPARKSTREAMER_SINGLE_CARD=1 SPARKSTREAMER_VIDEO_VAE_DTYPE=float16 SPARKSTREAMER_VAE_TILING=1
export PYTORCH_ALLOC_CONF=pinned_max_round_threshold_mb:64
python scripts/sparkstreamer/vllm_infer.py --bundle /run/h3/bundle \
  --merged /stage7/merged --silence /stage7/h3_silence_153_158_170.safetensors \
  --plan /run/h3/plan.json --cases /run/h3/cases --raw-cases \
  --frames 158 --tp 1 --sp 1 --provider triton --opt off --output-dir /run/h3/output
```

The runner writes the muxed clip as `output/r9700-158f.av.mp4`. The adjacent JSON records load time, generation time, peak GPU allocation and input fingerprints. On a host with FFmpeg installed, count the decoded frames and inspect the audio stream using `ffprobe`.

```bash
ffprobe -v error -count_frames \
  -show_entries stream=codec_name,width,height,avg_frame_rate,nb_read_frames,sample_rate,channels:format=duration \
  -of json "$RUN/output/r9700-158f.av.mp4"
```
