<h1 align="center">SparkStreamer</h1>

<h3 align="center">从 33B 离线生成器到消费级 GPU 上的流式音视频生成,<a href="../README_zh.md">SparkDiffusion</a> 的一部分</h3>

<p align="center">
  <a href="README.md">English</a> | <a href="README_zh.md">简体中文</a>
</p>

---

## 最新动态

- **2026-12-05**:SparkStreamer 的 ComfyUI 节点:[ComfyUI-SparkStreamer](https://github.com/AndreiB180/ComfyUI-SparkStreamer),
  已上架 [Comfy 节点商店](https://registry.comfy.org/nodes/sparkstreamer),可以在 ComfyUI-Manager 里安装。节点用发布权重跑下面的推理。
- **2026-12-04**:SparkStreamer 作为 SparkDiffusion 的一部分发布,包含七阶段 AV 课程的训练代码和
  vLLM-Omni 部署插件。论文:[arXiv:2612.04263](https://arxiv.org/abs/2612.04263);权重:
  [alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8](https://huggingface.co/alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8)
  (详见 [模型权重](#模型权重))。

## 项目简介

SparkStreamer **逐块**生成长音视频:每个块只关注历史和自身,不会看到之后的块,因此生成和
VAE 解码可以在请求进行中流式完成。一次会话以文本、首帧和相机轨迹为条件。

- **底座**:MiniMax-H3(33B 音视频 DiT)。学生模型是冻结底座上的一组 LoRA / RoLA 适配器。
- **训练**:七阶段 AV 课程,把双向多步底座训练成带 RoLA 稀疏注意力和 MXFP8 量化感知训练的
  4 步块因果学生模型。
- **部署**:vLLM-Omni 插件,支持流式解码、KV 卸载、块稀疏 RoLA 算子和打包 MXFP8 GEMM,
  可在多卡上运行(单卡要用打包合并的 transformer,本次未发布)。

```
文本 + 首帧 + 相机轨迹
   ├─ 文本 / 图像编码器          每个会话一次
   └─ 对 chunk 0..N-1:
        ├─ 生成   4 步去噪 + 1 次 commit 前向(写入后续块读取的 KV)
        │         50 个 DiT block:注意力(稠密或块稀疏 RoLA)+ FFN
        └─ 解码   对已提交的块做 VAE 解码,与下一块的生成重叠
```

<div align="center">
  <video src="https://github.com/user-attachments/assets/857d3a23-b4f4-40a4-8e23-5ace89737667" width="70%" controls></video>
</div>

播放器加载不出来时可以[下载演示视频](../assets/sparkstreamer-demo.mp4)。

## 核心特性

- **块因果音视频**:音频 latent 与视频遵循同一套分块调度,两路一起因果生成。
- **RoLA 稀疏低秩注意力**:用于因果学生模型,推理端使用 Triton 块稀疏算子(H100 / H200 上有
  SM90 TMA 版本)。
- **4 步蒸馏**:因果一致性蒸馏,然后是带音视频联合 DMD 的 Self Gradient Forcing(SGF),
  最后是 writer / denoiser 分角色 LoRA 的 SGF+。
- **MXFP8 QAT 精确回放**:量化在训练中学习,推理端只做回放,没有训练后量化。
- **长度外推**:发布阶段使用混合长度 rollout(最长 145 个 latent)训练,可生成超过 158 帧训练
  片段的长视频。
- **从消费级显卡到整机部署**:多卡路径使用张量 / 序列并行和分块并行 VAE 解码;单卡路径从主机流式加载
  权重和 KV(33B 跑在一张 32 GiB 显卡上,要用打包合并的 transformer,本次未发布)。

## 模型权重

发布的模型是**阶段 7** 的 checkpoint(`causal-few-rola-d2-dmd-cd-sgfplus-extrap`,第 600 步:块因果
音视频、RoLA 稀疏注意力、SGF+ 四步采样、MXFP8 QAT),发布在
[alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8](https://huggingface.co/alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8)
(MiniMax H3 社区许可协议)。所有文件都在仓库根目录,下载目录就是 checkpoint 目录:

- `adapter.pt`(**live 权重,即发布模型**)、`ema.pt`(EMA,供对比)、`checkpoint-manifest.json` 和
  `COMPLETE.json`,以及模型卡、许可证和来源记录。只用于推理,不含续训所需的优化器状态;
- `h3_silence_153_158_170.safetensors` 和 `encoder_contract.json`:训练数据的静音 latent 和编码器约定,
  推理时请使用这两份文件。

MiniMax-H3 底座不在发布内容里:请用 `scripts/sparkstreamer/convert_h3_training_weights.py` 把官方
[MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) 权重转换为 Diffusers 格式,适配器加载在它上面。

本次不发布单张 32 GB 显卡使用的打包合并 transformer。
命令见 [发布权重](../docs/inference.md#released-weights)。

MiniMax-H3 底座及由其派生的所有适配器和 checkpoint 受
[MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)
约束,不适用本仓库代码的 Apache-2.0 许可证。该许可证带有地域和使用限制,下载、使用或再分发前请先查阅。

## 仓库结构

| 路径 | 用途 |
| --- | --- |
| `sparkstreamer/backends/minimax_h3/` | MiniMax-H3 训练器:模型封装、AV 课程、RoLA、蒸馏、QAT、推理 |
| `sparkstreamer/serving/` | vLLM-Omni 插件:pipeline、transformer、注意力、RoLA 算子、VAE、KV 缓存、量化 |
| `sparkstreamer/{config,data,training,checkpoint,runtime,preencode,inference}/` | 共用训练核心:配置 schema、数据加载、训练循环、checkpoint 约定 |
| `sparkstreamer/cli.py` | `sparkstreamer` 命令(`train`、`infer`、`preencode`、`config`、`data`、`environment`) |
| `sparkstreamer/configs/` | 各阶段的训练与推理配置 |
| `scripts/sparkstreamer/` | 课程启动脚本、推理总入口、部署入口、环境安装脚本、性能测试脚本 |
| `patches/` | 部署插件所需的 vLLM-Omni 补丁 |
| `tests/` | CPU 测试(`tests/serving/` 需要 vLLM-Omni) |
| `docs/` | 训练、推理、部署与数据文档 |

## 安装

SparkStreamer 使用独立的环境,与 SparkDiffusion(Wan)环境分开。

**训练**(Linux、CUDA GPU、Python 3.10):`requirements-sparkstreamer.txt` 固定了 PyTorch 2.13、
Diffusers 0.40 与 Transformers 5.12;FlashAttention 在 PyTorch 之后单独安装。

```bash
bash scripts/sparkstreamer/setup_train_env.sh --install   # 创建环境
bash scripts/sparkstreamer/setup_train_env.sh --check     # 检查已有环境
python -m pip install -e .
sparkstreamer environment probe
```

**部署**:vLLM 0.31.0 与 vLLM-Omni `639abb2a9`,并打上 `patches/vllm-omni-639abb2a9.patch`。
安装脚本会装好两者,并把 SparkStreamer 注册为 vLLM-Omni 插件(`vllm_omni.general_plugins`)。

```bash
bash scripts/sparkstreamer/install_serving.sh
python -c "import sparkstreamer.serving as s; s.register(); print('PLUGIN_OK')"
python scripts/sparkstreamer/check_qat_backend.py --verify
```

详见 [运行环境](../docs/environments/README.md)。

## 快速开始

### 用发布权重推理

推荐使用 vLLM-Omni 后端。先用原生 prepare 阶段为每个样例写好条件(文本、锚帧 latent、相机),
再由 `vllm_infer.py` 在四张卡上生成,加载时打包成 MXFP8(`PKG` 是[发布权重](#模型权重)的下载目录,`BASE` 是转换后的 MiniMax-H3 底座):

```bash
CONFIG=sparkstreamer/configs/infer-causal-few-rola-d2-dmd-cd-sgfplus-source-length-sp8.yaml
torchrun --standalone --nproc-per-node=8 -m sparkstreamer infer --config $CONFIG \
  --set model.checkpoint_path=$BASE \
  --set checkpoint.resume_from=$PKG --set checkpoint.weight_source=live \
  --set inference.expected_step=600 --set inference.phase=prepare \
  --set inference.plan=plan.json --set inference.dataset_root=/path/to/test-set \
  --set inference.work_dir=/path/to/work --set runtime.output_dir=/path/to/out/prepare \
  --set data.silence_latents_path=$PKG/h3_silence_153_158_170.safetensors \
  --set data.encoder_contract_path=$PKG/encoder_contract.json

SPARKSTREAMER_QAT_PACK=kernels SPARKSTREAMER_VAE_TILING=1 SPARKSTREAMER_VAE_TILES=1 \
SPARKSTREAMER_VAE_TILES_PIPELINE=1 SPARKSTREAMER_FAST_VAE_GRAPH=0 \
torchrun --standalone --nproc-per-node=4 scripts/sparkstreamer/vllm_infer.py \
  --bundle $BASE --checkpoint $PKG --weights live \
  --silence $PKG/h3_silence_153_158_170.safetensors \
  --plan plan.json --cases /path/to/work/cases --frames source \
  --tp 4 --sp 1 --quant on --opt on --provider triton --output-dir /path/to/out/vllm
```

只用原生后端、plan 文件的写法、四卡节点的设置,见 [发布权重](../docs/inference.md#released-weights)。
想在 ComfyUI 里跑同样的原生或 vLLM-Omni 推理,见 [ComfyUI-SparkStreamer](https://github.com/AndreiB180/ComfyUI-SparkStreamer)。

### 在自己的训练结果上推理

对自己训练出的 checkpoint,所有 AV 课程阶段和两种后端共用一个入口 `scripts/sparkstreamer/h3_infer.sh`。它读取该阶段的
`resolved-config.json`,检查请求的组合是否属于该阶段训练过的设置,再调用底层入口。先打印解析后的
设置与命令:

```bash
bash scripts/sparkstreamer/h3_infer.sh STAGE=7 RUN_ROOT=/path/to/run DRY_RUN=1
```

去掉 `DRY_RUN=1` 即开始采样。`BACKEND=native`(默认)在本仓库代码上运行任意阶段;
`BACKEND=vllm` 在 vLLM-Omni 上运行阶段 5-7。`FRAMES=source` 配合 `TEST_PLAN` / `TEST_SET_ROOT`
生成原始长度的长视频。完整开关见 [推理文档](../docs/inference.md)。

### 部署

部署入口在单卡或多卡上运行一组预编码好的样例。使用打包合并的 transformer(本次未发布,见
[部署文档](../docs/deployment.md))时,例如四卡:

```bash
SPARKSTREAMER_ALLOW_TP=1 SPARKSTREAMER_VIDEO_VAE_DTYPE=float16 \
SPARKSTREAMER_VAE_TILING=1 SPARKSTREAMER_VAE_TILES=1 \
torchrun --standalone --nproc-per-node=4 scripts/sparkstreamer/vllm_infer.py \
  --bundle /path/to/models --merged /path/to/merged-mxfp8 \
  --plan plan.json --cases /path/to/cases \
  --frames 158 --tp 4 --sp 1 --opt on --output-dir /path/to/out
```

其他硬件配置见 [推理部署](#推理部署)。

## 训练:AV 课程

| 阶段 | 名称 | 训练内容 | 起点 |
| --- | --- | --- | --- |
| 1 | `stage0p5-av` | 双向多步 flow matching | MiniMax-H3 底座 |
| 2 | `causal-multi-dense-fm` | teacher forcing 的块因果 flow matching,稠密注意力 | 阶段 1(EMA) |
| 3 | `causal-multi-rola-d2-fm` | 同上,使用 RoLA 稀疏注意力 | 阶段 2 |
| 4 | `causal-few-rola-d2-cd` | 因果一致性蒸馏到 4 步采样器 | 阶段 3 |
| 5 | `causal-few-rola-d2-dmd-cd` | SGF + 音视频联合 DMD,MXFP8 QAT | 阶段 4 |
| 6 | `causal-few-rola-d2-dmd-cd-sgfplus` | SGF+(writer / denoiser 分角色 LoRA),QAT | 阶段 5 |
| 7 | `causal-few-rola-d2-dmd-cd-sgfplus-extrap` | 阶段 6 加混合长度 rollout,最长 145 个 latent(发布模型) | 阶段 6 |

启动脚本按顺序训练阶段 2-7,每个阶段从上一阶段的最终 checkpoint 开始:

```bash
# 只看计划:拓扑、batch、配置与交接点,不会启动任务
bash scripts/sparkstreamer/launch_av_training.sh all-a --run-root /path/to/run --check --nodes 4
# 依次训练阶段 2-7,多机任务中每个节点各执行一次
bash scripts/sparkstreamer/launch_av_training.sh all-a --run-root /path/to/run --nodes 4
# 在一台 8 卡机器上只跑单个阶段(自动调整梯度累积,保持全局 batch 不变)
bash scripts/sparkstreamer/launch_av_training.sh causal-few-rola-d2-cd --run-root /path/to/run --nodes 1
```

`--nodes N [--gpus-per-node 8|4]` 支持任何能整除该阶段全局 batch 的卡数,见
[自定义 GPU 数量](../docs/training.md#custom-gpu-counts)。

`sparkstreamer/configs/` 下的训练配置,每个阶段一份(即发布模型的训练配方):

| 阶段 | 启动名 | 配置 | 卡数 / SP | 步数 | 全局 batch |
| --- | --- | --- | ---: | ---: | ---: |
| 1 | `stage0p5-av` | `sparkstreamer/configs/stage0p5-av.yaml` | 24 / 2 | 400 | 48 |
| 2 | `causal-multi-dense-fm` | `sparkstreamer/configs/causal-multi-dense-fm.yaml` | 32 / 2 | 618 | 96 |
| 3 | `causal-multi-rola-d2-fm` | `sparkstreamer/configs/causal-multi-rola-d2-fm.yaml` | 32 / 2 | 412 | 96 |
| 4 | `causal-few-rola-d2-cd` | `sparkstreamer/configs/causal-few-rola-d2-cd.yaml` | 32 / 2 | 412 | 96 |
| 5 | `causal-few-rola-d2-dmd-cd` | `sparkstreamer/configs/causal-few-rola-d2-dmd-cd.yaml` | 32 / 4 | 1036 | 48 |
| 6 | `causal-few-rola-d2-dmd-cd-sgfplus` | `sparkstreamer/configs/causal-few-rola-d2-dmd-cd-sgfplus.yaml` | 32 / 4 | 1036 | 48 |
| 7 | `causal-few-rola-d2-dmd-cd-sgfplus-extrap` | `sparkstreamer/configs/causal-few-rola-d2-dmd-cd-sgfplus-extrap.yaml` | 32 / 4 | 600 | 48 |


训练前先把数据预编码成 latent(`sparkstreamer preencode`)。各方法、数据准备、阶段交接、续训、
EMA 与显存选项见 [训练文档](../docs/training.md);[快速上手](../docs/quickstart.md) 从安装
讲到检查训练计划和第一次推理。

## 推理部署

部署代码是 `sparkstreamer/serving/` 下的 vLLM-Omni 插件。每次部署要确定四件事:解码方式(VAE 从
主机流式加载、常驻并分块并行解码、逐层解码或两阶段解码)、注意力实现(块稀疏 Triton RoLA 算子只在
provider 为 `triton` 时启用)、GEMM 后端(SM100 / SM120 走原生 block-scaled MXFP8 MMA,
H100 / H200 走 FP8 路径),以及是否开启快速路径(缓存条件 K/V、融合 RoPE + PRoPE)。

| 配置 | 硬件与长度 | 路径 |
| --- | --- | --- |
| A | 1 张 RTX 5090(32 GiB),158 帧 | 单卡:权重和 KV 从主机流式加载(要用打包合并的 transformer,本次未发布) |
| B | 4 张 RTX 5090,158 帧 | 张量并行、分块并行 VAE 解码、快速路径 |
| C | 4 张 RTX 5090,481 帧(20 秒) | 在配置 B 基础上使用两阶段 VAE 解码 |
| D | 4 张 H100 / H200,481 或 719 帧 | 张量并行、SM90 TMA 稀疏算子、FP8 GEMM |

各配置的具体开关、QAT 回放、计时口径与排错见 [部署文档](../docs/deployment.md)。

## 性能

通过 vLLM-Omni 测量,1344x768、24 fps、立体声音频。**DiT** 指从开始生成到最后一个 latent 的时间;
**端到端** 另加视频和音频解码。4x H200 一行是发布的阶段 7 模型;RTX 5090 各行测的是阶段 5 的 4 步
MXFP8 模型(结构、权重格式和 10% 稀疏注意力预算与发布模型相同,RoLA 权重随机初始化),发布模型还没
在这些卡上计时。

| GPU | 模型 | 长度 | 首块 | DiT | 每块 DiT | 端到端 | 单卡峰值显存 |
|---|---|---|---:|---:|---:|---:|---:|
| 4x H200 | 阶段 7 | 20 秒(481 帧,29 块) | ~2.2 s | **33.0 s** | **1.14 s** | ~34.5 s | 62.8 GiB |
| 4x RTX 5090 | 阶段 5 | 20 秒(481 帧,29 块) | 5.70 s | 79.98 s | 2.76 s(稳态 2.83 s) | **96.62 s** | 31.06 GiB |
| 4x RTX 5090 | 阶段 5 | 6.6 秒(158 帧,10 块) | ~5.7 s | 28.46 s | 2.85 s | **30.65 s** | 31.35 GiB |
| 1x RTX 5090 | 阶段 5 | 6.6 秒(158 帧,10 块) | ~21 s | 106.9 s | 10.69 s | **126.7 s** | 29.1 GiB |

相对官方 50 步原生 MiniMax-H3(BF16、双向、用它自己的推理流程)在同样 GPU 上的加速比,20 秒视频:

| GPU | 口径 | 原生 H3 | SparkStreamer | 加速比 |
|---|---|---:|---:|---:|
| 4x H200 | DiT | 726.9 s | 33.0 s(阶段 7) | **22.0x** |
| 4x RTX 5090 | DiT | 2,000 s | 79.98 s(阶段 5) | **25.0x** |
| 4x RTX 5090 | 端到端 | 2,250 s | 96.62 s(阶段 5) | **23.3x** |

4x H200 上的加速来源(阶段 7,20 秒,DiT):块因果 4 步模型用稠密注意力和 BF16 权重是 **52.4 s**
(58.1 GiB,比原生 H3 快 13.9x);只开稀疏注意力 **38.2 s**(1.37x),只开 MXFP8 **47.0 s**
(1.12x,62.8 GiB),两者都开 **33.0 s**(比稠密 BF16 快 1.59x)。

其他对比(基准不是原生 H3):4x RTX 5090 生成 6.6 秒,端到端 30.65 s,比 4 步 BF16 的 82.8 s 快 2.70x;
1x RTX 5090 的 126.7 s 对比的是稠密、未融合的单卡路径 175.1 s。

测量方法与细分见 [部署文档](../docs/deployment.md#94-performance)。

## 文档

| 页面 | 内容 |
| --- | --- |
| [文档索引](../docs/README.md) | 所有页面、兼容性标识、checkpoint 转换 |
| [快速上手](../docs/quickstart.md) | 安装、检查训练计划、第一次推理 |
| [运行环境](../docs/environments/README.md) | 训练用的 Python / CUDA 环境 |
| [训练](../docs/training.md) | AV 课程、各方法、启动脚本、续训、显存 |
| [推理](../docs/inference.md) | `sparkstreamer infer`、checkpoint 评测、`h3_infer.sh` 开关 |
| [部署](../docs/deployment.md) | vLLM-Omni 部署、硬件配置、量化回放 |
| [MiniMax-H3 后端参考](../docs/backends/minimax-h3.md) | 各阶段命令、逐样本与块因果音频、音视频联合 DMD |
| [架构](../docs/architecture.md)、[数据约定](../docs/data-contract.md) | 设计与数据格式 |

(文档目前只有英文版。)

## 许可证与致谢

SparkStreamer 代码作为 SparkDiffusion 的一部分以 Apache License 2.0 发布,所含第三方代码见
[LICENSE](../LICENSE.txt) 与 [NOTICE](../NOTICE)。模型权重和数据集有各自的条款(见 [模型权重](#模型权重))。

SparkStreamer 基于以下工作:

- [SolarWM](https://github.com/Junchao-cs/SolarWM)(Apache-2.0):训练核心和 MiniMax-H3 后端由其修改而来,
  部分文档页面改编自其文档。
- [vLLM-Omni](https://github.com/vllm-project/vllm-omni):部署以 vLLM-Omni 插件形式运行。
- MiniMax-H3:音视频底座模型。
- PRoPE(Projective Positional Encoding for Multiview Transformers):相机条件编码。
- [Self Gradient Forcing+](https://github.com/Zihan-Su/Self_Gradient_Forcing_Plus):阶段 6 的分角色 LoRA
  遵循该方法。

## Citation

```bibtex
@misc{liu2026sparkstreamer,
  title={SparkStreamer: A Unified Acceleration Framework for Streaming Audio-Visual Generation},
  author={Yuxi Liu and Zhengyang Huang and Haiming Sun and Shikun Ruan and Tengxu Sun and Tianle Liu and Baole Ai and Ang Wang and Haoyu Li and Jiamang Wang and Lin Qu and Yixiang Cai and Zekun Zhang and Kun Yuan},
  year={2026},
  eprint={2612.04263},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.04263},
}
```

另见 [SparkDiffusion 的引用](../README_zh.md#citation)。
