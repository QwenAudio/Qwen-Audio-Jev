# Qwen-Audio-Jev

[![Technical Report](https://img.shields.io/badge/Technical_Report-PDF-b31b1b?style=flat-square)](docs/technical_report.pdf)
[![Hugging Face Jev](https://img.shields.io/badge/Hugging%20Face-Jev-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev)
[![Hugging Face Jev-Tiny](https://img.shields.io/badge/Hugging%20Face-Jev--Tiny-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny)
[![ModelScope Jev](https://img.shields.io/badge/ModelScope-Jev-624AFF?style=flat-square)](https://modelscope.cn/models/FunAudioLLM/Qwen-Audio-3.1-Jev)
[![ModelScope Jev-Tiny](https://img.shields.io/badge/ModelScope-Jev--Tiny-624AFF?style=flat-square)](https://modelscope.cn/models/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny)
[![hugging-apps 社区 ZeroGPU 演示](https://img.shields.io/badge/hugging--apps-ZeroGPU%20demo-2EA44F?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/spaces/hugging-apps/qwen-audio-jev)
[![Demo](https://img.shields.io/badge/Demo-Try%20it%20online-2EA44F?style=flat-square)](https://qwenaudio.github.io/qwen-audio-jev/)

[English](README.md) | [简体中文](README.zh-CN.md)

Qwen-Audio-Jev 将音频、自然语言问题和明确的答案空间转化为结构化决策。专用决策头在一次问题条件化的前向计算中，直接输出概率或评分，无需自回归生成答案或解析自由文本。

**在浏览器中体验 Jev 和 Jev-Tiny。** 在 **General audio decisions** 中选择完整版 **Jev (GPU)** 或原版 **Jev-Tiny (CPU)**，可以回答多选题（Choice）、判断命题真假（Noul），或按等级为音频评分（Score）。Tiny 支持一段或两段音频，总时长上限为 30 秒，不占用 GPU 配额。在 **Speech activity (Tiny)** 中上传自己的录音，即可查看每个 160 毫秒窗口内有语音的概率。[打开官方 Hugging Face Space](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev)

[模型权重](docs/huggingface.md#weight-downloads) · [FunASR AutoModel](#funasr-automodel) · [FunASR vLLM 推理](docs/vllm.md) · [任务示例](examples/TASKS.zh-CN.md) · [后续计划](#后续计划) · [引用](#引用)

**按任务入门**　[先试听普通话和粤语](examples/TASKS.zh-CN.md#试听普通话和粤语) · [31 个任务，每个任务 5 条标注示例](examples/TASKS.zh-CN.md) → [准备数据、推理和评测](benchmark/README.md) → [准备自己的数据并微调](finetune/README.md)。
如需逐轮验证、断点续训和导出最佳模型，请使用 [FunASR 微调指南](https://github.com/modelscope/FunASR/blob/main/examples/qwen_audio_jev/finetune/README_zh.md)。[ESC-10 微调 notebook](finetune/esc10.ipynb) 可训练 Tiny 区分十类环境声音，再用留出的录音比较微调前后的结果。
要识别十个英文命令词，可以[按中文配方微调](finetune/speech_commands_zh.md)、[上传录音对比两个模型](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev?demo=command-unknown)，也可以[试听微调后由对变错的 25 条命令](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-Speech-Commands-v2-Test/viewer/decision_changes/regressed)。
另见[任务流程](docs/workflow-guide.md)和[调用示例](examples/CALLING_EXAMPLES.md)。

<a href="https://qwenaudio.github.io/qwen-audio-jev/#demos">
  <img src="docs/assets/decision-demo.gif" alt="四类任务操作演示：选择任务类型，逐步填写提示词及答案规范，添加音频，查看 Choice、Noul、Score 和 Streaming decisions 的结构化输出。" width="960" />
</a>

**选择任务类型 → 填写提示词 → 定义答案 → 添加音频 → 输出决策。**
动画依次展示 Choice 候选选项、Noul 真假命题、Score 有序等级，以及 Tiny 版本每 160 ms 更新的流式决策。打开[交互式音频 Demo](https://qwenaudio.github.io/qwen-audio-jev/#demos) 可试听样例。[动画说明](docs/assets/decision-demo.md)。

## 核心特性

- **统一建模语音、环境声和音乐的决策任务。** 共享的音频语言骨干按照自然语言问题，通过 Choice、Noul、Score 完成语义理解、声学识别、说话人验证、说话轮次结束判断和感知音质评分。
- **一次前向计算，直接输出结构化结果。** 专用决策头直接给出候选分布、命题成立概率和期望评分，无需自回归答案解码或自由文本解析。
- **支持完整音频和因果流式输入。** 大模型对完整录音执行通用音频决策；轻量 Tiny 版本同时支持完整音频推理和每 160 ms 更新的流式决策。

## 模型结构与家族

<a href="docs/assets/jev-architecture.pdf">
  <img src="docs/assets/jev-architecture.png" alt="Qwen-Audio-Jev 模型结构" width="800" />
</a>

Qwen-Audio-Jev 由音频编码器、音频到语言的适配器、语言骨干和专用决策头组成。骨干联合处理音频、问题和答案规范，再由指定的决策头直接输出 Choice、Noul 或 Score 结果。两种版本均不包含自回归文本输出头。

| 模型 | 音频编码器参数量 | 语言模型 | 适用场景 |
| --- | --- | --- | --- |
| **Qwen-Audio-3.1-Jev** | 约 636M | Qwen3.5-35B-A3B MoE，总参数约 35B，每 token 激活约 3B | 音频问答、说话人验证、音质评估等通用音频决策 |
| **Qwen-Audio-3.1-Jev-Tiny** | 约 160M | Qwen3.5-0.8B，稠密模型，参数约 0.8B | 推理资源有限的部署场景 |

在本地运行 Tiny 时，可用 [ONNX Runtime 在 CPU 上处理单段录音及流式输入](docs/tiny-onnx.md)，用 [MLX 在 Apple GPU 上处理单段、双段录音及流式输入](docs/tiny-mlx.md)，也可用 [C++ 在 CPU 上运行 Q8 GGUF](docs/tiny-cpu-gguf.md)。

## 支持的任务

| 接口 | 用途 | 输出 |
| --- | --- | --- |
| `choice` | 从候选项中选择类别或答案 | 所选选项及候选概率分布 |
| `noul` | 判断一个命题，例如两段录音是否来自同一说话人 | 命题成立概率，范围 0–1 |
| `score` | 对音质等有序属性评分 | 等级概率、期望等级索引，以及通过 `score_values` 可选映射的评分 |

两个模型都支持单 GPU 推理。Jev-Tiny 也可直接在 CPU 上加载原始 Hugging Face 权重，命令行指定 `--gpus 0`，Python 接口指定 `gpus=0`。[CPU 安装与运行示例](docs/environment.md#run-jev-tiny-on-cpu)

| 接口 | 任务范围 | 使用示例 |
| --- | --- | --- |
| Choice | 音频问答、语音语义理解，以及意图、方言、场景、乐器、非语音声音、情绪、指令、语种、说话人性别和年龄分类 | [Choice 任务示例](examples/TASKS.zh-CN.md#choice) |
| Noul | 说话人验证、是非音频问答、轮次结束、语音活动、重叠语音、讽刺和合成语音检测 | [Noul 任务示例](examples/TASKS.zh-CN.md#noul) |
| Score | 整体音质、噪声、音色失真、断续、响度、发音准确度、流畅度、韵律和可懂度 | [Score 任务示例](examples/TASKS.zh-CN.md#score) |
| Streaming decisions | 每 160 ms 更新的语音活动概率和滚动信噪比等级 | [流式任务示例](examples/TASKS.zh-CN.md#流式任务) |

[交互式 Demo](https://qwenaudio.github.io/qwen-audio-jev/#demos) 提供十个完整音频案例和两个流式决策案例，可试听音频并查看预测示例。

## 性能

部分基准评测结果如下：

| 任务 / 基准 | 指标 | Qwen-Audio-3.1-Jev | Qwen-Audio-3.1-Jev-Tiny |
| --- | --- | --- | --- |
| 音频问答 / MMAU Full | 准确率 ↑ | 79.23% | 71.79% |
| 语音语义理解 / MMSU | 准确率 ↑ | 82.38% | 66.58% |
| 说话人验证 / VoxCeleb1-O | 准确率 ↑ | 94.20% | 93.23% |
| 整体音质 / NISQA | Pearson ↑ | 0.8164 | 0.8057 |
| 流式语音活动 / AISHELL-4 | 准确率 ↑ | — | 92.03% |
| 流式滚动信噪比 | 平均绝对等级误差 ↓ | — | 0.6348 级 |

完整分类、判断、音质和流式评测结果及量表定义，见[基准评测说明](docs/benchmarks.md)。

## 快速开始

### 1. 选择模型

两种检查点都支持默认的 Hugging Face 后端和 FunASR vLLM 后端。

| 模型 | `--variant` | 非流式 | 流式 |
| --- | --- | --- | --- |
| Qwen-Audio-3.1-Jev | `qwen-audio-3.1-jev` | 支持 | — |
| Qwen-Audio-3.1-Jev-Tiny | `qwen-audio-3.1-jev-tiny` | 支持 | 支持 |

用 Tiny 做流式判断时，先看录音是怎样交给模型的。已有完整文件，可以[一次处理文件](examples/README.md#process-an-audio-file)，得到一串按时间排列的判断；如果采样是陆续到达的，请看 [Hugging Face 逐包示例](examples/README.md#waveform-packets-in-python)或[原生 vLLM 逐包示例](docs/streaming.md#receive-waveform-chunks-with-native-vllm)。160 毫秒是每一步消耗的音频时长，不是返回结果的延迟保证。

每个检查点都应是完整的本地 HF Jev 目录，包含配置、safetensors、分词器和 mel 滤波器。目录结构见 [HF 模型与加载](docs/huggingface.md)。

可从 ModelScope 下载官方检查点，校验权重后在 Linux CPU 上运行 Tiny 语言判断样例。[下载与运行指南](docs/modelscope.md)

### 2. 安装

```bash
git clone https://github.com/QwenAudio/Qwen-Audio-Jev.git
cd Qwen-Audio-Jev
```

要先查看示例问题、候选答案并检查音频路径，可直接在 CPU 上[预览任务样例](examples/TASKS.zh-CN.md#先检查输入)，无需准备 GPU 或下载模型权重。

如需在单张 GPU 上复用同一引擎处理多个请求，请在独立环境中按 [FunASR vLLM 安装步骤](docs/vllm.md#installation) 配置，然后继续第 3 步。

使用默认 Hugging Face 后端时，请在 Linux 上准备 Python 3.10–3.12 和与 CUDA 匹配的 PyTorch、TorchAudio。以下脚本会安装 Transformers 5.3.0 和音频依赖，并在需要时准备 FFmpeg。

```bash
python scripts/setup_hf.py --venv .venv
source .venv/bin/activate
```

若厂商镜像已存在依赖冲突，可为安装命令添加 `--allow-existing-conflicts`。详见[依赖安装](docs/dependencies.md)。

### 3. 设置检查点和 GPU

指定所选模型的检查点。加载器会根据检查点配置识别 Qwen-Audio-3.1-Jev 或 Qwen-Audio-3.1-Jev-Tiny。

```bash
export JEV_CHECKPOINT="/path/to/jev-hf"
export CUDA_VISIBLE_DEVICES=0

mkdir -p runs
JEV_RUN_DIR=$(mktemp -d "$PWD/runs/inference.XXXXXX")
```

下方命令会使用该检查点和输出目录。重复运行时请新建运行目录；已有输出文件不会被覆盖。

### 4. 执行推理

按已安装的后端选择一条命令，运行仓库自带的 Choice 请求。

```bash
# Hugging Face
qwen-audio-jev --input examples/choice.json --output "$JEV_RUN_DIR/choice.json"
```

```bash
# FunASR vLLM
qwen-audio-jev --backend vllm --input examples/choice.json --output "$JEV_RUN_DIR/choice-vllm.json"
```

用 vLLM 运行完整版时，请参考[实测的 GPU 显存参数](docs/vllm.md#validation-on-one-gpu)。
更多调用方式见[批量请求](examples/README.md#batch-requests)、[Python API](examples/README.md#python) 和[波形数据包输入](examples/README.md#waveform-packets-in-python)。

### FunASR AutoModel

在已有 FunASR 应用中，可通过 `funasr.AutoModel` 加载本地 Jev 检查点并返回结构化决策。环境准备见 [FunASR 安装指南](https://github.com/modelscope/FunASR/blob/694a931c2080a94f5f65b795f979899f64d8ded1/examples/qwen_audio_jev/README_zh.md)，完整代码见[音质评分调用示例](examples/CALLING_EXAMPLES.md#funasr-automodel)。

[运行环境](docs/environment.md) · [HF 模型与加载](docs/huggingface.md) · [第三方声明](THIRD_PARTY_NOTICES.md)

## 后续计划

- [x] 发布模型推理接口、HF 加载、CLI 和 Python API。
- [x] 支持流式 VAD 和滚动信噪比，并提供文件及波形数据包示例。
- [x] 发布任务示例、基准评测汇总和音频来源说明。
- [ ] 将非流式理解和决策能力扩展至更长音频。
- [ ] 扩展流式决策，支持更通用的音频理解与决策任务。

## 引用

BibTeX 信息见 [English README 的 Citation](README.md#citation)。
