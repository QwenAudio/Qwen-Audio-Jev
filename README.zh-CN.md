# Qwen-Audio-Jev

[English](README.md) | 简体中文 | [日本語ガイド](docs/quickstart-ja.md) · [技术报告](https://arxiv.org/abs/2610.21614)

给 Jev 一段或两段录音和一个问题，一次前向计算就能得到判断结果。任选一个问题，播放示例录音，再点 **Decide with Tiny**。无需安装或上传文件。

- [这是什么乐器？](https://funaudiollm-qwen-audio-jev.hf.space/?demo=tiny-instrument) 查看十类乐器各自的概率（Choice）。[先听四秒原音](https://www.funasr.com/docs/qwen-audio-jev.html)。
- [两段录音是同一个人在说话吗？](https://funaudiollm-qwen-audio-jev.hf.space/?demo=tiny-speakers) 查看两段声音来自同一人的概率（Noul）。
- [这段语音有多清晰？](https://funaudiollm-qwen-audio-jev.hf.space/?demo=tiny-score) 查看五个等级的概率和音质评分（Score）。

**该接话，还是继续听？** [听两段末尾都补了 512 毫秒静音的录音](https://qwenaudio.github.io/qwen-audio-jev/turn-completion/?lang=zh)，猜猜谁说完了。然后[在线试一下](https://funaudiollm-qwen-audio-jev.hf.space/?demo=turn-completion)，选 **Load A** 或 **Load B**，点 **Check turn** 看结果。[在 n8n 里跑两条分支](examples/tasks/turn_completion/README.md#n8n)。

[**给自己的语音录音打分**](https://funaudiollm-qwen-audio-jev.hf.space/?demo=rate-my-speech)。选择或录制最长 30 秒的语音会将它上传到公开演示服务。点击 **Decide with Tiny**，查看 1 到 5 分的 **mapped score**。私密录音请[用 FunASR 在本机评分](https://www.funasr.com/docs/qwen-audio-jev.html#jev-cpu)。

[**在 Colab 运行**](https://colab.research.google.com/github/QwenAudio/Qwen-Audio-Jev/blob/main/examples/first_audio_decision.ipynb) · [31 个任务示例](examples/TASKS.zh-CN.md) · [GPU 部署](#快速开始) · [用 FunASR 微调](https://github.com/modelscope/FunASR/blob/main/examples/qwen_audio_jev/finetune/task-guide_zh.md)

<details>
<summary><strong>直接用 Python 试用 Tiny，无需下载权重</strong></summary>

用 `python -m pip install gradio_client` 安装客户端。下面的代码把四秒公开样例的网址发给 [Hugging Face Space](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev)，由服务端在 CPU 上运行 Tiny。无需登录或克隆仓库。

```python
from gradio_client import Client, handle_file

client = Client("https://funaudiollm-qwen-audio-jev.hf.space", token=False, verbose=False)
clip = "https://raw.githubusercontent.com/QwenAudio/Qwen-Audio-Jev/main/examples/audios/choice.wav"
result, _ = client.predict(
    mode="choice",
    question="Listen to audio_0 and identify the instrument family.",
    audio_0=handle_file(clip),
    api_name="/decide_tiny",
)
for item in result["confidences"]:
    print(f"{item['label']}: {item['confidence']:.2%}")
```

实测十选一时，`bass`（贝斯）的概率是 99.84%。在 `client.predict()` 的参数里加上 `options_text="bass\nguitar\nflute",` 再运行一次。改成三选一后，贝斯的概率变为 99.93%。同一段音频的结果会随候选项变化。处理私密录音时，请使用下方的本地运行方式。

</details>

## 在 CPU 上试用 Tiny

在 Linux x86-64 或搭载 Apple 芯片的 Mac 上，[无需克隆仓库即可运行 CLI](https://www.funasr.com/deploy/qwen-audio-jev.html)。下载权重前先检查请求和音频路径，运行后可与指南中链接的 FunASR Python 示例对比结果。

用同一段四秒的[乐器录音（WAV）](examples/audios/choice.wav)和[示例请求（JSON）](examples/choice.json)在本地运行。以下命令适用于 Linux x86-64，需要 Bash、Git 和 Python 3.10–3.12。除 Python 依赖外，还会下载约 1.73 GiB 模型权重。

已有配套的 PyTorch 和 TorchAudio 时，进入仓库目录，激活现有环境，从 `python -m pip install '.[hf]'` 开始即可。无需重新安装 PyTorch。

```bash
git clone --depth 1 https://github.com/QwenAudio/Qwen-Audio-Jev.git &&
cd Qwen-Audio-Jev &&
python3 -m venv .venv &&
source .venv/bin/activate &&
python -m pip install torch torchaudio \
  --index-url https://download.pytorch.org/whl/cpu &&
python -m pip install '.[hf]' &&
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny \
  --revision 63057b786f90c0faf5a98ffaa285e05c9bb76a5d \
  --local-dir checkpoints/jev-tiny &&
qwen-audio-jev --gpus 0 --checkpoint checkpoints/jev-tiny --input examples/choice.json
```

查看终端输出的 JSON。一次 CPU 实测中，`answers.instrument_family.choice` 的结果为 **bass**，对应概率约为 **0.9983**。`probabilities` 列出全部十个选项的概率。这一数值只适用于本次录音和候选列表。

<details>
<summary>如果选项里没有正确答案，Tiny 会选什么？</summary>

[先听这段四秒录音](https://www.funasr.com/docs/qwen-audio-jev.html)。在 [Tiny 演示](https://funaudiollm-qwen-audio-jev.hf.space/?demo=tiny-instrument)中点击 **Decide with Tiny**，在 **Options** 中只删掉 `bass` 这一行，再运行一次。模型仍会从剩下的选项里选出一个答案。

完成上面的 CPU 安装后，运行[四条对照请求](examples/choice_candidates.jsonl)。每次运行请用新的输出文件名。

```bash
qwen-audio-jev --gpus 0 --checkpoint checkpoints/jev-tiny --batch examples/choice_candidates.jsonl --output choices.jsonl
```

以下是同一个 [NSynth 贝斯音符](examples/AUDIO_ATTRIBUTION.md#original-four-interface-clips)在一次 CPU 实测中得分最高的选项及其概率。

| 问题 ID | 保留全部十项 | 去掉 `bass` |
| --- | --- | --- |
| `instrument_family`（第 1、2 行） | bass 99.83% | guitar 58.22% |
| `q1`（第 3、4 行，与在线演示一致） | bass 99.84% | string 52.63% |

横向看同一行，可以比较少一个选项的影响。纵向看同一列，可以看到只改[问题 ID](docs/input-output.md) 也可能改变结果，因为它会写入提示词。对比候选列表时请固定问题 ID，用输出中的行号区分各条请求。

</details>

- **换个问题**。打开 [notebook](examples/first_audio_decision.ipynb) 修改候选项，或[识别另一段录音的语种](examples/TASKS.zh-CN.md#在本地用-cpu-运行)。在当前终端执行 `export JEV_CHECKPOINT="$PWD/checkpoints/jev-tiny"`，其他示例就能复用这份权重。
- [在同一 Python 进程中用 FunASR 转写，再用 Tiny 判断语种](docs/huggingface.md#transcribe-and-identify-the-language-in-one-process)。示例使用仓库自带的普通话录音，两款模型均可在 CPU 上运行。
- [停顿后，语音助手该接话还是继续听？](examples/tasks/turn_completion/README.md#same-pause-different-decisions) 给两段录音各补 512 毫秒静音，在 CPU 上对比 Tiny 的判断。 也可以[在 Pipecat 中回放，查看哪一段触发接话](examples/tasks/turn_completion/README.md#pipecat-turn-detection)。 [在 LiveKit 会话里用 SenseVoice 转写，再由 Jev 判断何时接话](examples/tasks/turn_completion/README.md#livekit-session-with-sensevoice)。
- [从 SenseVoice 转写直接生成字幕](docs/transcript-review.md#从-sensevoice-导出字幕并复听)，只需 Python。还可用 Tiny 找出优先复听的片段。
- **已有权重**。参考 [CPU 配置和内存用量](docs/environment.md#run-jev-tiny-on-cpu)。也可以[从 ModelScope 下载](docs/modelscope.md)，或使用 [Hugging Face](docs/huggingface.md) 和 [FunASR vLLM](docs/vllm.md) 在 GPU 上推理。[试听流式示例](https://qwenaudio.github.io/qwen-audio-jev/speech-regions/?lang=zh)可查看每 160 毫秒的人声判断。

## 用自己的录音微调

[用四段自动生成的 WAV 跑通训练、续训和导出](https://github.com/modelscope/FunASR/blob/main/examples/qwen_audio_jev/finetune/README_zh.md)。准备自己的数据时，可以[将 Fun-ASR-Nano 的 `wav.scp` 与标签匹配](https://github.com/modelscope/FunASR/blob/main/examples/qwen_audio_jev/finetune/README_zh.md#复用-fun-asr-nano-的录音索引)，或[导入 Hugging Face Audio 数据集](https://github.com/modelscope/FunASR/blob/29096a3ed28277d1b3f98a3cb74abe18c219f957/examples/qwen_audio_jev/finetune/README_zh.md#导入-hugging-face-audio-数据集)。训练前先[检查数据划分](finetune/check-splits.md#中文指南)。[Colab 示例](https://colab.research.google.com/github/QwenAudio/Qwen-Audio-Jev/blob/main/finetune/speaker_splits.ipynb)演示如何按场次留出验证集，无需下载模型。

[在 Colab 用 ms-swift 微调 Jev-Tiny 的三个决策头](https://colab.research.google.com/github/QwenAudio/Qwen-Audio-Jev/blob/main/finetune/ms_swift/quickstart.ipynb)。下载 Choice 头后，[用自己的录音试一试](https://huggingface.co/spaces/FunAudioLLM/Qwen-Audio-Jev?demo=portable-head)。也可[在本地训练、断点续训或做 RLCD 校准](finetune/ms_swift/README.md)。

## 试用已微调的 Tiny

| 想用录音做什么 | 从哪里开始 |
| --- | --- |
| 区分海浪、狗叫等十类环境声音 | [在 CPU 上运行分类器](docs/huggingface.md#classify-environmental-sounds-with-transformers) · [魔搭下载与离线推理](docs/modelscope.md#esc-10) · [复现 ESC-10 训练](finetune/esc10.ipynb) |
| 识别十个英文命令词，区分其他词和背景声 | [上传命令词录音对比模型](https://funaudiollm-qwen-audio-jev.hf.space/?demo=command-unknown) · [中文训练配方](finetune/speech_commands_zh.md) · [试听微调后由对变错的 25 条命令](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-Speech-Commands-v2-Test/viewer/decision_changes/regressed) |
| 估计只听声音的听众中，有多少人会选“喜悦” | [对比原版与微调版](https://funaudiollm-qwen-audio-jev.hf.space/?demo=listener-joy) · [查看训练数据与评测](finetune/crema_d.md#中文说明) |
| 模型给语音质量打的 1–5 分有多接近听众均分？ | [听噪声样例，微调后更接近](https://funaudiollm-qwen-audio-jev.hf.space/?demo=nisqa-live-score) · [听清晰样例，微调后偏差增大](https://funaudiollm-qwen-audio-jev.hf.space/?demo=nisqa-live-reference) · [对比五段录音的误差](examples/decision_heads/README.zh-CN.md) · [在 CPU 上给自己的录音评分](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-NISQA-Live#score-a-recording-on-cpu) |

在 CREMA-D 的一条录音中，演员按要求表达“喜悦”，8 位只听声音的听众中有 0 位选了“喜悦”。上面的演示可试听这条录音，还可用同一个问题对比两版模型给出的概率。[查看这条录音的原始票数](examples/tasks/emotion/README.md#what-did-listeners-hear)

<a href="https://qwenaudio.github.io/qwen-audio-jev/request-examples.html?lang=zh#full-clip-demos">
  <img src="docs/assets/decision-demo.gif" alt="四类任务操作演示：选择任务类型，逐步填写提示词及答案规范，添加音频，查看 Choice、Noul、Score 和 Streaming decisions 的结构化输出。" width="960" />
</a>

**选择任务类型 → 填写提示词 → 定义答案 → 添加音频 → 输出决策。**
[试听动画里的歌声](https://qwenaudio.github.io/qwen-audio-jev/request-examples.html?lang=zh#full-clip-demos)，查看**选择**任务的候选答案。
切换到**判断**，比较两段录音是否出自同一人。切换到**评分**，查看语音质量分数。
[试听 Tiny 的语音活动检测示例](https://qwenaudio.github.io/qwen-audio-jev/request-examples.html?lang=zh#streaming)，在录音的 12.80 到 19.20 秒之间查看动画里每 160 毫秒更新的判断。[动画说明](docs/assets/decision-demo.md)。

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

可从 Hugging Face 下载原版 [Jev](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev) 和 [Tiny](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny) 权重，也可从 ModelScope 下载 [Jev](https://modelscope.cn/models/FunAudioLLM/Qwen-Audio-3.1-Jev) / [Tiny](https://modelscope.cn/models/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny)。也可以试用 [hugging-apps 的社区 ZeroGPU 演示](https://huggingface.co/spaces/hugging-apps/qwen-audio-jev)。

[实时检测语音或跟踪信噪比](docs/flide.md#live-audio)。Python 客户端把音频按 160 毫秒分包，发送到本机 Jev-Tiny GPU 服务。每次判断输出一行 JSON。

在本地运行 Tiny 时，[CPU 上的 ONNX Runtime](docs/tiny-onnx.md) 和 [Apple GPU 上的 MLX](docs/tiny-mlx.md) 都可以用一段或两段录音回答同一个问题，也支持单段录音的流式推理。CPU 还可以使用 [C++ 和 Q8 GGUF](docs/tiny-cpu-gguf.md)。[复现《揾食广东》的两阶段粤语发音判断](docs/canton-bite.md)，试听对照使用游戏自带的两张词卡。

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

[交互式 Demo](https://qwenaudio.github.io/qwen-audio-jev/#demos) 提供 34 个完整音频案例和 2 个流式案例，可试听录音并查看已保存的模型预测。

还有 [31 个任务，每个任务 5 条标注示例](examples/TASKS.zh-CN.md)，包括[普通话和粤语试听](examples/TASKS.zh-CN.md#试听普通话和粤语)。从任务到训练可参照[任务流程](docs/workflow-guide.md)、[数据格式](finetune/README.md)和[基准评测](benchmark/README.md)。集成时可参考[调用示例](examples/CALLING_EXAMPLES.md)、[FunASR AutoModel](#funasr-automodel) 和 [FunASR vLLM](docs/vllm.md)。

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
如需通过 HTTP 处理完整录音，可[用上游 vLLM 部署任一检查点](docs/vllm.md#upstream-vllm-http)，直接用仓库内的 WAV 试跑。Tiny 实时逐包判断请使用下方流式示例。

| 模型 | `--variant` | 非流式 | 流式 |
| --- | --- | --- | --- |
| Qwen-Audio-3.1-Jev | `qwen-audio-3.1-jev` | 支持 | — |
| Qwen-Audio-3.1-Jev-Tiny | `qwen-audio-3.1-jev-tiny` | 支持 | 支持 |

用 Tiny 做流式判断时，先看录音是怎样交给模型的。已有完整文件，可以[一次处理文件](examples/README.md#process-an-audio-file)，得到一串按时间排列的判断；如果采样是陆续到达的，请看 [Hugging Face 逐包示例](examples/README.md#waveform-packets-in-python)或[原生 vLLM 逐包示例](docs/streaming.md#receive-waveform-chunks-with-native-vllm)。160 毫秒是每一步消耗的音频时长，不是返回结果的延迟保证。

每个检查点都应是完整的本地 HF Jev 目录，包含配置、safetensors、分词器和 mel 滤波器。目录结构见 [HF 模型与加载](docs/huggingface.md)。

可从 ModelScope 下载官方检查点，校验权重后在 Linux CPU 上运行 Tiny 语言判断样例。[下载与运行指南](docs/modelscope.md)

### 2. 安装

在 Python 应用中使用 Jev，可以[用 pip 安装 SDK 发行包](docs/dependencies.md#install-from-a-wheel)。要运行仓库自带的示例，请先克隆代码。

```bash
git clone https://github.com/QwenAudio/Qwen-Audio-Jev.git
cd Qwen-Audio-Jev
```

要先查看示例问题、候选答案并检查音频路径，可直接在 CPU 上[预览任务样例](examples/TASKS.zh-CN.md#先检查输入)，无需准备 GPU 或下载模型权重。

如需在单张 GPU 上复用同一引擎处理多个请求，请在独立环境中按 [FunASR vLLM 安装步骤](docs/vllm.md#installation) 配置，然后继续第 3 步。

使用默认 Hugging Face 后端时，请在 Linux 上准备 Python 3.10–3.12 和与 CUDA 匹配的 PyTorch、TorchAudio。以下脚本会安装 Transformers 5.3.0 或更高版本和音频依赖，并在需要时准备 FFmpeg。

```bash
python scripts/setup_hf.py --venv .venv
source .venv/bin/activate
```

若厂商镜像已存在依赖冲突，可为安装命令添加 `--allow-existing-conflicts`。详见[依赖安装](docs/dependencies.md)。

### 3. 设置检查点和 GPU

指定所选模型的检查点。加载器会根据检查点配置识别 Qwen-Audio-3.1-Jev 或 Qwen-Audio-3.1-Jev-Tiny。
使用 GPU 时，先[检查当前进程可见的显卡](docs/environment.md#select-one-gpu)。在集群上保留调度器分配的卡，不要把卡号改成 0。

```bash
export JEV_CHECKPOINT="/path/to/jev-hf"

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

在已有 FunASR 应用中，可通过 `funasr.AutoModel` 加载本地 Jev 检查点并返回结构化决策。环境准备见 [FunASR 安装指南](https://github.com/modelscope/FunASR/blob/8d56c0f5191f7d71ecc5166d819dd6552bac0be1/examples/qwen_audio_jev/README_zh.md)，完整代码见[音质评分调用示例](examples/CALLING_EXAMPLES.md#funasr-automodel)。用 CPU 运行 Tiny 时，可以设置 `batch_size=3`，[一次加载权重完成乐器分类、说话人比对和音质评分](https://www.funasr.com/docs/qwen-audio-jev.html#加载一次模型依次运行-choicenoul-和-score)。

[运行环境](docs/environment.md) · [HF 模型与加载](docs/huggingface.md) · [第三方声明](THIRD_PARTY_NOTICES.md)

## 后续计划

- [x] 发布模型推理接口、HF 加载、CLI 和 Python API。
- [x] 支持流式 VAD 和滚动信噪比，并提供文件及波形数据包示例。
- [x] 发布任务示例、基准评测汇总和音频来源说明。
- [ ] 将非流式理解和决策能力扩展至更长音频。
- [ ] 扩展流式决策，支持更通用的音频理解与决策任务。

## 引用

BibTeX 信息见 [English README 的 Citation](README.md#citation)。
