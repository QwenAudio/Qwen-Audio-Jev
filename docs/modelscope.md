# 从 ModelScope 下载 Jev，在 CPU 上运行 Tiny

只想识别海浪、狗叫等十类环境音？[直接运行 ESC-10 样例](#esc-10)，无需先下载原版 Tiny。

ModelScope 的 FunAudioLLM 组织提供以下两个原始检查点。表中修订号属于 ModelScope。已逐个核对这些修订中的 safetensors 分片，大小和 SHA-256 与 Hugging Face 对应权重一致。

| 检查点 | ModelScope 修订号 | 权重文件 |
| --- | --- | --- |
| [Jev](https://modelscope.cn/models/FunAudioLLM/Qwen-Audio-3.1-Jev) | `ce1b82a1d3a3f9c46f2a4ebd0aa8c05dd55f1ae0` | 22 个分片，约 64.9 GiB |
| [Jev-Tiny](https://modelscope.cn/models/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny) | `8d7102d37fed2fb99787bb2c8c889d76935c32fc` | 1 个分片，约 1.73 GiB |

## 下载完整的 Tiny 检查点

在本仓库根目录运行以下命令。权重、模型配置、分词器和 mel 滤波器会保存在同一目录。下载器可以单独安装，也可以使用已有的 Python 环境。

```bash
python -m pip install 'modelscope==1.38.1'
export JEV_CHECKPOINT="$PWD/checkpoints/jev-tiny-modelscope"
python - <<'PY'
import os
from modelscope import snapshot_download

snapshot_download(
    "FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny",
    revision="8d7102d37fed2fb99787bb2c8c889d76935c32fc",
    local_dir=os.environ["JEV_CHECKPOINT"],
    endpoint="https://modelscope.cn",
)
PY
```

在 Linux 上核对下载的权重。该文件为 1,853,884,046 字节。

```bash
printf '%s  %s\n' 72fbe9eac8c61e70bbb814a6cce835de8ce0e4f0a2b98d03f414bd2166f17560 \
  "$JEV_CHECKPOINT/part-00001.safetensors" | sha256sum --check -
```

## 用仓库样例做一次语言判断

在已安装 Jev 的 Linux CPU 环境中，沿用上面的 `JEV_CHECKPOINT`。这个样例包含一段录音、一个问题和 20 个语言候选项。模型从本地目录加载。首次运行会创建 `modelscope-language.json`。再次运行时，请为 `--output` 和下方的读取命令选用同一个新文件名。[Linux CPU 环境安装](environment.md#run-jev-tiny-on-cpu) · [样例请求](../examples/tasks/language/demo.json)

```bash
HF_HUB_OFFLINE=1 qwen-audio-jev --backend hf --gpus 0 \
  --checkpoint "$JEV_CHECKPOINT" --input examples/tasks/language/demo.json \
  --output modelscope-language.json

python - <<'PY'
import json
from pathlib import Path

answer = json.loads(Path("modelscope-language.json").read_text())["answers"]["language"]
label = answer["choice"]
print(label, len(answer["probabilities"]), round(answer["probabilities"][label], 4))
PY
```

实测输出为 `English 20 0.7208`。这里的概率来自该录音和这组固定候选，数值可能随计算环境略有变化。

如需训练自己的类别，可在 FunASR 微调流程中使用这个完整 Tiny 目录作为初始检查点。ESC-10 教程另外提供已训练的十类环境音权重。[FunASR 中文微调指南](https://github.com/modelscope/FunASR/blob/main/examples/qwen_audio_jev/finetune/README_zh.md) · [ESC-10 微调示例](../finetune/esc10.ipynb) · [ESC-10 专用权重](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-ESC10)

## ESC-10

[魔搭上的 ESC-10 微调版](https://modelscope.cn/models/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-ESC10)已包含模型、分词器和一段五秒海浪录音。它使用固定的十个标签，适合直接试用。自定义标签请选上面的原版 Tiny。两套权重大小相同，校验值不同，请分目录保存。

### 一次下载

在新的 Python 3.12 环境中安装依赖，确保命令行可以运行 FFmpeg。

```bash
python -m pip install "torch==2.8.0" "transformers==5.3.0" "modelscope-hub==0.7.3"
ffmpeg -version
```

以下代码从魔搭下载约 1.73 GiB 的权重和配套文件。可在断网前将整个 `jev_esc10` 目录复制到运行环境。

```python
from modelscope_hub import HubApi

HubApi(endpoint="https://modelscope.cn").download_repo(
    "FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-ESC10",
    repo_type="model",
    revision="0c4dc87916ac8e1750f696cfb7568e2c05c413fb",
    local_dir="jev_esc10",
)
```

核对权重文件的 SHA-256。推理时会执行下载目录中的 Python 代码，运行前请一并检查。

```python
from hashlib import file_digest
from pathlib import Path

with Path("jev_esc10/model.safetensors").open("rb") as f:
    digest = file_digest(f, "sha256").hexdigest()
if digest != "cdee5fee3cd1a6e765f63de58f467382107d53c6abf585654ecd0d93ce8af018":
    raise ValueError("Unexpected ESC-10 checkpoint")
```

### 离线识别

在 `jev_esc10` 的上一级目录执行。实测 CPU 输出 `sea waves`，概率约为 0.914。修改 `clip` 可以换成自己的文件，设置 `top_k=None` 可查看全部十个标签及其概率。

```python
from pathlib import Path
from transformers import pipeline

model_dir = Path("jev_esc10")
classify = pipeline(
    "audio-classification",
    model=str(model_dir.resolve()),
    trust_remote_code=True,
    device=-1,
    dtype="float32",
)
clip = str(model_dir / "5-200461-A-11.wav")
print(classify(clip, top_k=1))
```

即使录音不属于这十类，模型也会给出排名第一的标签。用这套权重复测 ESC-10 第 5 折，80 段录音中识别正确 76 段，其中三段雨声和一段火焰声识别错误。单条录音的概率可能随数值精度变化。[下载逐条预测](https://modelscope.cn/models/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-ESC10/resolve/0c4dc87916ac8e1750f696cfb7568e2c05c413fb/evaluation/rlcd-fold5/predictions.csv) · [复现微调](../finetune/esc10.ipynb) · [样音署名与许可](https://modelscope.cn/models/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-ESC10)
