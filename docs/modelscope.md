# 从 ModelScope 下载 Jev，在 CPU 上运行 Tiny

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
