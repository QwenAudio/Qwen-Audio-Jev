# 用 FunASR 微调 Jev-Tiny，识别英文命令词

[English](speech_commands.md) · 简体中文

这份配方训练 Tiny 识别十个英文命令词，并为其他语音（`unknown`）和背景声（`silence`）保留独立类别。训练与评测共用 SDK 原有的问题、问题 ID 和候选顺序。可以先试听一条说的是 *backward* 的录音，观察两个模型给出的答案，也可以直接下载训练好的权重。[在线对比](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev?demo=command-unknown) · [模型与完整评测](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-Speech-Commands)

## 准备数据

在 Jev 仓库根目录打开 Bash，选用新的工作目录。数据准备需要 Python 3.10 或更高版本。脚本会核对两个官方归档的 SHA-256，再写入清单。

```bash
export JEV_SOURCE="$PWD"
export WORK="$PWD/runs/speech-commands"
mkdir -p "$WORK"
for archive in speech_commands_v0.02.tar.gz speech_commands_test_set_v0.02.tar.gz; do
  curl -fL --retry 3 -o "$WORK/$archive" \
    "https://storage.googleapis.com/download.tensorflow.org/data/$archive"
done
python finetune/prepare_speech_commands.py \
  --archive "$WORK/speech_commands_v0.02.tar.gz" \
  --test-archive "$WORK/speech_commands_test_set_v0.02.tar.gz" \
  --output-dir "$WORK/subset"
python benchmark/prepare_speech_commands.py \
  --archive "$WORK/speech_commands_test_set_v0.02.tar.gz" --output-dir "$WORK/test"
```

默认随机种子为 42。每类取 64 条训练、16 条验证，共 768 条训练样本和 192 条验证样本。两个子集的说话人分别为 538 位和 105 位，与测试说话人互不重叠。脚本读取原始分割名单，并对补齐至一秒的 PCM 音频计算哈希，排除不同文件头或时长掩盖的重复波形。其他词的训练样本覆盖 25 个源词。语音 WAV 保留来源文件的字节。音频由 Pete Warden 与 Speech Commands 贡献者提供，采用 CC BY 4.0 许可。[原始论文](https://arxiv.org/abs/1804.03209) · [数据集说明](https://www.tensorflow.org/datasets/catalog/speech_commands)

训练与验证的背景声分别用独立种子合成，包括白噪声、滤波噪声和嗡鸣声。最终使用的官方测试包包含实录背景声。`subset/protocol.json` 记录数据来源、清单哈希和每类数量，两份清单还记录了每段录音的来源。

## 训练并导出

使用 Linux、一张支持原生 BF16 的 GPU、FFmpeg 以及 CUDA 版本相匹配的 PyTorch 和 TorchAudio。保持在前一步的同一个 Bash 中。以下命令会下载指定版本的 FunASR 和原版模型，先在 CPU 上逐条检查清单，再开始训练。[FunASR 训练环境](https://github.com/modelscope/FunASR/blob/02926a2e583ceecc75a049c6f75085b64be87da9/examples/qwen_audio_jev/finetune/README_zh.md)

训练前请检查[单卡环境](../docs/environment.md#select-one-gpu)。使用调度器或容器时，保留已分配的 GPU 编号或 UUID。

```bash
git clone https://github.com/modelscope/FunASR.git "$WORK/FunASR"
git -C "$WORK/FunASR" checkout --detach 02926a2e583ceecc75a049c6f75085b64be87da9
export RECIPE="$WORK/FunASR/examples/qwen_audio_jev/finetune"
python -m pip install -e "$WORK/FunASR[train]" -r "$JEV_SOURCE/requirements/hf.txt" openai-whisper
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny \
  --revision 63057b786f90c0faf5a98ffaa285e05c9bb76a5d --local-dir "$WORK/original"
export PYTHONPATH="$JEV_SOURCE/src${PYTHONPATH:+:$PYTHONPATH}"
inputs=(--jev-source "$JEV_SOURCE" --checkpoint "$WORK/original" --seq-length 2048
        --train "$WORK/subset/train.jsonl" --validation "$WORK/subset/validation.jsonl")
python "$RECIPE/train.py" "${inputs[@]}" --check-inputs
python "$RECIPE/train.py" "${inputs[@]}" --output "$WORK/train" \
  --trainable heads --epochs 3 --learning-rate 0.0001 --seed 42
python "$RECIPE/export.py" --run "$WORK/train" --weights model.pt.best --jev-source "$JEV_SOURCE" \
  --decision-head --output "$WORK/choice-head"
```

模型仅更新 Choice 分类头的权重和偏置，有效批大小为 1。三轮验证损失依次为 0.39922、0.36382、0.35272，FunASR 选中第 3 轮的 `model.pt.best`。如果训练中断，在相同命令末尾加上 `--resume`，使用同一组清单、训练参数和输出目录继续。导出目录含有 `decision-head.json` 和 `choice.safetensors`。SDK 0.3.0 及以上版本可以用原版 Tiny 加载这两个文件。需要完整 HF 目录时，请使用[完整导出命令](README.md#export-your-funasr-checkpoint)。[检查点选择记录](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-Speech-Commands/blob/9afcace609c64bcd7645d468a9a5494e0ff7ccbb/training/selection.json)

## 比较原版和微调版

```bash
for version in original tuned; do
  head=()
  if [ "$version" = tuned ]; then
    head=(--decision-head "$WORK/choice-head/decision-head.json")
  fi
  python benchmark/run.py --data "$WORK/test/test.jsonl" \
    --checkpoint "$WORK/original" "${head[@]}" --gpus 1 --seq-length 2048 \
    --output "$WORK/results/$version.jsonl"
  python benchmark/evaluate.py --data "$WORK/test/test.jsonl" \
    --predictions "$WORK/results/$version.jsonl" \
    --output "$WORK/results/$version-metrics.json"
done
```

在同一份测试清单上按 ID 比较两份预测。4,890 个官方测试路径中包含 4,769 个不同的 WAV 哈希。下表按路径计数，录音为一秒，未测量连续麦克风输入上的每小时误触发次数。原版模型预训练材料与测试数据是否重叠未知。

| 官方测试指标 | 原版 Tiny | 微调版 Tiny |
| --- | ---: | ---: |
| 总体正确数 | 4,046 / 4,890（82.74%） | 4,411 / 4,890（90.20%） |
| 宏平均 F1 | 78.50% | 89.21% |
| 十个目标词的正确数 | 3,897 / 4,074 | 3,900 / 4,074 |
| 背景声触发了目标命令 | 265 / 408 | 24 / 408 |
| 其他词触发了目标命令 | 389 / 408 | 188 / 408 |

目标词合计只多识别对了 3 条，其中原先错的 28 条得到纠正，原先对的 25 条变错。可以逐条试听这 25 段录音，同时比较两个模型分给正确标签的概率。整体改进还包含 241 条背景声和 121 条其他词。[试听 25 条退步样本](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-Speech-Commands-v2-Test/viewer/decision_changes/regressed) · [试听全部 390 条纠正样本](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-Speech-Commands-v2-Test/viewer/decision_changes/corrected)

## 在 CPU 上快速复核逐条结果

只需 Python 标准库和发布的 CSV 即可复算。4,890 条路径中，390 条由错变对，25 条由对变错，4,021 条两版都判对，454 条两版都判错。

```python
from collections import Counter
import csv
from io import StringIO
from urllib.request import urlopen

url = "https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-Speech-Commands/resolve/9afcace609c64bcd7645d468a9a5494e0ff7ccbb/evaluation/by-clip.csv"
with urlopen(url) as response:
    rows = list(csv.DictReader(StringIO(response.read().decode("utf-8"))))

print(len(rows))
print(Counter(row["paired_result"] for row in rows))
```
