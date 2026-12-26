# 音频决策任务指南

[English](TASKS.md) · [中文首页](../README.zh-CN.md)

## 试听普通话和粤语

想知道两种汉语怎么区分，可以先听 FLEURS 的两段朗读。在官方演示中播放录音，点 **Decide with Tiny**，查看原版 Tiny 为“普通话”和“粤语”分别给出的概率。也可以换成自己的录音，沿用同一个问题和两个候选。[试听普通话](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev?demo=tiny-mandarin) · [试听粤语](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev?demo=tiny-cantonese)

| 仓库样例 | 时长 | FLEURS 标注 | Tiny 首选 | 首选概率 |
| --- | ---: | --- | --- | ---: |
| [样例 1](audios/tasks/601158e75e991eeff3dface8.wav) | 10.38 秒 | 普通话 | 普通话 | 99.72% |
| [样例 2](audios/tasks/10d8a5ac432a79914e008fd1.wav) | 8.28 秒 | 普通话 | 普通话 | 99.04% |
| [样例 3](audios/tasks/30f12f16ca5ff1866adcd6d2.wav) | 13.86 秒 | 普通话 | 普通话 | 98.81% |
| [样例 4](audios/tasks/f22b542a5a2faa404e2e6ee2.wav) | 7.26 秒 | 粤语 | 粤语 | >99.99% |
| [样例 5](audios/tasks/1e4d5706dc91a6c7898ab146.wav) | 13.20 秒 | 粤语 | 粤语 | >99.99% |

表中数值来自下方本地命令。它与在线演示使用相同的原版 Tiny、中文问题、问题 ID 和候选描述。概率仅在给定候选内归一化。此处的五条 FLEURS 录音与 KeSpeech 九分类基准采用不同的标签集。[五条录音与来源许可](tasks/dialect/audio_sources.json) · [KeSpeech 评测说明](../benchmark/dialect/KeSpeech/README.md)

另有一组评测使用 50 个 FLEURS 句子 ID，每个 ID 各选一段普通话和粤语朗读，并排除仓库的五条示例及其对应的句子。原版 Tiny 在固定的两个候选中，普通话答对 45/50，粤语答对 50/50。五条误判都是普通话被选为粤语。[试听第一条误判](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-FLEURS-Mandarin-Cantonese/viewer/default/test?row=0) · [100 条录音与逐条预测](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-FLEURS-Mandarin-Cantonese)

## 先检查输入

在仓库根目录，用 Python 3.10 或以上版本运行。以下步骤只需 SDK。`--sample` 从 1 到 5，`--print-request` 会显示问题、候选和实际音频路径，`--validate-only` 成功时返回 `VALIDATED`。

```bash
python -m pip install -e .
python examples/task_demo.py --list
python examples/task_demo.py --task dialect --sample 4 --print-request
python examples/task_demo.py --task dialect --sample 4 --validate-only
```

## 在本地用 CPU 运行

准备好 FFmpeg、CPU 推理环境和完整的原版 Tiny 检查点，将 `JEV_CHECKPOINT` 指向本地模型目录。下面的命令在本地重现粤语试听。保留在线请求的问题 ID `q1` 和两个候选键，`null` 表示候选没有附加描述。[Linux CPU 安装](../docs/environment.md#run-jev-tiny-on-cpu) · [从 ModelScope 下载并校验 Tiny](../docs/modelscope.md) · [Hugging Face 权重](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny)

```bash
out=$(mktemp -d)
OMP_NUM_THREADS=4 qwen-audio-jev --task choice --question-id q1 \
  --audio examples/audios/tasks/f22b542a5a2faa404e2e6ee2.wav --audio-roles input \
  --question 'audio_0 中说的是普通话还是粤语？' --criteria '{"普通话":null,"粤语":null}' \
  --backend hf --gpus 0 --checkpoint "$JEV_CHECKPOINT" --output "$out/decision.json" &&
python - "$out/decision.json" <<'PY'
import json
import sys
from pathlib import Path

answer = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["answers"]["q1"]
print(answer["choice"], answer["probabilities"])
PY
```

将 `--audio` 后的文件路径换成自己的 WAV，即可对自己的录音提问。也可在 CPU 上用自己的 WAV [判断说话人是否说完](tasks/turn_completion/README.md#try-your-own-wav-on-cpu)或[给音质打分](tasks/quality/README.md#try-your-own-wav-on-cpu)。

下表的任务 ID 传给 `examples/task_demo.py --task`，加上 `--gpus 0` 即可用 CPU 运行 Tiny。上面 `qwen-audio-jev` 命令的 `--task` 只接受 `choice`、`noul` 或 `score`。30 个任务已附录音，第 31 个任务“言语可懂度”需要按发布方流程在本地导入音频。[导入说明](tasks/intelligibility/README.md#audio-setup)

## Choice

在给定候选项中选一项。结果包含选中的标签和每项概率。

| 任务与标注样例 | 任务 ID | 基准与评测方法 |
| --- | --- | --- |
| [音频问答](tasks/audio_qa/README.md) | `audio_qa` | [MMAU](../benchmark/audio_qa/MMAU/README.md) |
| [语音语义理解](tasks/speech_understanding/README.md) | `speech_understanding` | [MMSU](../benchmark/speech_understanding/MMSU/README.md) |
| [银行服务意图](tasks/intent/README.md) | `intent` | [MINDS-14](../benchmark/intent/MINDS-14/README.md) |
| [汉语方言分类](tasks/dialect/README.md) | `dialect` | [KeSpeech](../benchmark/dialect/KeSpeech/README.md) |
| [乐器家族](tasks/instrument/README.md) | `instrument` | [NSynth](../benchmark/instrument/NSynth/README.md) |
| [声音场景](tasks/scene/README.md) | `scene` | [CochlScene](../benchmark/scene/CochlScene/README.md) |
| [非言语人声](tasks/non_speech_sound/README.md) | `non_speech_sound` | [NonSpeech7k](../benchmark/non_speech_sound/NonSpeech7k/README.md) |
| [语音情绪](tasks/emotion/README.md) | `emotion` | [MELD](../benchmark/emotion/MELD/README.md) |
| [城市声音](tasks/urban_sound/README.md) | `urban_sound` | [UrbanSound8K](../benchmark/urban_sound/UrbanSound8K/README.md) |
| [听感性别](tasks/speaker_gender/README.md) | `speaker_gender` | [LibriSpeech](../benchmark/speaker_gender/LibriSpeech/README.md) |
| [语音命令词](tasks/speech_command/README.md) | `speech_command` | [SpeechCommands-v2](../benchmark/speech_command/SpeechCommands-v2/README.md) |
| [语种识别](tasks/language/README.md) | `language` | [FLEURS-20](../benchmark/language/FLEURS-20/README.md) |
| [听感年龄段](tasks/speaker_age/README.md) | `speaker_age` | [Samromur-Age](../benchmark/speaker_age/Samromur-Age/README.md) |

## Noul

判断一个命题。`noul` 是该命题成立的概率。自定义问题时保留协议键 `true`、`false`，并用问题所用的语言写明二者的含义。[判断题输入格式](CALLING_EXAMPLES.md#noul)

| 任务与标注样例 | 任务 ID | 基准与评测方法 |
| --- | --- | --- |
| [两段录音是否为同一说话人](tasks/speaker_verification/README.md) | `speaker_verification` | [VoxCeleb1-O](../benchmark/speaker_verification/VoxCeleb1-O/README.md) |
| [音频是非问答](tasks/yes_no_qa/README.md) | `yes_no_qa` | [Clotho-AQA](../benchmark/yes_no_qa/Clotho-AQA/README.md) |
| [说话人是否说完该轮话](tasks/turn_completion/README.md) | `turn_completion` | [SmartTurn-v3.2](../benchmark/turn_completion/SmartTurn-v3.2/README.md) |
| [是否带有讽刺语气](tasks/sarcasm/README.md) | `sarcasm` | [PodSarc](../benchmark/sarcasm/PodSarc/README.md) |
| [是否为合成语音](tasks/synthetic_speech/README.md) | `synthetic_speech` | [In-the-Wild](../benchmark/synthetic_speech/In-the-Wild/README.md) |
| [片段中是否有语音](tasks/speech_activity/README.md) | `speech_activity` | [AMI-derived](../benchmark/speech_activity/AMI-derived/README.md) |
| [是否有多人同时说话](tasks/speech_overlap/README.md) | `speech_overlap` | [AMI-derived](../benchmark/speech_overlap/AMI-derived/README.md) |

## Score

依据按顺序排列的等级评分。若要得到 1–5 等实际量表上的期望值，需显式传入 `score_values`。[评分量表](../docs/input-output.md)

| 任务与标注样例 | 任务 ID | 基准与评测方法 |
| --- | --- | --- |
| [整体语音质量](tasks/quality/README.md) | `quality` | [NISQA](../benchmark/quality/NISQA/README.md) |
| [噪声对语音质量的影响](tasks/noisiness/README.md) | `noisiness` | [NISQA](../benchmark/noisiness/NISQA/README.md) |
| [断续对语音质量的影响](tasks/discontinuity/README.md) | `discontinuity` | [NISQA](../benchmark/discontinuity/NISQA/README.md) |
| [音色失真对语音质量的影响](tasks/coloration/README.md) | `coloration` | [NISQA](../benchmark/coloration/NISQA/README.md) |
| [响度对语音质量的影响](tasks/loudness/README.md) | `loudness` | [NISQA](../benchmark/loudness/NISQA/README.md) |
| [发音准确度](tasks/pronunciation_accuracy/README.md) | `pronunciation_accuracy` | [SpeechOcean762](../benchmark/pronunciation_accuracy/SpeechOcean762/README.md) |
| [流畅度](tasks/fluency/README.md) | `fluency` | [SpeechOcean762](../benchmark/fluency/SpeechOcean762/README.md) |
| [韵律](tasks/prosody/README.md) | `prosody` | [SpeechOcean762](../benchmark/prosody/SpeechOcean762/README.md) |
| [言语可懂度](tasks/intelligibility/README.md) | `intelligibility` | [TMHINT-QI](../benchmark/intelligibility/TMHINT-QI/README.md) |

## 流式任务

原版 Tiny 可以每接收 160 毫秒音频更新一次判断。整段文件可一次输出时间序列，实时采集的音频可按数据包送入模型。[文件与流式输入](../docs/streaming.md)

| 任务与标注样例 | 任务 ID | 基准与评测方法 |
| --- | --- | --- |
| [逐窗语音活动](tasks/streaming_vad/README.md) | `streaming_vad` | [AMI-streaming](../benchmark/streaming_vad/AMI-streaming/README.md) |
| [滚动信噪比等级](tasks/streaming_snr/README.md) | `streaming_snr` | [DNS5-derived](../benchmark/streaming_snr/DNS5-derived/README.md) |

## 用自己的数据微调

语音情绪可以用听众选中某种情绪的人数比例作为 Noul 监督值。例如，样例 4 指定演员表达喜悦，只听声音的 8 位听众有 4 位选中性、没有人选喜悦。[五段录音的逐类票数](tasks/emotion/README.md#what-did-listeners-hear) · [从 CREMA-D 生成训练清单](../finetune/crema_d.md#中文说明)

每条 JSONL 用 `request` 保存推理输入，用 `target` 单独保存标签。Choice 的标签是候选键，Noul 可用 0、1 或软概率。Score 使用从 0 起算的连续等级。流式样本按时间窗对齐目标和掩码。用独立录音划分训练、验证和测试集，使用已知标签比较训练前后的预测。任务目录中的 `split=demo` 用于走通格式，训练入口默认拒绝这些演示样本。

[FunASR 中文微调指南](https://github.com/modelscope/FunASR/blob/main/examples/qwen_audio_jev/finetune/README_zh.md) · [按业务任务准备数据](https://github.com/modelscope/FunASR/blob/main/examples/qwen_audio_jev/finetune/task-guide_zh.md) · [训练十类环境音](../finetune/esc10.ipynb) · [训练十个英文命令词](../finetune/speech_commands_zh.md)
