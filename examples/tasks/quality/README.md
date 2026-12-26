# Overall perceived speech quality

Five labelled records demonstrate the data format and task calls. Run commands
from the repository root. Use human MOS. For five levels, native target=MOS−1 and mapped output=MOS.

## Audio setup

All five examples use public-source audio with per-file attribution and terms
in [audio_sources.json](audio_sources.json).

| Sample | Audio | Native target (0–4) | Listener MOS (1–5) |
| --- | --- | ---: | ---: |
| 1 | [audio_0](../../audios/tasks/2e24e465731963e98d81f4b2.wav) | `3.75` | 4.750 |
| 2 | [audio_0](../../audios/tasks/0240c880c819b3fa01e78e39.wav) | `3.4166666666666696` | 4.417 |
| 3 | [audio_0](../../audios/tasks/c540e15a2a5af9a0f4255809.wav) | `3.5416666666666696` | 4.542 |
| 4 | [audio_0](../../audios/tasks/cba9e58802dc16001a198036.wav) | `3.6666666666666696` | 4.667 |
| 5 | [audio_0](../../audios/tasks/989c7a99436de30a8236dc8c.wav) | `0.375` | 1.375 |

The complete inputs and targets are in [samples.jsonl](samples.jsonl).
[demo.json](demo.json) contains the first standalone inference request. Each
record includes public dataset identity, source ID, attribution and terms.

## Try your own WAV on CPU

After [CPU setup](../../../README.md#try-tiny-on-cpu), try sample 5 and
replace `my-call.wav` with a short speech recording.

完成 [CPU 环境准备](../../../README.zh-CN.md#在-cpu-上试用-tiny) 后，先试样例 5，
再把 `my-call.wav` 换成自己的短语音。

```bash
python examples/task_demo.py --task quality --gpus 0 --checkpoint checkpoints/jev-tiny --sample 5
python examples/task_demo.py --task quality --gpus 0 --checkpoint checkpoints/jev-tiny --audio "my-call.wav"
```

Read `answers.quality.mapped_score` on a 1–5 scale. On sample 5, Tiny
returned 4.874 in one CPU run. The 24 listeners averaged 1.375. Listen
to the clip before choosing a cutoff for your own recordings.

查看 `answers.quality.mapped_score`，范围为 1–5 分。样例 5 在一次 CPU
实测中得到 4.874 分，24 位听众的平均分为 1.375。请先复听，再为自己的录音设定阈值。

## Run a demo

Preview and validate without weights. The last command uses one GPU.

前两条命令无需权重，最后一条使用一张 GPU。

```bash
python examples/task_demo.py --task quality --sample 1 --print-request
python examples/task_demo.py --task quality --sample 1 --validate-only
python examples/task_demo.py --task quality --sample 1 --checkpoint "$JEV_CHECKPOINT"
```

Select any of the five samples with `--sample 1` through `--sample 5`. Use
`--question` and `--criteria` to change the prompt.

## Evaluate

[Compare the original and fine-tuned scores on these five clips](../../decision_heads/README.md#check-a-labelled-split) · [中文步骤](../../decision_heads/README.zh-CN.md)

In the CPU example the average error drops, yet three predictions move farther from the listener mean. Listen to samples 4 and 5 above and compare their individual errors.

See how the original Tiny model ranked 232 German call recordings against 24 listeners, inspect the results per recording, or reproduce the four-thread CPU run. [LIVETALK evaluation](../../../benchmark/quality/NISQA/README.md#reproduce-the-livetalk-call-quality-ranking-on-cpu)

## Prepare data and fine-tune

Read the [data format guide](../../../finetune/README.md). Choice targets are
exact candidate keys, Noul targets are probabilities in 0–1, and Score targets
are continuous native levels in 0..K−1. Streaming targets/masks align to 160 ms steps.

Training uses [one visible GPU](../../../docs/environment.md#select-one-gpu). Validation runs without a GPU.

```bash
python finetune/train.py --data examples/tasks/quality/samples.jsonl --allow-eval-examples --validate-only
python finetune/train.py \
  --data examples/tasks/quality/samples.jsonl --allow-eval-examples \
  --checkpoint "$JEV_CHECKPOINT" --output runs/quality-sft --trainable heads
```

The explicit evaluation-example flag is only for a throwaway format smoke test.
Use your own disjoint training data for real adaptation and untouched test data
for evaluation. Five tutorial records cannot establish training quality.
