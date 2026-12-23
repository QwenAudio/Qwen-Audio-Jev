# Streaming speech activity

Five labelled records demonstrate the data format and task calls. Run commands
from the repository root. Create aligned 160 ms targets from public AMI manual word intervals. This derived protocol is separate from the historical AISHELL-4 result.

## Audio setup

All five examples use public-source audio with per-file attribution and terms
in [audio_sources.json](audio_sources.json).

| Sample | Audio | Target preview |
| --- | --- | --- |
| 1 | [audio_0](../../audios/tasks/b758d43137757a7985c4c257.wav) | `[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ` |
| 2 | [audio_0](../../audios/tasks/a799352242fa2cf696135cfd.wav) | `[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ` |
| 3 | [audio_0](../../audios/tasks/1f80838329b26d99f8524e6d.wav) | `[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, ` |
| 4 | [audio_0](../../audios/tasks/1b981e7eea929835d978b527.wav) | `[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, ` |
| 5 | [audio_0](../../audios/tasks/c6ec87da273291232b596289.wav) | `[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, ` |

The complete inputs and targets are in [samples.jsonl](samples.jsonl).
[demo.json](demo.json) contains the first standalone inference request. Each
record includes public dataset identity, source ID, attribution and terms.

## Run a demo

Open **Speech activity (Tiny)** in the Jev Space (under **More tabs** on narrow
screens). Upload a recording or try the example, then select **Analyze speech
activity** to view the completed recording’s speech probabilities in 160 ms windows. [Try it in the Jev Space](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev)

```bash
python examples/task_demo.py --task streaming_vad --sample 1 --print-request
python examples/task_demo.py --task streaming_vad --sample 1 --validate-only
python examples/task_demo.py --task streaming_vad --sample 1 --checkpoint "$JEV_CHECKPOINT"
```

Select `--sample 2`, `3`, `4` or `5` for another record. Use `--audio`,
`--question` and `--criteria` to supply your own inputs. Streaming requires a
streaming-trained Tiny checkpoint with its matching tokenizer. Validation checks
the request and local paths; it does not run model inference.

## Evaluate

Follow the [AMI-streaming recipe](../../../benchmark/streaming_vad/AMI-streaming/README.md)
for source acquisition, conversion, inference and metrics. Tutorial records are
not a complete benchmark, and historical report numbers are separate from new runs.

## Prepare data and fine-tune

Read the [data format guide](../../../finetune/README.md). Choice targets are
exact candidate keys, Noul targets are probabilities in 0–1, and Score targets
are continuous native levels in 0..K−1. Streaming targets/masks align to 160 ms steps.

Training uses [one visible GPU](../../../docs/environment.md#select-one-gpu). Validation runs without a GPU.

```bash
python finetune/train.py --data examples/tasks/streaming_vad/samples.jsonl --allow-eval-examples --validate-only
python finetune/train.py \
  --data examples/tasks/streaming_vad/samples.jsonl --allow-eval-examples \
  --checkpoint "$JEV_CHECKPOINT" --output runs/streaming_vad-sft --trainable heads
```

The explicit evaluation-example flag is only for a throwaway format smoke test.
Use your own disjoint training data for real adaptation and untouched test data
for evaluation. Five tutorial records cannot establish training quality.
