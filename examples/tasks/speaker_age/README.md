# Perceived speaker age group

Five labelled records demonstrate the data format and task calls. Run commands
from the repository root. Derived age4 groups: 7–14, 15–24, 25–54 and 55–80. Exclude age buckets spanning boundaries. Session IDs do not prove unique speakers.

## Audio setup

All five examples use public-source audio with per-file attribution and terms
in [audio_sources.json](audio_sources.json).

| Sample | Audio | Target preview |
| --- | --- | --- |
| 1 | [audio_0](../../audios/tasks/2fdb521fa454e8fac8f74af5.wav) | `adult` |
| 2 | [audio_0](../../audios/tasks/d14c8b9f16d6943ee063040e.wav) | `adult` |
| 3 | [audio_0](../../audios/tasks/7d199b3b6a38d7bd4fa624f4.wav) | `young adult` |
| 4 | [audio_0](../../audios/tasks/9d494d30352e70d1a4996118.wav) | `adult` |
| 5 | [audio_0](../../audios/tasks/bee4f208d2d4d832c7ba1235.wav) | `older adult` |

The complete inputs and targets are in [samples.jsonl](samples.jsonl).
[demo.json](demo.json) contains the first standalone inference request. Each
record includes public dataset identity, source ID, attribution and terms.

## Run a demo

```bash
python examples/task_demo.py --task speaker_age --sample 1 --print-request
python examples/task_demo.py --task speaker_age --sample 1 --validate-only
python examples/task_demo.py --task speaker_age --sample 1 --checkpoint "$JEV_CHECKPOINT"
```

Select `--sample 2`, `3`, `4` or `5` for another record. Use `--audio`,
`--question` and `--criteria` to supply your own inputs. Streaming requires a
streaming-trained Tiny checkpoint with its matching tokenizer. Validation checks
the request and local paths; it does not run model inference.

## Evaluate

Follow the [Samromur-Age recipe](../../../benchmark/speaker_age/Samromur-Age/README.md)
for source acquisition, conversion, inference and metrics. Tutorial records are
not a complete benchmark, and historical report numbers are separate from new runs.

## Prepare data and fine-tune

Read the [data format guide](../../../finetune/README.md). Choice targets are
exact candidate keys, Noul targets are probabilities in 0–1, and Score targets
are continuous native levels in 0..K−1. Streaming targets/masks align to 160 ms steps.

Training uses [one visible GPU](../../../docs/environment.md#select-one-gpu). Validation runs without a GPU.

```bash
python finetune/train.py --data examples/tasks/speaker_age/samples.jsonl --allow-eval-examples --validate-only
python finetune/train.py \
  --data examples/tasks/speaker_age/samples.jsonl --allow-eval-examples \
  --checkpoint "$JEV_CHECKPOINT" --output runs/speaker_age-sft --trainable heads
```

The explicit evaluation-example flag is only for a throwaway format smoke test.
Use your own disjoint training data for real adaptation and untouched test data
for evaluation. Five tutorial records cannot establish training quality.
