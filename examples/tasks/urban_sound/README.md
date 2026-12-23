# Urban sound classification

Five labelled records demonstrate the data format and task calls. Run commands
from the repository root. UrbanSound8K uses ten publisher folds. Report a frozen-model probe separately from an official ten-fold trained result.

## Audio setup

All five examples use public-source audio with per-file attribution and terms
in [audio_sources.json](audio_sources.json).

| Sample | Audio | Target preview |
| --- | --- | --- |
| 1 | [audio_0](../../audios/tasks/933564eaf493a3aa0d385041.wav) | `dog_bark` |
| 2 | [audio_0](../../audios/tasks/d5830ca2119098263922490c.wav) | `children_playing` |
| 3 | [audio_0](../../audios/tasks/6b791c26008eedd100c445fc.wav) | `children_playing` |
| 4 | [audio_0](../../audios/tasks/ab32365ffc28506ec03c52e2.wav) | `children_playing` |
| 5 | [audio_0](../../audios/tasks/29c4e814d4c7bdccd23082eb.wav) | `children_playing` |

The complete inputs and targets are in [samples.jsonl](samples.jsonl).
[demo.json](demo.json) contains the first standalone inference request. Each
record includes public dataset identity, source ID, attribution and terms.

## Run a demo

```bash
python examples/task_demo.py --task urban_sound --sample 1 --print-request
python examples/task_demo.py --task urban_sound --sample 1 --validate-only
python examples/task_demo.py --task urban_sound --sample 1 --checkpoint "$JEV_CHECKPOINT"
```

Select `--sample 2`, `3`, `4` or `5` for another record. Use `--audio`,
`--question` and `--criteria` to supply your own inputs. Streaming requires a
streaming-trained Tiny checkpoint with its matching tokenizer. Validation checks
the request and local paths; it does not run model inference.

## Evaluate

Follow the [UrbanSound8K recipe](../../../benchmark/urban_sound/UrbanSound8K/README.md)
for source acquisition, conversion, inference and metrics. Tutorial records are
not a complete benchmark, and historical report numbers are separate from new runs.

## Prepare data and fine-tune

Read the [data format guide](../../../finetune/README.md). Choice targets are
exact candidate keys, Noul targets are probabilities in 0–1, and Score targets
are continuous native levels in 0..K−1. Streaming targets/masks align to 160 ms steps.

Training uses [one visible GPU](../../../docs/environment.md#select-one-gpu). Validation runs without a GPU.

```bash
python finetune/train.py --data examples/tasks/urban_sound/samples.jsonl --allow-eval-examples --validate-only
python finetune/train.py \
  --data examples/tasks/urban_sound/samples.jsonl --allow-eval-examples \
  --checkpoint "$JEV_CHECKPOINT" --output runs/urban_sound-sft --trainable heads
```

The explicit evaluation-example flag is only for a throwaway format smoke test.
Use your own disjoint training data for real adaptation and untouched test data
for evaluation. Five tutorial records cannot establish training quality.
