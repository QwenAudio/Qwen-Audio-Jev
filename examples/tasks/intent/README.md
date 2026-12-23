# Banking-service intent recognition

Five labelled records demonstrate the data format and task calls. Run commands
from the repository root. MINDS-14 provides a train split only. A frozen-model probe is not an official held-out test. Create a disjoint holdout before fine-tuning.

## Audio setup

All five examples use public-source audio with per-file attribution and terms
in [audio_sources.json](audio_sources.json).

| Sample | Audio | Target preview |
| --- | --- | --- |
| 1 | [audio_0](../../audios/tasks/8c646bd04a475f84b201ad0a.wav) | `joint_account` |
| 2 | [audio_0](../../audios/tasks/ef036ff4cce639c8bbc38e0a.wav) | `joint_account` |
| 3 | [audio_0](../../audios/tasks/58200828b1c8018e5f69b6e4.wav) | `joint_account` |
| 4 | [audio_0](../../audios/tasks/b37328520af7e4e6a961a6cb.wav) | `joint_account` |
| 5 | [audio_0](../../audios/tasks/9a551223c96163019c0be6b8.wav) | `joint_account` |

The complete inputs and targets are in [samples.jsonl](samples.jsonl).
[demo.json](demo.json) contains the first standalone inference request. Each
record includes public dataset identity, source ID, attribution and terms.

## Run a demo

```bash
python examples/task_demo.py --task intent --sample 1 --print-request
python examples/task_demo.py --task intent --sample 1 --validate-only
python examples/task_demo.py --task intent --sample 1 --checkpoint "$JEV_CHECKPOINT"
```

Select `--sample 2`, `3`, `4` or `5` for another record. Use `--audio`,
`--question` and `--criteria` to supply your own inputs. Streaming requires a
streaming-trained Tiny checkpoint with its matching tokenizer. Validation checks
the request and local paths; it does not run model inference.

## Evaluate

Follow the [MINDS-14 recipe](../../../benchmark/intent/MINDS-14/README.md)
for source acquisition, conversion, inference and metrics. Tutorial records are
not a complete benchmark, and historical report numbers are separate from new runs.

## Prepare data and fine-tune

Read the [data format guide](../../../finetune/README.md). Choice targets are
exact candidate keys, Noul targets are probabilities in 0–1, and Score targets
are continuous native levels in 0..K−1. Streaming targets/masks align to 160 ms steps.

Training uses [one visible GPU](../../../docs/environment.md#select-one-gpu). Validation runs without a GPU.

```bash
python finetune/train.py --data examples/tasks/intent/samples.jsonl --validate-only
python finetune/train.py \
  --data examples/tasks/intent/samples.jsonl \
  --checkpoint "$JEV_CHECKPOINT" --output runs/intent-sft --trainable heads
```

The explicit evaluation-example flag is only for a throwaway format smoke test.
Use your own disjoint training data for real adaptation and untouched test data
for evaluation. Five tutorial records cannot establish training quality.
