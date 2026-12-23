# Language identification

Five labelled records demonstrate the data format and task calls. Run commands
from the repository root. Fixed 20-language FLEURS task. Downloaded full splits may differ from historical reported memberships.

## Audio setup

All five examples use public-source audio with per-file attribution and terms
in [audio_sources.json](audio_sources.json).

| Sample | Audio | Target preview |
| --- | --- | --- |
| 1 | [audio_0](../../audios/tasks/1b5c5fd5692b6bd3498997be.wav) | `English` |
| 2 | [audio_0](../../audios/tasks/d903ba75c0509b98e53f5b37.wav) | `English` |
| 3 | [audio_0](../../audios/tasks/ca74f7024818b8ac93936fac.wav) | `English` |
| 4 | [audio_0](../../audios/tasks/a5e87c825f74bc1cc3b5d5a1.wav) | `English` |
| 5 | [audio_0](../../audios/tasks/eae0e47a17addfaa92e59b4b.wav) | `English` |

The complete inputs and targets are in [samples.jsonl](samples.jsonl).
[demo.json](demo.json) contains the first standalone inference request. Each
record includes public dataset identity, source ID, attribution and terms.

## Run a demo

```bash
python examples/task_demo.py --task language --sample 1 --print-request
python examples/task_demo.py --task language --sample 1 --validate-only
python examples/task_demo.py --task language --sample 1 --checkpoint "$JEV_CHECKPOINT"
```

Select `--sample 2`, `3`, `4` or `5` for another record. Use `--audio`,
`--question` and `--criteria` to supply your own inputs. Streaming requires a
streaming-trained Tiny checkpoint with its matching tokenizer. Validation checks
the request and local paths; it does not run model inference.

## Evaluate

Follow the [FLEURS-20 recipe](../../../benchmark/language/FLEURS-20/README.md)
for source acquisition, conversion, inference and metrics. Tutorial records are
not a complete benchmark, and historical report numbers are separate from new runs.

## Prepare data and fine-tune

Read the [data format guide](../../../finetune/README.md). Choice targets are
exact candidate keys, Noul targets are probabilities in 0–1, and Score targets
are continuous native levels in 0..K−1. Streaming targets/masks align to 160 ms steps.

Training uses [one visible GPU](../../../docs/environment.md#select-one-gpu). Validation runs without a GPU.

```bash
python finetune/train.py --data examples/tasks/language/samples.jsonl --allow-eval-examples --validate-only
python finetune/train.py \
  --data examples/tasks/language/samples.jsonl --allow-eval-examples \
  --checkpoint "$JEV_CHECKPOINT" --output runs/language-sft --trainable heads
```

The explicit evaluation-example flag is only for a throwaway format smoke test.
Use your own disjoint training data for real adaptation and untouched test data
for evaluation. Five tutorial records cannot establish training quality.
