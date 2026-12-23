# Spoken-language understanding

Five labelled records demonstrate the data format and task calls. Run commands
from the repository root. Preserve each publisher question, candidate order and ground-truth answer. Record source revision and membership.

## Audio setup

All five examples use public-source audio with per-file attribution and terms
in [audio_sources.json](audio_sources.json).

| Sample | Audio | Target preview |
| --- | --- | --- |
| 1 | [audio_0](../../audios/tasks/537dec0ead1ee733122d195d.wav) | `(C) India` |
| 2 | [audio_0](../../audios/tasks/e0ec7a44a335165c59cf2ee5.wav) | `(A) New Zealand` |
| 3 | [audio_0](../../audios/tasks/4dd3b4b69d1aaa00e79a868f.wav) | `(A) Australia` |
| 4 | [audio_0](../../audios/tasks/0233606a320d2eb1d5b819ad.wav) | `(D) United Kingdom` |
| 5 | [audio_0](../../audios/tasks/abeb5e5dc323ef33ef94d3e7.wav) | `(C) New Zealand` |

The complete inputs and targets are in [samples.jsonl](samples.jsonl).
[demo.json](demo.json) contains the first standalone inference request. Each
record includes public dataset identity, source ID, attribution and terms.

## Run a demo

```bash
python examples/task_demo.py --task speech_understanding --sample 1 --print-request
python examples/task_demo.py --task speech_understanding --sample 1 --validate-only
python examples/task_demo.py --task speech_understanding --sample 1 --checkpoint "$JEV_CHECKPOINT"
```

Select `--sample 2`, `3`, `4` or `5` for another record. Use `--audio`,
`--question` and `--criteria` to supply your own inputs. Streaming requires a
streaming-trained Tiny checkpoint with its matching tokenizer. Validation checks
the request and local paths; it does not run model inference.

## Evaluate

Follow the [MMSU recipe](../../../benchmark/speech_understanding/MMSU/README.md)
for source acquisition, conversion, inference and metrics. Tutorial records are
not a complete benchmark, and historical report numbers are separate from new runs.

## Prepare data and fine-tune

Read the [data format guide](../../../finetune/README.md). Choice targets are
exact candidate keys, Noul targets are probabilities in 0–1, and Score targets
are continuous native levels in 0..K−1. Streaming targets/masks align to 160 ms steps.

Training uses [one visible GPU](../../../docs/environment.md#select-one-gpu). Validation runs without a GPU.

```bash
python finetune/train.py --data examples/tasks/speech_understanding/samples.jsonl --allow-eval-examples --validate-only
python finetune/train.py \
  --data examples/tasks/speech_understanding/samples.jsonl --allow-eval-examples \
  --checkpoint "$JEV_CHECKPOINT" --output runs/speech_understanding-sft --trainable heads
```

The explicit evaluation-example flag is only for a throwaway format smoke test.
Use your own disjoint training data for real adaptation and untouched test data
for evaluation. Five tutorial records cannot establish training quality.
