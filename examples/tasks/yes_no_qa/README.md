# Yes/no audio question answering

Five labelled records demonstrate the data format and task calls. Run commands
from the repository root. Preserve question IDs and yes/no labels. Multiple questions may share audio. Bundled speech-presence examples are not Clotho-AQA trials.

## Audio setup

All five examples use public-source audio with per-file attribution and terms
in [audio_sources.json](audio_sources.json).

| Sample | Audio | Target preview |
| --- | --- | --- |
| 1 | [audio_0](../../audios/tasks/0b1785dba56f22af426ccb25.wav) | `1` |
| 2 | [audio_0](../../audios/tasks/6b0b24796a1017a65007d392.wav) | `1` |
| 3 | [audio_0](../../audios/tasks/6bc58a4efdf20daac252b6b1.wav) | `1` |
| 4 | [audio_0](../../audios/tasks/2db232f2d626af81adb8b224.wav) | `1` |
| 5 | [audio_0](../../audios/tasks/62fa78c06e5a74d08d38ab3e.wav) | `1` |

The complete inputs and targets are in [samples.jsonl](samples.jsonl).
[demo.json](demo.json) contains the first standalone inference request. Each
record includes public dataset identity, source ID, attribution and terms.

## Run a demo

```bash
python examples/task_demo.py --task yes_no_qa --sample 1 --print-request
python examples/task_demo.py --task yes_no_qa --sample 1 --validate-only
python examples/task_demo.py --task yes_no_qa --sample 1 --checkpoint "$JEV_CHECKPOINT"
```

Select `--sample 2`, `3`, `4` or `5` for another record. Use `--audio`,
`--question` and `--criteria` to supply your own inputs. Streaming requires a
streaming-trained Tiny checkpoint with its matching tokenizer. Validation checks
the request and local paths; it does not run model inference.

## Evaluate

Follow the [Clotho-AQA recipe](../../../benchmark/yes_no_qa/Clotho-AQA/README.md)
for source acquisition, conversion, inference and metrics. Tutorial records are
not a complete benchmark, and historical report numbers are separate from new runs.

## Prepare data and fine-tune

Read the [data format guide](../../../finetune/README.md). Choice targets are
exact candidate keys, Noul targets are probabilities in 0–1, and Score targets
are continuous native levels in 0..K−1. Streaming targets/masks align to 160 ms steps.

Training uses [one visible GPU](../../../docs/environment.md#select-one-gpu). Validation runs without a GPU.

```bash
python finetune/train.py --data examples/tasks/yes_no_qa/samples.jsonl --allow-eval-examples --validate-only
python finetune/train.py \
  --data examples/tasks/yes_no_qa/samples.jsonl --allow-eval-examples \
  --checkpoint "$JEV_CHECKPOINT" --output runs/yes_no_qa-sft --trainable heads
```

The explicit evaluation-example flag is only for a throwaway format smoke test.
Use your own disjoint training data for real adaptation and untouched test data
for evaluation. Five tutorial records cannot establish training quality.
