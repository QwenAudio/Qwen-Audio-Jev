# Chinese dialect classification

Five labelled records demonstrate the data format and task calls. Run commands
from the repository root. KeSpeech uses nine Mandarin/subdialect classes. The bundled two-variety FLEURS demo has a different label set.

## Audio setup

All five examples use public-source audio with per-file attribution and terms
in [audio_sources.json](audio_sources.json).

| Sample | Audio | Target preview |
| --- | --- | --- |
| 1 | [audio_0](../../audios/tasks/601158e75e991eeff3dface8.wav) | `Mandarin Chinese` |
| 2 | [audio_0](../../audios/tasks/10d8a5ac432a79914e008fd1.wav) | `Mandarin Chinese` |
| 3 | [audio_0](../../audios/tasks/30f12f16ca5ff1866adcd6d2.wav) | `Mandarin Chinese` |
| 4 | [audio_0](../../audios/tasks/f22b542a5a2faa404e2e6ee2.wav) | `Cantonese` |
| 5 | [audio_0](../../audios/tasks/1e4d5706dc91a6c7898ab146.wav) | `Cantonese` |

The complete inputs and targets are in [samples.jsonl](samples.jsonl).
[demo.json](demo.json) contains the first standalone inference request. Each
record includes public dataset identity, source ID, attribution and terms.

## Run a demo

```bash
python examples/task_demo.py --task dialect --sample 1 --print-request
python examples/task_demo.py --task dialect --sample 1 --validate-only
python examples/task_demo.py --task dialect --sample 1 --checkpoint "$JEV_CHECKPOINT"
```

Select `--sample 2`, `3`, `4` or `5` for another record. Use `--audio`,
`--question` and `--criteria` to supply your own inputs. Streaming requires a
streaming-trained Tiny checkpoint with its matching tokenizer. Validation checks
the request and local paths; it does not run model inference.

## Evaluate

Follow the [KeSpeech recipe](../../../benchmark/dialect/KeSpeech/README.md)
for source acquisition, conversion, inference and metrics. Tutorial records are
not a complete benchmark, and historical report numbers are separate from new runs.

## Prepare data and fine-tune

Read the [data format guide](../../../finetune/README.md). Choice targets are
exact candidate keys, Noul targets are probabilities in 0–1, and Score targets
are continuous native levels in 0..K−1. Streaming targets/masks align to 160 ms steps.

Training uses [one visible GPU](../../../docs/environment.md#select-one-gpu). Validation runs without a GPU.

```bash
python finetune/train.py --data examples/tasks/dialect/samples.jsonl --allow-eval-examples --validate-only
python finetune/train.py \
  --data examples/tasks/dialect/samples.jsonl --allow-eval-examples \
  --checkpoint "$JEV_CHECKPOINT" --output runs/dialect-sft --trainable heads
```

The explicit evaluation-example flag is only for a throwaway format smoke test.
Use your own disjoint training data for real adaptation and untouched test data
for evaluation. Five tutorial records cannot establish training quality.
