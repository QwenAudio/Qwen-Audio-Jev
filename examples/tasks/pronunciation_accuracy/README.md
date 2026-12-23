# Pronunciation accuracy

Five labelled records demonstrate the data format and task calls. Run commands
from the repository root. Preserve reference text and sentence-level human ratings. For ten native levels, target=9*original_0_to_10/10.

## Audio setup

All five examples use public-source audio with per-file attribution and terms
in [audio_sources.json](audio_sources.json).

| Sample | Audio | Target preview |
| --- | --- | --- |
| 1 | [audio_0](../../audios/tasks/02cf77504d9523c05edf7f77.wav) | `8.1` |
| 2 | [audio_0](../../audios/tasks/80915398c122b3a11b2d3c15.wav) | `6.3` |
| 3 | [audio_0](../../audios/tasks/d3f13179e31cf245147606a5.wav) | `8.1` |
| 4 | [audio_0](../../audios/tasks/4ee0381695b6fb46cbf81f4f.wav) | `7.2` |
| 5 | [audio_0](../../audios/tasks/2ac31a7dbbf427e8f52b635d.wav) | `8.1` |

The complete inputs and targets are in [samples.jsonl](samples.jsonl).
[demo.json](demo.json) contains the first standalone inference request. Each
record includes public dataset identity, source ID, attribution and terms.

## Run a demo

```bash
python examples/task_demo.py --task pronunciation_accuracy --sample 1 --print-request
python examples/task_demo.py --task pronunciation_accuracy --sample 1 --validate-only
python examples/task_demo.py --task pronunciation_accuracy --sample 1 --checkpoint "$JEV_CHECKPOINT"
```

Select `--sample 2`, `3`, `4` or `5` for another record. Use `--audio`,
`--question` and `--criteria` to supply your own inputs. Streaming requires a
streaming-trained Tiny checkpoint with its matching tokenizer. Validation checks
the request and local paths; it does not run model inference.

## Evaluate

Follow the [SpeechOcean762 recipe](../../../benchmark/pronunciation_accuracy/SpeechOcean762/README.md)
for source acquisition, conversion, inference and metrics. Tutorial records are
not a complete benchmark, and historical report numbers are separate from new runs.

## Prepare data and fine-tune

Read the [data format guide](../../../finetune/README.md). Choice targets are
exact candidate keys, Noul targets are probabilities in 0–1, and Score targets
are continuous native levels in 0..K−1. Streaming targets/masks align to 160 ms steps.

Training uses [one visible GPU](../../../docs/environment.md#select-one-gpu). Validation runs without a GPU.

```bash
python finetune/train.py --data examples/tasks/pronunciation_accuracy/samples.jsonl --allow-eval-examples --validate-only
python finetune/train.py \
  --data examples/tasks/pronunciation_accuracy/samples.jsonl --allow-eval-examples \
  --checkpoint "$JEV_CHECKPOINT" --output runs/pronunciation_accuracy-sft --trainable heads
```

The explicit evaluation-example flag is only for a throwaway format smoke test.
Use your own disjoint training data for real adaptation and untouched test data
for evaluation. Five tutorial records cannot establish training quality.
