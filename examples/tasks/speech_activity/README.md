# Segment-level speech activity

Five labelled records demonstrate the data format and task calls. Run commands
from the repository root. AMI-derived word activity uses annotated intervals and explicit windows. Report its protocol separately from diarization DER or streaming VAD.

## Audio setup

All five examples use public-source audio with per-file attribution and terms
in [audio_sources.json](audio_sources.json).

| Sample | Audio | Target preview |
| --- | --- | --- |
| 1 | [audio_0](../../audios/tasks/69222fb41b75c967f8bdc58e.wav) | `0.0` |
| 2 | [audio_0](../../audios/tasks/0ecc02acca2e38aea43b6a7b.wav) | `0.0` |
| 3 | [audio_0](../../audios/tasks/b8c4f0c406f0cc7504d7bc95.wav) | `0.0` |
| 4 | [audio_0](../../audios/tasks/a93c1432307b97a942cabe86.wav) | `0.0` |
| 5 | [audio_0](../../audios/tasks/2d4035cb44b77e95b241cc43.wav) | `0.0` |

The complete inputs and targets are in [samples.jsonl](samples.jsonl).
[demo.json](demo.json) contains the first standalone inference request. Each
record includes public dataset identity, source ID, attribution and terms.

## Run a demo

```bash
python examples/task_demo.py --task speech_activity --sample 1 --print-request
python examples/task_demo.py --task speech_activity --sample 1 --validate-only
python examples/task_demo.py --task speech_activity --sample 1 --checkpoint "$JEV_CHECKPOINT"
```

Select `--sample 2`, `3`, `4` or `5` for another record. Use `--audio`,
`--question` and `--criteria` to supply your own inputs. Streaming requires a
streaming-trained Tiny checkpoint with its matching tokenizer. Validation checks
the request and local paths; it does not run model inference.

## Evaluate

Follow the [AMI-derived recipe](../../../benchmark/speech_activity/AMI-derived/README.md)
for source acquisition, conversion, inference and metrics. Tutorial records are
not a complete benchmark, and historical report numbers are separate from new runs.

## Prepare data and fine-tune

Read the [data format guide](../../../finetune/README.md). Choice targets are
exact candidate keys, Noul targets are probabilities in 0–1, and Score targets
are continuous native levels in 0..K−1. Streaming targets/masks align to 160 ms steps.

Training uses [one visible GPU](../../../docs/environment.md#select-one-gpu). Validation runs without a GPU.

```bash
python finetune/train.py --data examples/tasks/speech_activity/samples.jsonl --allow-eval-examples --validate-only
python finetune/train.py \
  --data examples/tasks/speech_activity/samples.jsonl --allow-eval-examples \
  --checkpoint "$JEV_CHECKPOINT" --output runs/speech_activity-sft --trainable heads
```

The explicit evaluation-example flag is only for a throwaway format smoke test.
Use your own disjoint training data for real adaptation and untouched test data
for evaluation. Five tutorial records cannot establish training quality.
