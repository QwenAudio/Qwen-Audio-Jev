# Human non-speech sound classification

Five labelled records demonstrate the data format and task calls. Run commands
from the repository root. Use publisher train/test membership and original sound labels. Dataset-specific audio licenses remain applicable.

## Audio setup

All five examples use public-source audio with per-file attribution and terms
in [audio_sources.json](audio_sources.json).

| Sample | Audio | Target preview |
| --- | --- | --- |
| 1 | [audio_0](../../audios/tasks/c69572f5b4628b961ee02d75.wav) | `breath` |
| 2 | [audio_0](../../audios/tasks/04ea5d1ef65aaa1dddb165d0.wav) | `breath` |
| 3 | [audio_0](../../audios/tasks/2fc5228ba8b1e8881cfcddd9.wav) | `breath` |
| 4 | [audio_0](../../audios/tasks/69720ee9fe03d1b29c2e392b.wav) | `breath` |
| 5 | [audio_0](../../audios/tasks/28a95c2c1a86332ebc0360e9.wav) | `breath` |

The complete inputs and targets are in [samples.jsonl](samples.jsonl).
[demo.json](demo.json) contains the first standalone inference request. Each
record includes public dataset identity, source ID, attribution and terms.

## Run a demo

```bash
python examples/task_demo.py --task non_speech_sound --sample 1 --print-request
python examples/task_demo.py --task non_speech_sound --sample 1 --validate-only
python examples/task_demo.py --task non_speech_sound --sample 1 --checkpoint "$JEV_CHECKPOINT"
```

Select `--sample 2`, `3`, `4` or `5` for another record. Use `--audio`,
`--question` and `--criteria` to supply your own inputs. Streaming requires a
streaming-trained Tiny checkpoint with its matching tokenizer. Validation checks
the request and local paths; it does not run model inference.

## Evaluate

Follow the [NonSpeech7k recipe](../../../benchmark/non_speech_sound/NonSpeech7k/README.md)
for source acquisition, conversion, inference and metrics. Tutorial records are
not a complete benchmark, and historical report numbers are separate from new runs.

## Prepare data and fine-tune

Read the [data format guide](../../../finetune/README.md). Choice targets are
exact candidate keys, Noul targets are probabilities in 0–1, and Score targets
are continuous native levels in 0..K−1. Streaming targets/masks align to 160 ms steps.

Training uses [one visible GPU](../../../docs/environment.md#select-one-gpu). Validation runs without a GPU.

```bash
python finetune/train.py --data examples/tasks/non_speech_sound/samples.jsonl --allow-eval-examples --validate-only
python finetune/train.py \
  --data examples/tasks/non_speech_sound/samples.jsonl --allow-eval-examples \
  --checkpoint "$JEV_CHECKPOINT" --output runs/non_speech_sound-sft --trainable heads
```

The explicit evaluation-example flag is only for a throwaway format smoke test.
Use your own disjoint training data for real adaptation and untouched test data
for evaluation. Five tutorial records cannot establish training quality.
