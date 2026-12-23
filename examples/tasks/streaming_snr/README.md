# Streaming rolling SNR

Five labelled records demonstrate the data format and task calls. Run commands
from the repository root. The bundled tutorial mixes public LibriSpeech with generated Gaussian noise. It is separate from DNS5. Use preceding-1.28-second energy bins and mask undefined windows.

## Audio setup

All five examples use public-source audio with per-file attribution and terms
in [audio_sources.json](audio_sources.json).

| Sample | Audio | Target preview |
| --- | --- | --- |
| 1 | [audio_0](../../audios/tasks/9b82f5374786b74f7378e8d5.wav) | `[-100, -100, -100, -100, -100, -100, -100, 1, 2, 2, 2, 2, 2, 2, 1, 2, 1, 1, 1, 1, 1]` |
| 2 | [audio_0](../../audios/tasks/f5efc0e0d443cb99be289ef3.wav) | `[-100, -100, -100, -100, -100, -100, -100, 2, 3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2]` |
| 3 | [audio_0](../../audios/tasks/c418b262ebb835f615d4c555.wav) | `[-100, -100, -100, -100, -100, -100, -100, 3, 4, 4, 4, 4, 4, 4, 3, 4, 3, 3, 3, 3, 4]` |
| 4 | [audio_0](../../audios/tasks/b86fe23205f33489a25dc50a.wav) | `[-100, -100, -100, -100, -100, -100, -100, 4, 5, 5, 5, 5, 5, 5, 4, 5, 4, 4, 4, 4, 4]` |
| 5 | [audio_0](../../audios/tasks/286bd9219359088185c23bb4.wav) | `[-100, -100, -100, -100, -100, -100, -100, 6, 7, 7, 7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 6]` |

The complete inputs and targets are in [samples.jsonl](samples.jsonl).
[demo.json](demo.json) contains the first standalone inference request. Each
record includes public dataset identity, source ID, attribution and terms.

## Run a demo

```bash
python examples/task_demo.py --task streaming_snr --sample 1 --print-request
python examples/task_demo.py --task streaming_snr --sample 1 --validate-only
python examples/task_demo.py --task streaming_snr --sample 1 --checkpoint "$JEV_CHECKPOINT"
```

Select `--sample 2`, `3`, `4` or `5` for another record. Use `--audio`,
`--question` and `--criteria` to supply your own inputs. Streaming requires a
streaming-trained Tiny checkpoint with its matching tokenizer. Validation checks
the request and local paths; it does not run model inference.

## Evaluate

Follow the [DNS5-derived recipe](../../../benchmark/streaming_snr/DNS5-derived/README.md)
for source acquisition, conversion, inference and metrics. Tutorial records are
not a complete benchmark, and historical report numbers are separate from new runs.

## Prepare data and fine-tune

Read the [data format guide](../../../finetune/README.md). Choice targets are
exact candidate keys, Noul targets are probabilities in 0–1, and Score targets
are continuous native levels in 0..K−1. Streaming targets/masks align to 160 ms steps.

Training uses [one visible GPU](../../../docs/environment.md#select-one-gpu). Validation runs without a GPU.

```bash
python finetune/train.py --data examples/tasks/streaming_snr/samples.jsonl --allow-eval-examples --validate-only
python finetune/train.py \
  --data examples/tasks/streaming_snr/samples.jsonl --allow-eval-examples \
  --checkpoint "$JEV_CHECKPOINT" --output runs/streaming_snr-sft --trainable heads
```

The explicit evaluation-example flag is only for a throwaway format smoke test.
Use your own disjoint training data for real adaptation and untouched test data
for evaluation. Five tutorial records cannot establish training quality.
