# Speaker verification

Five labelled records demonstrate the data format and task calls. Run commands
from the repository root. Use official ordered VoxCeleb1-O pairs. Noul is P(same speaker). Select the operating threshold on separate validation data.

## Audio setup

All five examples use public-source audio with per-file attribution and terms
in [audio_sources.json](audio_sources.json).

| Sample | Audio | Target preview |
| --- | --- | --- |
| 1 | [audio_0](../../audios/tasks/103c3f15eb3715ebc6243d14.wav), [audio_1](../../audios/tasks/428b6bd1ef1f1bba4486d471.wav) | `1` |
| 2 | [audio_0](../../audios/tasks/428b6bd1ef1f1bba4486d471.wav), [audio_1](../../audios/tasks/103c3f15eb3715ebc6243d14.wav) | `1` |
| 3 | [audio_0](../../audios/tasks/103c3f15eb3715ebc6243d14.wav), [audio_1](../../audios/tasks/428b6bd1ef1f1bba4486d471.wav) | `1` |
| 4 | [audio_0](../../audios/tasks/428b6bd1ef1f1bba4486d471.wav), [audio_1](../../audios/tasks/103c3f15eb3715ebc6243d14.wav) | `1` |
| 5 | [audio_0](../../audios/tasks/103c3f15eb3715ebc6243d14.wav), [audio_1](../../audios/tasks/428b6bd1ef1f1bba4486d471.wav) | `1` |

The complete inputs and targets are in [samples.jsonl](samples.jsonl).
[demo.json](demo.json) contains the first standalone inference request. Each
record includes public dataset identity, source ID, attribution and terms.

## Run a demo

```bash
python examples/task_demo.py --task speaker_verification --sample 1 --print-request
python examples/task_demo.py --task speaker_verification --sample 1 --validate-only
python examples/task_demo.py --task speaker_verification --sample 1 --checkpoint "$JEV_CHECKPOINT"
```

To run this pair on CPU with the community INT8 graphs, follow the [ONNX speaker comparison](../../../docs/tiny-onnx.md#compare-two-recordings).

Select `--sample 2`, `3`, `4` or `5` for another record. Use `--audio`,
`--question` and `--criteria` to supply your own inputs. Streaming requires a
streaming-trained Tiny checkpoint with its matching tokenizer. Validation checks
the request and local paths; it does not run model inference.

## Evaluate

Follow the [VoxCeleb1-O recipe](../../../benchmark/speaker_verification/VoxCeleb1-O/README.md)
for source acquisition, conversion, inference and metrics. Tutorial records are
not a complete benchmark, and historical report numbers are separate from new runs.

## Prepare data and fine-tune

Read the [data format guide](../../../finetune/README.md). Choice targets are
exact candidate keys, Noul targets are probabilities in 0–1, and Score targets
are continuous native levels in 0..K−1. Streaming targets/masks align to 160 ms steps.

Training uses [one visible GPU](../../../docs/environment.md#select-one-gpu). Validation runs without a GPU.

```bash
python finetune/train.py --data examples/tasks/speaker_verification/samples.jsonl --allow-eval-examples --validate-only
python finetune/train.py \
  --data examples/tasks/speaker_verification/samples.jsonl --allow-eval-examples \
  --checkpoint "$JEV_CHECKPOINT" --output runs/speaker_verification-sft --trainable heads
```

The explicit evaluation-example flag is only for a throwaway format smoke test.
Use your own disjoint training data for real adaptation and untouched test data
for evaluation. Five tutorial records cannot establish training quality.
