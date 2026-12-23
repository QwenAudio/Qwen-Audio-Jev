# Speech emotion classification

Five labelled records demonstrate the data format and task calls. Run commands
from the repository root. Use the MELD publisher emotion mapping and preserve dialogue groups. Tutorial clips use CREMA-D actor-intended labels, not MELD or listener-majority scores.

## Audio setup

All five examples use public-source audio with per-file attribution and terms
in [audio_sources.json](audio_sources.json).

| Sample | Audio | Target preview |
| --- | --- | --- |
| 1 | [audio_0](../../audios/tasks/c6f94b2592487c7556bd86df.wav) | `anger` |
| 2 | [audio_0](../../audios/tasks/c992e624c48a6119b5635ef7.wav) | `disgust` |
| 3 | [audio_0](../../audios/tasks/cc84aa476b106f71364c079a.wav) | `fear` |
| 4 | [audio_0](../../audios/tasks/91d63d7a792a37b2ff8ac626.wav) | `joy` |
| 5 | [audio_0](../../audios/tasks/c75f74e03ae5783830733519.wav) | `sadness` |

The complete inputs and targets are in [samples.jsonl](samples.jsonl).
[demo.json](demo.json) contains the first standalone inference request. Each
record includes public dataset identity, source ID, attribution and terms.

## What did listeners hear?

The filenames encode the actors' instructions. CREMA-D also asked listeners to choose an emotion after hearing the voice alone. These are the published counts for the **same five recordings** in sample order.

| Sample | Actor instruction | Anger | Disgust | Fear | Happy | Neutral | Sad | Listeners |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | anger | 6 | 2 | 0 | 0 | 1 | 0 | 9 |
| 2 | disgust | 1 | 4 | 0 | 1 | 3 | 0 | 9 |
| 3 | fear | 2 | 0 | 5 | 0 | 2 | 0 | 9 |
| 4 | joy | 1 | 1 | 2 | 0 | 4 | 0 | 8 |
| 5 | sadness | 1 | 2 | 0 | 0 | 5 | 1 | 9 |

On [sample 4](../../audios/tasks/91d63d7a792a37b2ff8ac626.wav), neutral received the most audio-only votes (4/8). The existing Choice target of `joy` answers the question about the actor's instruction. To train on perceived emotion, the [FunASR listener-vote recipe](../../../finetune/crema_d.md) uses the fraction of listeners who chose each requested emotion. [Original CREMA-D votes](https://github.com/CheyneyComputerScience/CREMA-D/blob/1658cd342dff90010aa843eaeebd53610a08b1dc/processedResults/tabulatedVotes.csv) · [Rating protocol](https://github.com/CheyneyComputerScience/CREMA-D/blob/1658cd342dff90010aa843eaeebd53610a08b1dc/README.md)

## Run a demo

```bash
python examples/task_demo.py --task emotion --sample 1 --print-request
python examples/task_demo.py --task emotion --sample 1 --validate-only
python examples/task_demo.py --task emotion --sample 1 --checkpoint "$JEV_CHECKPOINT"
```

Select `--sample 2`, `3`, `4` or `5` for another record. Use `--audio`,
`--question` and `--criteria` to supply your own inputs. Streaming requires a
streaming-trained Tiny checkpoint with its matching tokenizer. Validation checks
the request and local paths; it does not run model inference.

## Evaluate

Follow the [MELD recipe](../../../benchmark/emotion/MELD/README.md)
for source acquisition, conversion, inference and metrics. Tutorial records are
not a complete benchmark, and historical report numbers are separate from new runs.

## Prepare data and fine-tune

Read the [data format guide](../../../finetune/README.md). Choice targets are
exact candidate keys, Noul targets are probabilities in 0–1, and Score targets
are continuous native levels in 0..K−1. Streaming targets/masks align to 160 ms steps.

Training uses [one visible GPU](../../../docs/environment.md#select-one-gpu). Validation runs without a GPU.

```bash
python finetune/train.py --data examples/tasks/emotion/samples.jsonl --allow-eval-examples --validate-only
python finetune/train.py \
  --data examples/tasks/emotion/samples.jsonl --allow-eval-examples \
  --checkpoint "$JEV_CHECKPOINT" --output runs/emotion-sft --trainable heads
```

The explicit evaluation-example flag is only for a throwaway format smoke test.
Use your own disjoint training data for real adaptation and untouched test data
for evaluation. Five tutorial records cannot establish training quality.
