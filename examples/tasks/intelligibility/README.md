# Speech intelligibility

Five labelled records demonstrate the data format and task calls. Run commands
from the repository root. Use human intelligibility_score means grouped by exact file_name. Preserve all 1978 official test WAVs for a full-test report. Do not substitute MOS for intelligibility.

## Audio setup

Audio is not redistributed in this repository. Obtain TMHINT-QI from the
[publisher](https://github.com/yuwchen/InQSS), then import the five original
files after reviewing the publisher terms:

```bash
python examples/import_publisher_audio.py --task intelligibility --source-dir data/tmhint
```

The importer verifies publisher file hashes and writes only to an ignored local
cache. Audio links and inference commands below work after this import.

| Sample | Audio | Target preview |
| --- | --- | --- |
| 1 | [audio_0](../../demo-audios/tmhint/DDAE_snr-2_babble_TMHINT_b2_21_06.wav) | `0.0` |
| 2 | [audio_0](../../demo-audios/tmhint/DDAE_snr-2_babble_TMHINT_b2_21_08.wav) | `0.3` |
| 3 | [audio_0](../../demo-audios/tmhint/DDAE_snr-2_babble_TMHINT_b2_23_04.wav) | `8.4` |
| 4 | [audio_0](../../demo-audios/tmhint/DDAE_snr-2_babble_TMHINT_b2_25_08.wav) | `1.5000000000000002` |
| 5 | [audio_0](../../demo-audios/tmhint/DDAE_snr-2_babble_TMHINT_b2_26_04.wav) | `6.075` |

The complete inputs and targets are in [samples.jsonl](samples.jsonl).
[demo.json](demo.json) contains the first standalone inference request. Each
record includes public dataset identity, source ID, attribution and terms.

## Run a demo

```bash
python examples/task_demo.py --task intelligibility --sample 1 --print-request
python examples/task_demo.py --task intelligibility --sample 1 --validate-only
python examples/task_demo.py --task intelligibility --sample 1 --checkpoint "$JEV_CHECKPOINT"
```

Select `--sample 2`, `3`, `4` or `5` for another record. Use `--audio`,
`--question` and `--criteria` to supply your own inputs. Streaming requires a
streaming-trained Tiny checkpoint with its matching tokenizer. Validation checks
the request and local paths; it does not run model inference.

## Evaluate

Follow the [TMHINT-QI recipe](../../../benchmark/intelligibility/TMHINT-QI/README.md)
for source acquisition, conversion, inference and metrics. Tutorial records are
not a complete benchmark, and historical report numbers are separate from new runs.

## Prepare data and fine-tune

Read the [data format guide](../../../finetune/README.md). Choice targets are
exact candidate keys, Noul targets are probabilities in 0–1, and Score targets
are continuous native levels in 0..K−1. Streaming targets/masks align to 160 ms steps.

Training uses [one visible GPU](../../../docs/environment.md#select-one-gpu). Validation runs without a GPU.

```bash
python finetune/train.py --data examples/tasks/intelligibility/samples.jsonl --allow-eval-examples --validate-only
python finetune/train.py \
  --data examples/tasks/intelligibility/samples.jsonl --allow-eval-examples \
  --checkpoint "$JEV_CHECKPOINT" --output runs/intelligibility-sft --trainable heads
```

The explicit evaluation-example flag is only for a throwaway format smoke test.
Use your own disjoint training data for real adaptation and untouched test data
for evaluation. Five tutorial records cannot establish training quality.
