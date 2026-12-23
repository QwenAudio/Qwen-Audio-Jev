# Internal dialect test set: selected calling examples

Eight recorded **Qwen-Audio-3.1-Jev-Tiny** examples, one per requested dialect.
Each Choice prediction matches its reference label; the independent Noul
dialect-presence prediction is also correct. Audio files are bundled below.

| Reference / recorded prediction | Audio | Duration (s) | Recorded Choice probability |
| --- | --- | ---: | ---: |
| 东北官话 | [dialect_eval_000233.wav](audio/northeastern.wav) | 9.96 | 96.1636% |
| 胶辽官话 | [dialect_eval_000828.wav](audio/jiao-liao.wav) | 8.86 | 99.4488% |
| 吴语 | [dialect_eval_001147.wav](audio/wu.wav) | 10.00 | 99.9991% |
| 赣语 | [dialect_eval_001336.wav](audio/gan.wav) | 8.16 | 99.8516% |
| 粤语 | [dialect_eval_001501.wav](audio/cantonese.wav) | 5.89 | 100.0000% |
| 西南官话 | [dialect_eval_000976.wav](audio/southwestern.wav) | 7.13 | 99.8978% |
| 闽语 | [dialect_eval_001467.wav](audio/min.wav) | 6.42 | 99.9979% |
| 客家话 | [dialect_eval_001786.wav](audio/hakka.wav) | 6.71 | 99.9995% |

## Run one example

Run from the repository root. These commands replay recorded outputs and
validate the bundled inputs without loading model weights:

```bash
PYTHONPATH=src python benchmark/dialect/internal_test_set/demo.py --dialect 东北官话 --recorded
PYTHONPATH=src python benchmark/dialect/internal_test_set/demo.py --dialect 吴语 --task noul --recorded
PYTHONPATH=src python benchmark/dialect/internal_test_set/demo.py --dialect 客家话 --validate-only
```

`--dialect` accepts 东北官话、胶辽官话、吴语、赣语、粤语、西南官话、闽语、客家话.
For a fresh model prediction, install the [HF environment](../../../docs/huggingface.md#dependencies),
set `JEV_CHECKPOINT` to the complete **Tiny** checkpoint, and omit `--recorded`:

For GPU inference, use [one visible GPU](../../../docs/environment.md#select-one-gpu) and keep the allocation from your scheduler.

```bash
PYTHONPATH=src python benchmark/dialect/internal_test_set/demo.py \
  --dialect 粤语 --checkpoint "$JEV_CHECKPOINT"
```

The script prints the actual question, candidates, audio path, reference and
response. `--task choice` is the default; `--task noul` asks whether dialect is
present. They are independent calls, not a routed end-to-end classifier.

## Exact recorded request

The Chinese question and all **16 original candidates, in original order** are
preserved. The candidates have not been reduced to the eight showcased labels:

```python
from qwen_audio_jev import JevModel
from qwen_audio_jev.data import load_examples

rows = load_examples("benchmark/dialect/internal_test_set/samples.jsonl")
row = next(row for row in rows if row["target"] == "东北官话")
model = JevModel(variant="qwen-audio-3.1-jev-tiny")  # reads JEV_CHECKPOINT
response = model.predict(**row["request"])
print(response["answers"]["coarse"])
```

The Choice question is `提供的音频是方言音频，请识别方言大类。`. Reference labels
are stored outside the request and are not passed to the model. The prompt
assumes dialect audio; it does not itself test whether the input is Mandarin.

## Validate, infer and score all eight

```bash
PYTHONPATH=src python benchmark/run.py \
  --data benchmark/dialect/internal_test_set/samples.jsonl --validate-only
PYTHONPATH=src python benchmark/run.py \
  --data benchmark/dialect/internal_test_set/samples.jsonl \
  --checkpoint "$JEV_CHECKPOINT" --output runs/internal-dialect/predictions.jsonl
PYTHONPATH=src python benchmark/evaluate.py \
  --data benchmark/dialect/internal_test_set/samples.jsonl \
  --predictions runs/internal-dialect/predictions.jsonl \
  --output runs/internal-dialect/metrics.json
```

Choose a new output directory on repeat runs. To inspect the stored predictions,
replace the predictions argument with `benchmark/dialect/internal_test_set/recorded_predictions.jsonl`.
The separate Noul inputs and outputs are `noul_samples.jsonl` and
`recorded_noul_predictions.jsonl`; evaluate the two task types separately.

## Selection and provenance

These examples were selected from the completed 2,000-record internal dialect
evaluation on 2026-12-03. Selection requires a correct coarse label, Noul
P(dialect) >= 0.95 and an unmodified 3–12-second 16 kHz mono WAV. Within each
class, candidates are ranked by the recorded Choice probability, then Noul
probability, then source ID. The Wu example additionally has a correct Wu
subtype prediction. Its showcased target remains the coarse label 吴语.

`provenance.json` records checkpoint fingerprints, source/result hashes,
source cohorts and original audio locations. Each local WAV was verified
against the frozen source bundle's SHA256 before copying.

**These are deliberately selected correct calling examples, not a random test
split or a benchmark performance estimate.** An 8/8 recorded result only
describes these selected examples. Probabilities are archived model outputs;
fresh results can vary with checkpoints and runtime versions. Internal source
audio retains its existing access and usage scope. This mixed-source set is
separate from the [nine-label KeSpeech recipe](../KeSpeech/README.md).
