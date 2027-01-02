# Benchmarks: acquire → prepare → infer → evaluate

Recipes are organized as `task / benchmark`. Each directory documents source
acquisition, format conversion, inference, evaluation, protocol differences and
evaluation status. Choose a task in
[examples/TASKS.md](../examples/TASKS.md).

The benchmark runner loads a Hugging Face model and writes predictions keyed by
benchmark record ID for the evaluator. To try a task sample with the FunASR vLLM
backend, use the [task demo instructions](../examples/TASKS.md#run-a-demo).

For comparisons, keep `request.question_id` fixed for the same question across
recordings and runs. Put the unique identifier for each example in the JSONL
row’s top-level `id`. The [request format](../docs/input-output.md#one-question-per-request)
explains how the model uses the question ID.

Before comparing a trained model with its base, [check the test split against
both training and validation](../finetune/check-splits.md). Use `--group-key`
to check source recordings or speakers when those IDs are available.

For bundled, verified dialect calls, see the
[internal dialect test-set examples](dialect/internal_test_set/README.md): one
recorded correct Jev-Tiny example for each of eight dialects, with audio,
copy-ready calls and the original 16-candidate probabilities. These selected
examples demonstrate calling conventions rather than full-test performance.

For a paired TTS evaluation, [measure recording and candidate order effects](../docs/pairwise-voice-preference.md) on your own voices, regenerate the 16 English and French example pairs, or [compare with listener votes on Taiwan Mandarin TTS](../docs/pairwise-voice-preference.md#compare-with-listener-votes-on-taiwan-mandarin-tts).

## Start with language identification

Install the HF environment described in the root README and set
`JEV_CHECKPOINT`. For public downloads and conversion, also run
`pip install -r requirements/benchmark.txt`. Validation and scoring of prepared
JSONL use the Python standard library; real inference requires the HF environment.

Inference defaults to [one visible GPU](../docs/environment.md#select-one-gpu). For Tiny on CPU, add `--gpus 0` to `benchmark/run.py`.

```bash
# Download five records from one language to check acquisition and conversion.
python benchmark/prepare.py --task language --hf --split test \
  --language-configs en_us --limit 5 --output data/fleurs-smoke/eval.jsonl
python benchmark/run.py --data data/fleurs-smoke/eval.jsonl --validate-only

# Prepare the complete test split for the fixed 20-language task.
# Each record stores the resolved source revision.
python benchmark/prepare.py --task language --hf --split test \
  --output data/fleurs20/eval.jsonl
python benchmark/run.py \
  --data data/fleurs20/eval.jsonl --checkpoint "$JEV_CHECKPOINT" \
  --output runs/fleurs20/predictions.jsonl
python benchmark/evaluate.py --data data/fleurs20/eval.jsonl \
  --predictions runs/fleurs20/predictions.jsonl --output runs/fleurs20/metrics.json
```

FLEURS-20 is a derived task with a fixed candidate set. The complete public test
split may have different membership from historical reported subsets. Record the
exact membership of each new run.

## Compare Tiny checkpoints on a CPU

Set `JEV_CHECKPOINT` to the original Tiny directory and `TUNED_CHECKPOINT` to the
exported Tiny directory. Use the same labelled test manifest for both runs. Each
invocation keeps one Jev-Tiny model in memory and scores every row in float32.
The default uses one visible GPU in bfloat16 and also supports the full Jev
model. Install FFmpeg and the [Tiny CPU environment](../docs/environment.md#run-jev-tiny-on-cpu).

```bash
TEST=data/my-task/test.jsonl
REPORT=$(mktemp -d)
score_checkpoint() {
  python benchmark/run.py --gpus 0 --data "$TEST" --checkpoint "$2" \
    --output "$REPORT/$1.jsonl" &&
  python benchmark/evaluate.py --data "$TEST" --predictions "$REPORT/$1.jsonl" \
    --output "$REPORT/$1.metrics.json"
}
score_checkpoint original "$JEV_CHECKPOINT" && score_checkpoint tuned "$TUNED_CHECKPOINT"
```

For a Choice manifest, compare the two prediction files directly:

```bash
python benchmark/evaluate.py --data "$TEST" --predictions "$REPORT/tuned.jsonl" \
    --choice-baseline "$REPORT/original.jsonl" --output "$REPORT/changes.json"
```

`choice_comparison` counts decisions that stayed correct, stayed wrong, were
fixed or regressed. The accuracy delta is current minus baseline as a fraction.
For example, one fix and one regression cancel in the average but both appear
in `changes`, in manifest order. Each change includes the record ID, target and
both choices. Streaming comparisons include the zero-based `step_index` in the
original stream and omit unsupervised steps. Both files must cover the same
manifest exactly, but their line order may differ.

Both prediction files use the same recording IDs. Choice, Noul and Score requests
can share a prediction run, including Tiny streaming requests. For metrics, use one head and one streaming mode per test manifest.
The `.run.json` receipts record the inference device and dtype for each checkpoint.

## Three data entry points

| Entry point | Usage |
| --- | --- |
| Direct public download | `prepare.py --hf`: FLEURS, MINDS-14 and three SpeechOcean762 rating dimensions. Pins the HF parquet commit and reads embedded audio bytes without executing dataset scripts. |
| Local labelled ChatML | `prepare.py --native source.jsonl` imports one labelled question per example. For multiple questions, [select one by ID](../finetune/README.md#select-a-question-from-labelled-chatml) with `--question-id`. |
| Your own or downloaded data | `prepare.py --csv labels.csv`, or prepare labelled JSONL directly using [the data guide](../finetune/README.md). |
| Per-recording Choice options in Arrow | [Export ordered option records](../finetune/README.md#keep-each-rows-choices-in-arrow) from labelled JSONL before loading the dataset. |

Other datasets have different acquisition requirements. Each recipe links to
the publisher, including access requirements where applicable. Native conversion
requires FFmpeg. Use `--audio-map` for an exact mapping from source attachment
identifiers to local files. Relative paths in the map resolve from the map's
directory. A missing mapped file stops conversion even if the original path
exists. Unlisted IDs still use the normal audio lookup. Conversion processes
the complete input by default. `--limit` selects a smoke subset. Output files
must be new.

Streaming data requires aligned per-step targets and masks. Paired tasks retain
reference/comparison order. Explicitly resolve concatenation semantics for
multi-segment examples; the converter rejects unsupported attachments. Hidden
gold records cannot produce a labelled evaluation set.

To reproduce an old report, explicitly freeze its membership, label mapping and
exclusion protocol. The generic scorer does not infer them from a dataset name.

## Outputs and metrics

`run.py` loads one resident HF model and runs examples sequentially. Each output
line contains `id` and `response`; targets never enter the model inputs. On
completion, `predictions.run.json` records the dataset hash, checkpoint identity,
sequence length, software versions and elapsed time. A failed run may leave
partial predictions. Scoring rejects missing, duplicate or extra IDs; choose a
new output file when rerunning.

Use the SDK from this checkout to validate labelled files. For example,
`python benchmark/run.py --data test.jsonl --validate-only` checks the
manifest without loading weights. Each JSON object needs unique keys, including
the labels in `request.criteria`. The evaluator checks prediction fields too.
For `predictions.jsonl:2: Duplicate JSON key 'id'`, inspect the raw second
line and regenerate the predictions with one ID per record. Blank lines count
in diagnostics. Reusing a question ID across different records is fine.

| Task | Metrics |
| --- | --- |
| Fixed-label classification | Accuracy and macro-F1 over the complete candidate class set. |
| QA with question-specific candidates | Accuracy; unrelated answer spaces are not combined into macro-F1. |
| Binary Noul | Accuracy, F1, recall, ROC AUC, interpolated EER and Brier; default threshold=0.5. |
| Noul listener vote fractions | Use `--noul-vote-baseline TRAIN.jsonl` to compare the clip-mean squared error with a constant fit to the training labels. [End-to-end example](../finetune/crema_d.md#score-against-listener-vote-fractions) |
| Continuous Score | MAE/RMSE after division by K−1, Pearson and Spearman. |
| Streaming | Applies supervision masks first; SNR also reports expected-level MAE, argmax accuracy and accuracy within one level. |

Accuracy, F1, AUC and EER are fractions in 0–1; multiply by 100 for percentages.
Single-class binary sets have null AUC/EER, and constant rating arrays have null
correlations. Select thresholds on independent validation data and fix them
before test evaluation.

### Select a binary Noul threshold on validation data

For a task such as speech activity detection, first run the model on an
independent validation split. To maximize positive-class F1, use the saved
probabilities with `--threshold validation-f1`. Then pass the numeric value
from the report to a separate test run.

```sh
python benchmark/evaluate.py --data validation.jsonl --predictions validation.pred.jsonl \
  --threshold validation-f1 --output validation.metrics.json
threshold=$(python -c 'import json; print(json.load(open("validation.metrics.json"))["threshold"])')
python benchmark/evaluate.py --data test.jsonl --predictions test.pred.jsonl \
  --threshold "$threshold" --output test.metrics.json
```

Selection requires every row to have `split=validation` and both hard labels
(0 and 1) to occur after masking. The scorer tests each distinct probability
using the same inclusive decision rule as a fixed threshold. If several
thresholds give the best F1, it returns the highest one. The validation report
includes `threshold_selection` so the fitted score is identifiable. Keep the
test data separate and use the same task and checkpoint for both runs.

### Inspect errors by class

For a fixed set of Choice labels, use the saved predictions to see which
commands or languages the model confuses most often.

```sh
python benchmark/evaluate.py --data "$JEV_TEST" --predictions predictions.jsonl \
  --choice-breakdown --output choice-errors.json
```

`choice_breakdown.per_class` contains the target count (`support`), predicted
count, correct count, precision, recall and F1 for every candidate. Precision
is null for a label that was never predicted. Recall is null for a label
that never occurred in the targets. A label absent from both contributes
zero F1, matching the macro average.

`choice_breakdown.confusions` lists only mistakes, grouped by target and
prediction. The most frequent pairs come first, with ties ordered by target
and then predicted label. Reordering candidates is fine. Use separate runs
for different label sets. Streaming counts include only supervised steps.
Combine with `--choice-calibration` to check confidence on the same decisions.

### Check Choice confidence against observed accuracy

Run the evaluator on a labeled split with the probabilities from the same
recordings. Set `JEV_TEST` to your test manifest. The optional report uses the
probability of the winning label.

```sh
python benchmark/evaluate.py --data "$JEV_TEST" --predictions predictions.jsonl \
  --choice-calibration --output choice-reliability.json
```

In `choice_calibration.bins`, each row gives the count, number correct, mean
winning probability and fraction correct. The ten equal-width bins include
their lower edge. The last also includes 1. An empty bin has null accuracy and
mean confidence. `top_label_ece` is the mean absolute gap between accuracy and
confidence across bins, weighted by each bin's share of decisions. A value of
0.02 means a 2-percentage-point gap under this grouping. `multiclass_brier` is
the per-recording sum of squared differences between candidate probabilities
and the one-hot reference, averaged over recordings (0 to 2, lower is better).

The report accommodates questions with different candidate sets. Interpret
pooled results in light of the number of candidates, class frequencies and
sample counts in each bin. [Four Speech Commands reliability reports and their
per-recording sources](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-Speech-Commands/blob/main/evaluation/calibration.json)

The dataset recipes do not include new full-test measurements. The internal
dialect examples include explicitly selected, archived per-record predictions.
Run inference and
evaluation to generate metrics for the checkpoint and data you select.
[Previously reported metrics](../docs/benchmarks.md) remain historical
references. Five tutorial records demonstrate the format and cannot establish
full benchmark performance.
