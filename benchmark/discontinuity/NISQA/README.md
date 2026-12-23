# Speech quality with respect to discontinuities / NISQA

Use the human discontinuity quality dimension; higher means fewer problems.

## Acquire and prepare

Source and publisher terms: [NISQA](https://github.com/gabrielmittag/NISQA). Follow the publisher's
download instructions, preserve its annotations and split membership, and place
local files under `data/discontinuity/`. No organization-specific storage or account is required.

Prepare a CSV with `id,audio_0,target` and optional `audio_1,question,criteria`.
Use the publisher label field for target; Score targets must be converted to
native levels. Audio paths resolve against the CSV directory. Then convert it:

```bash
python benchmark/prepare.py --task discontinuity --csv data/discontinuity/labels.csv \
  --split test --output data/discontinuity/eval.jsonl
```

For streaming, write aligned target/mask arrays directly in labelled JSONL;
scalar CSV cannot represent frame-aligned supervision. See the
[data schema and examples](../../../finetune/README.md).


## Infer and evaluate

Inference defaults to [one visible GPU](../../../docs/environment.md#select-one-gpu). For Tiny on CPU, add `--gpus 0` to `benchmark/run.py`.

```bash
python benchmark/run.py --data data/discontinuity/eval.jsonl --validate-only
python benchmark/run.py --data data/discontinuity/eval.jsonl \
  --checkpoint "$JEV_CHECKPOINT" --output runs/discontinuity/predictions.jsonl
python benchmark/evaluate.py --data data/discontinuity/eval.jsonl \
  --predictions runs/discontinuity/predictions.jsonl --output runs/discontinuity/metrics.json
```

Predictions must match example IDs exactly. Metrics are fractions, not
percentages. Score errors are normalized by K−1. The runner stores dataset and
checkpoint provenance with each completed run; see [the workflow](../../README.md).

## Results

No measured result is included for this recipe. Run the inference and
evaluation commands above to generate metrics for your checkpoint. Previously reported
metrics in [docs/benchmarks.md](../../../docs/benchmarks.md) are separate reference
measurements. New metrics depend on the exact split, prompts and checkpoint.

See [the task tutorial](../../../examples/tasks/discontinuity/README.md) for five data
format examples and fine-tuning commands. Keep test data out of real training.
