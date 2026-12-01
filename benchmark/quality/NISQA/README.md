# Overall perceived speech quality / NISQA

Use human MOS. For five levels, native target=MOS−1 and mapped output=MOS.

## Acquire and prepare

Source and publisher terms: [NISQA](https://github.com/gabrielmittag/NISQA). Follow the publisher's
download instructions, preserve its annotations and split membership, and place
local files under `data/quality/`. No organization-specific storage or account is required.

Prepare a CSV with `id,audio_0,target` and optional `audio_1,question,criteria`.
Use the publisher label field for target; Score targets must be converted to
native levels. Audio paths resolve against the CSV directory. Then convert it:

```bash
python benchmark/prepare.py --task quality --csv data/quality/labels.csv \
  --split test --output data/quality/eval.jsonl
```

For streaming, write aligned target/mask arrays directly in labelled JSONL;
scalar CSV cannot represent frame-aligned supervision. See the
[data schema and examples](../../../finetune/README.md).


## Infer and evaluate

```bash
python benchmark/run.py --data data/quality/eval.jsonl --validate-only
CUDA_VISIBLE_DEVICES=0 python benchmark/run.py --data data/quality/eval.jsonl \
  --checkpoint "$JEV_CHECKPOINT" --output runs/quality/predictions.jsonl
python benchmark/evaluate.py --data data/quality/eval.jsonl \
  --predictions runs/quality/predictions.jsonl --output runs/quality/metrics.json
```

Predictions must match example IDs exactly. Metrics are fractions, not
percentages. Score errors are normalized by K−1. The runner stores dataset and
checkpoint provenance with each completed run; see [the workflow](../../README.md).

## Results

No measured result is included for this recipe. Run the inference and
evaluation commands above to generate metrics for your checkpoint. Previously reported
metrics in [docs/benchmarks.md](../../../docs/benchmarks.md) are separate reference
measurements. New metrics depend on the exact split, prompts and checkpoint.

See [the task tutorial](../../../examples/tasks/quality/README.md) for five data
format examples and fine-tuning commands. Keep test data out of real training.
