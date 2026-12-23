# Banking-service intent recognition / MINDS-14

MINDS-14 provides a train split only. A frozen-model probe is not an official held-out test. Create a disjoint holdout before fine-tuning.

## Acquire and prepare

Source and publisher terms: [MINDS-14](https://huggingface.co/datasets/PolyAI/minds14). Follow the publisher's
download instructions, preserve its annotations and split membership, and place
local files under `data/intent/`. No organization-specific storage or account is required.

Install `requirements/benchmark.txt`, then download and convert the public
publisher parquet directly. The resolved revision is recorded in each row:

```bash
python benchmark/prepare.py --task intent --hf --split train --output data/intent/eval.jsonl
```

Add `--limit 5` for a smoke subset. For FLEURS, `--language-configs en_us`
selects one language; omit both flags for the full fixed 20-language split.
Use `--revision` with the recorded conversion commit for a repeated download.


## Infer and evaluate

Inference defaults to [one visible GPU](../../../docs/environment.md#select-one-gpu). For Tiny on CPU, add `--gpus 0` to `benchmark/run.py`.

```bash
python benchmark/run.py --data data/intent/eval.jsonl --validate-only
python benchmark/run.py --data data/intent/eval.jsonl \
  --checkpoint "$JEV_CHECKPOINT" --output runs/intent/predictions.jsonl
python benchmark/evaluate.py --data data/intent/eval.jsonl \
  --predictions runs/intent/predictions.jsonl --output runs/intent/metrics.json
```

Predictions must match example IDs exactly. Metrics are fractions, not
percentages. Score errors are normalized by K−1. The runner stores dataset and
checkpoint provenance with each completed run; see [the workflow](../../README.md).

## Results

No measured result is included for this recipe. Run the inference and
evaluation commands above to generate metrics for your checkpoint. Previously reported
metrics in [docs/benchmarks.md](../../../docs/benchmarks.md) are separate reference
measurements. New metrics depend on the exact split, prompts and checkpoint.

See [the task tutorial](../../../examples/tasks/intent/README.md) for five data
format examples and fine-tuning commands. Keep test data out of real training.
