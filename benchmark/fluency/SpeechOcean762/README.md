# Speech fluency / SpeechOcean762

Use the fluency dimension and continuous human ratings. For ten native levels, target=9*original_0_to_10/10.

## Acquire and prepare

Source and publisher terms: [SpeechOcean762](https://github.com/jimbozhang/speechocean762). Follow the publisher's
download instructions, preserve its annotations and split membership, and place
local files under `data/fluency/`. No organization-specific storage or account is required.

Install `requirements/benchmark.txt`, then download and convert the public
publisher parquet directly. The resolved revision is recorded in each row:

```bash
python benchmark/prepare.py --task fluency --hf --split test --output data/fluency/eval.jsonl
```

Add `--limit 5` for a smoke subset. For FLEURS, `--language-configs en_us`
selects one language; omit both flags for the full fixed 20-language split.
Use `--revision` with the recorded conversion commit for a repeated download.


## Infer and evaluate

Inference defaults to [one visible GPU](../../../docs/environment.md#select-one-gpu). For Tiny on CPU, add `--gpus 0` to `benchmark/run.py`.

```bash
python benchmark/run.py --data data/fluency/eval.jsonl --validate-only
python benchmark/run.py --data data/fluency/eval.jsonl \
  --checkpoint "$JEV_CHECKPOINT" --output runs/fluency/predictions.jsonl
python benchmark/evaluate.py --data data/fluency/eval.jsonl \
  --predictions runs/fluency/predictions.jsonl --output runs/fluency/metrics.json
```

Predictions must match example IDs exactly. Metrics are fractions, not
percentages. Score errors are normalized by K−1. The runner stores dataset and
checkpoint provenance with each completed run; see [the workflow](../../README.md).

## Results

No measured result is included for this recipe. Run the inference and
evaluation commands above to generate metrics for your checkpoint. Previously reported
metrics in [docs/benchmarks.md](../../../docs/benchmarks.md) are separate reference
measurements. New metrics depend on the exact split, prompts and checkpoint.

See [the task tutorial](../../../examples/tasks/fluency/README.md) for five data
format examples and fine-tuning commands. Keep test data out of real training.
