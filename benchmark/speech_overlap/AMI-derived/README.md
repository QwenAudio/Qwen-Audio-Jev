# Overlapping speech detection / AMI-derived

For this derived AMI protocol, positive means at least 0.2 seconds of simultaneous words from distinct speakers.

## Acquire and prepare

Source and publisher terms: [AMI-derived](https://groups.inf.ed.ac.uk/ami/download/). Follow the publisher's
download instructions, preserve its annotations and split membership, and place
local files under `data/speech_overlap/`. No organization-specific storage or account is required.

Prepare a CSV with `id,audio_0,target` and optional `audio_1,question,criteria`.
Use the publisher label field for target; Score targets must be converted to
native levels. Audio paths resolve against the CSV directory. Then convert it:

```bash
python benchmark/prepare.py --task speech_overlap --csv data/speech_overlap/labels.csv \
  --split test --output data/speech_overlap/eval.jsonl
```

For streaming, write aligned target/mask arrays directly in labelled JSONL;
scalar CSV cannot represent frame-aligned supervision. See the
[data schema and examples](../../../finetune/README.md).


## Infer and evaluate

Inference defaults to [one visible GPU](../../../docs/environment.md#select-one-gpu). For Tiny on CPU, add `--gpus 0` to `benchmark/run.py`.

```bash
python benchmark/run.py --data data/speech_overlap/eval.jsonl --validate-only
python benchmark/run.py --data data/speech_overlap/eval.jsonl \
  --checkpoint "$JEV_CHECKPOINT" --output runs/speech_overlap/predictions.jsonl
python benchmark/evaluate.py --data data/speech_overlap/eval.jsonl \
  --predictions runs/speech_overlap/predictions.jsonl --output runs/speech_overlap/metrics.json
```

Predictions must match example IDs exactly. Metrics are fractions, not
percentages. Score errors are normalized by K−1. The runner stores dataset and
checkpoint provenance with each completed run; see [the workflow](../../README.md).

## Results

No measured result is included for this recipe. Run the inference and
evaluation commands above to generate metrics for your checkpoint. Previously reported
metrics in [docs/benchmarks.md](../../../docs/benchmarks.md) are separate reference
measurements. New metrics depend on the exact split, prompts and checkpoint.

See [the task tutorial](../../../examples/tasks/speech_overlap/README.md) for five data
format examples and fine-tuning commands. Keep test data out of real training.
