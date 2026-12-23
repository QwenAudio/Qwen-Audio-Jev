# Streaming speech activity / AMI-streaming

Create aligned 160 ms targets from public AMI manual word intervals. This derived protocol is separate from the historical AISHELL-4 result.

## Acquire and prepare

Source and publisher terms: [AMI-streaming](https://groups.inf.ed.ac.uk/ami/download/). Follow the publisher's
download instructions, preserve its annotations and split membership, and place
local files under `data/streaming_vad/`. No organization-specific storage or account is required.

Prepare local labelled JSONL with one target and mask per 160 ms step.
The generic data schema is documented in the [training guide](../../../finetune/README.md).
For a native streaming annotation file, use fields `id`, `streaming=true`,
`step_samples=2560`, `audio`, `decision_labels` and `decision_mask`.
The audio object contains `path`, `sample_rate=16000`, `start_sample` and
`num_samples`. Relative paths resolve against the annotation directory.

```bash
python benchmark/prepare.py --task streaming_vad --native data/streaming_vad/native.jsonl \
  --split test --output data/streaming_vad/eval.jsonl
```

Record the annotation/windowing protocol with the resulting dataset. A scalar
clip label cannot substitute for aligned streaming supervision.

## Infer and evaluate

Inference defaults to [one visible GPU](../../../docs/environment.md#select-one-gpu). For Tiny on CPU, add `--gpus 0` to `benchmark/run.py`.

```bash
python benchmark/run.py --data data/streaming_vad/eval.jsonl --validate-only
python benchmark/run.py --data data/streaming_vad/eval.jsonl \
  --checkpoint "$JEV_CHECKPOINT" --output runs/streaming_vad/predictions.jsonl
python benchmark/evaluate.py --data data/streaming_vad/eval.jsonl \
  --predictions runs/streaming_vad/predictions.jsonl --output runs/streaming_vad/metrics.json
```

Predictions must match example IDs exactly. Metrics are fractions, not
percentages. Score errors are normalized by K−1. The runner stores dataset and
checkpoint provenance with each completed run; see [the workflow](../../README.md).

## Results

No measured result is included for this recipe. Run the inference and
evaluation commands above to generate metrics for your checkpoint. Previously reported
metrics in [docs/benchmarks.md](../../../docs/benchmarks.md) are separate reference
measurements. New metrics depend on the exact split, prompts and checkpoint.

See [the task tutorial](../../../examples/tasks/streaming_vad/README.md) for five data
format examples and fine-tuning commands. Keep test data out of real training.
