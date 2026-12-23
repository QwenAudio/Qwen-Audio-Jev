# Streaming rolling SNR / DNS5-derived

The bundled tutorial mixes public LibriSpeech with generated Gaussian noise. It is separate from DNS5. Use preceding-1.28-second energy bins and mask undefined windows.

## Acquire and prepare

To reproduce the bundled synthetic tutorial protocol without an external noise
dataset, generate five labelled streams from the public reference clip:

```bash
python examples/generate_snr_demo.py --output data/generated-snr
python benchmark/run.py --data data/generated-snr/samples.jsonl --validate-only
```

These generated streams are separate from the DNS5 source protocol below.

Source and publisher terms: [DNS5-derived](https://github.com/microsoft/DNS-Challenge). Follow the publisher's
download instructions, preserve its annotations and split membership, and place
local files under `data/streaming_snr/`. No organization-specific storage or account is required.

Prepare local labelled JSONL with one target and mask per 160 ms step.
The generic data schema is documented in the [training guide](../../../finetune/README.md).
For a native streaming annotation file, use fields `id`, `streaming=true`,
`step_samples=2560`, `audio`, `decision_labels` and `decision_mask`.
The audio object contains `path`, `sample_rate=16000`, `start_sample` and
`num_samples`. Relative paths resolve against the annotation directory.

```bash
python benchmark/prepare.py --task streaming_snr --native data/streaming_snr/native.jsonl \
  --split test --output data/streaming_snr/eval.jsonl
```

Record the annotation/windowing protocol with the resulting dataset. A scalar
clip label cannot substitute for aligned streaming supervision.

## Infer and evaluate

Inference defaults to [one visible GPU](../../../docs/environment.md#select-one-gpu). For Tiny on CPU, add `--gpus 0` to `benchmark/run.py`.

```bash
python benchmark/run.py --data data/streaming_snr/eval.jsonl --validate-only
python benchmark/run.py --data data/streaming_snr/eval.jsonl \
  --checkpoint "$JEV_CHECKPOINT" --output runs/streaming_snr/predictions.jsonl
python benchmark/evaluate.py --data data/streaming_snr/eval.jsonl \
  --predictions runs/streaming_snr/predictions.jsonl --output runs/streaming_snr/metrics.json
```

Predictions must match example IDs exactly. Metrics are fractions, not
percentages. Score errors are normalized by K−1. The runner stores dataset and
checkpoint provenance with each completed run; see [the workflow](../../README.md).

## Results

No measured result is included for this recipe. Run the inference and
evaluation commands above to generate metrics for your checkpoint. Previously reported
metrics in [docs/benchmarks.md](../../../docs/benchmarks.md) are separate reference
measurements. New metrics depend on the exact split, prompts and checkpoint.

See [the task tutorial](../../../examples/tasks/streaming_snr/README.md) for five data
format examples and fine-tuning commands. Keep test data out of real training.
