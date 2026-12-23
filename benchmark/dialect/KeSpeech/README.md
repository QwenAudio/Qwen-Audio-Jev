# Chinese dialect classification / KeSpeech

KeSpeech uses nine Mandarin/subdialect classes. The bundled two-variety FLEURS demo has a different label set.

## Acquire and prepare

Source and publisher terms: [KeSpeech](https://github.com/tzyll/KeSpeech). Follow the publisher's
download instructions, preserve its annotations and split membership, and place
local files under `data/dialect/`. No organization-specific storage or account is required.

Prepare a CSV with `id,audio_0,target` and optional `audio_1,question,criteria`.
Use the publisher label field for target; Score targets must be converted to
native levels. Audio paths resolve against the CSV directory. Then convert it:

```bash
python benchmark/prepare.py --task dialect --csv data/dialect/labels.csv \
  --split test --output data/dialect/eval.jsonl
```

For streaming, write aligned target/mask arrays directly in labelled JSONL;
scalar CSV cannot represent frame-aligned supervision. See the
[data schema and examples](../../../finetune/README.md).

For the documented local KeSpeech flat manifest, use the dedicated adapter:

```bash
python benchmark/dialect/KeSpeech/prepare.py --input data/kespeech/test.jsonl --output data/dialect/eval.jsonl
```

Its input fields are `id,audio,reference,speaker,duration,audio_sha256`.


## Infer and evaluate

Inference defaults to [one visible GPU](../../../docs/environment.md#select-one-gpu). For Tiny on CPU, add `--gpus 0` to `benchmark/run.py`.

```bash
python benchmark/run.py --data data/dialect/eval.jsonl --validate-only
python benchmark/run.py --data data/dialect/eval.jsonl \
  --checkpoint "$JEV_CHECKPOINT" --output runs/dialect/predictions.jsonl
python benchmark/evaluate.py --data data/dialect/eval.jsonl \
  --predictions runs/dialect/predictions.jsonl --output runs/dialect/metrics.json
```

Predictions must match example IDs exactly. Metrics are fractions, not
percentages. Score errors are normalized by K−1. The runner stores dataset and
checkpoint provenance with each completed run; see [the workflow](../../README.md).

## Results

No measured result is included for this recipe. Run the inference and
evaluation commands above to generate metrics for your checkpoint. Previously reported
metrics in [docs/benchmarks.md](../../../docs/benchmarks.md) are separate reference
measurements. New metrics depend on the exact split, prompts and checkpoint.

See [the task tutorial](../../../examples/tasks/dialect/README.md) for five data
format examples and fine-tuning commands. Keep test data out of real training.
