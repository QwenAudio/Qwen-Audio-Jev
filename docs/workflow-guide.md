# Task workflow

Start with `examples/tasks/catalog.json`: keys are application task IDs, while
`request.task` selects Choice, Noul or Score. Each entry's `samples` points to
five labelled records and an explicit audio availability status. Most clips are
bundled; intelligibility requires verified publisher import. Do not invent an
audio path or ground-truth label.

1. Read `examples/tasks/<task>/README.md` and `samples.jsonl`. Inspect its real
   question, candidate order, target scale, audio roles, public source identity and split.
2. Run `python examples/task_demo.py --task <task> --print-request`, then
   `--validate-only`. This does not require model weights or a GPU.
3. With a complete matching HF checkpoint, run the same task without validation.
   Read `answers.<question_id>`; streaming decisions are in `steps[].response`.
4. For evaluation choose `benchmark/<task>/<benchmark>/README.md`. Acquire data,
   convert the entire selected split, infer, and score exact matching IDs. Keep
   source revision, split, prompts, checkpoint and metric units with the result.
5. For your own data, [choose a training entry point](../finetune/README.md#choose-a-training-entry-point)
   and build separate train, validation and test manifests. Start with head-only
   training. If you use FunASR, export the selected checkpoint to an HF directory.
   Evaluate the original and trained HF directories on the same untouched test data.

Choice is constrained audio understanding with user-supplied alternatives; this
model does not produce free-form transcriptions. Noul is the probability of the
question's proposition, not always P(genuine) or P(different). Score labels are
zero-based continuous native levels, separate from mapped human units.
Tiny streams require the matching streaming token and 160 ms label alignment.

Do not call a request validation an inference, a five-row sample a full benchmark,
or historical numbers the result of a new recipe. Respect NOT_RUN and demo/test
provenance. Do not use test-derived examples for real fine-tuning. Never copy
access keys into code, manifests or runtime configs.
