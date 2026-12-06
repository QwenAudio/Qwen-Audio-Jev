# Speech Commands v2 · 12-class test

Use the publisher’s dedicated test archive for ten short English commands plus
background (`silence`) and other spoken words (`unknown`). The source archive
contains all 4,890 test clips and its license. The examples guide includes the
download, SHA-256 check, manifest preparation and a single-clip CPU command.
[Prepare the official test set](../../../examples/tasks/speech_command/README.md#evaluate-the-official-test-set)

## Run the original Tiny checkpoint

Install the [native inference environment](../../../docs/huggingface.md), including
FFmpeg. From the repository root, download the measured revision of Tiny and
keep the question, question ID and order of the 12 options from the example.

```bash
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny \
  --revision 63057b786f90c0faf5a98ffaa285e05c9bb76a5d --local-dir checkpoints/jev-tiny-sc
python benchmark/run.py --data data/speech-commands-test/test.jsonl \
  --checkpoint checkpoints/jev-tiny-sc --gpus 1 --seq-length 2048 \
  --output runs/speech-commands-test/predictions.jsonl
python benchmark/evaluate.py --data data/speech-commands-test/test.jsonl \
  --predictions runs/speech-commands-test/predictions.jsonl \
  --output runs/speech-commands-test/metrics.json
```

The published run uses one CUDA GPU and bfloat16. Pass `--gpus 0` to run Tiny
in float32 on CPU. The evaluator checks that every test ID occurs exactly once
and reports top-1 accuracy and unweighted macro-F1 over all 12 classes. The
output paths must be new. The neighboring `predictions.run.json` records the
checkpoint, precision, runtime and data hash.

## Use your own labelled split

For an existing CSV with `id,audio_0,target`, place audio paths relative to the
CSV and keep the target labels equal to the candidate keys. The generic converter
also accepts optional `question` and `criteria` columns. Supply the resulting
manifest to the same inference and scoring commands.

```bash
python benchmark/prepare.py --task speech_command --csv data/speech_command/labels.csv \
  --split test --output data/speech_command/eval.jsonl
```

## Inspect the results

Listen to one recording per class or filter all predictions by the reference
label. For background and out-of-vocabulary speech, count predictions of any
of the ten named commands to measure false triggers per test clip. This score
depends on the prompt, candidate order and checkpoint. The run used the model
as released, without fitting on these clips. Pretraining overlap is unknown.
[Per-recording data and confusion matrix](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-Speech-Commands-v2-Test)
· [Listening examples](https://qwenaudio.github.io/qwen-audio-jev/speech-commands/)
· [Historical report](../../../docs/benchmarks.md)

Audio by Pete Warden and the Speech Commands contributors, distributed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[Dataset paper](https://arxiv.org/abs/1804.03209)
· [Publisher checksums](https://github.com/tensorflow/datasets/blob/252301af4a62f264bddf16491fd0bfe57db8140f/tensorflow_datasets/datasets/speech_commands/checksums.tsv)
