# Spoken command classification

The five bundled recordings are background-noise examples from the test set's
`_silence_` directory. Use them to check whether a recording without speech
triggers a command. To hear actual command words as well, [listen to one clip
per class](https://qwenaudio.github.io/qwen-audio-jev/speech-commands/) or run the
[complete 12-class test below](#evaluate-the-official-test-set).
To classify a recording locally with the fine-tuned model, see the
[Speech Commands specialist on ONNX CPU](../../../docs/tiny-onnx.md#classify-a-spoken-command-with-the-specialist).

## Audio setup

All five examples use public-source audio with per-file attribution and terms
in [audio_sources.json](audio_sources.json).

| Sample | Audio | Target preview |
| --- | --- | --- |
| 1 | [audio_0](../../audios/tasks/ac8865c1b69f5b703eccd3bf.wav) | `silence` |
| 2 | [audio_0](../../audios/tasks/f2f5c999044397ddaaa8d48d.wav) | `silence` |
| 3 | [audio_0](../../audios/tasks/ecca9429480c1053c7016593.wav) | `silence` |
| 4 | [audio_0](../../audios/tasks/ddfd08890c40c50195f9ea84.wav) | `silence` |
| 5 | [audio_0](../../audios/tasks/f761cdd5d82712d899ae8666.wav) | `silence` |

The complete inputs and targets are in [samples.jsonl](samples.jsonl).
[demo.json](demo.json) contains the first standalone inference request. Each
record includes public dataset identity, source ID, attribution and terms.

## Run a demo

```bash
python examples/task_demo.py --task speech_command --sample 1 --print-request
python examples/task_demo.py --task speech_command --sample 1 --validate-only
python examples/task_demo.py --task speech_command --sample 1 --checkpoint "$JEV_CHECKPOINT"
```

Select `--sample 2`, `3`, `4` or `5` for another record. Use `--audio`,
`--question` and `--criteria` to supply your own inputs. Streaming requires a
streaming-trained Tiny checkpoint with its matching tokenizer. Validation checks
the request and local paths; it does not run model inference.

## Evaluate the official test set

The dedicated Speech Commands v0.02 test archive contains 4,890 recordings.
The ten command words account for 4,074. Another 408 contain background noise
(`silence`) and 408 contain words outside the target vocabulary (`unknown`).
The publisher also distributes a larger corpus with a `testing_list.txt`
that defines a different population. Use the dedicated archive for this
evaluation. [Dataset and split description](https://www.tensorflow.org/datasets/catalog/speech_commands)

Run these commands from the SDK repository root. Preparation checks the official
SHA-256, keeps the original WAV files and license, and writes one row per clip
using the question, ID and candidate order in [demo.json](demo.json).

```bash
curl -fL --retry 3 -o speech_commands_test_set_v0.02.tar.gz \
  https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_test_set_v0.02.tar.gz
python benchmark/prepare_speech_commands.py \
  --archive speech_commands_test_set_v0.02.tar.gz --output-dir data/speech-commands-test
python benchmark/run.py --data data/speech-commands-test/test.jsonl --validate-only
```

For one spoken example, pass a `yes` clip from that archive to the same request.
Set `JEV_CHECKPOINT` to the local Tiny checkpoint directory.

```bash
python examples/task_demo.py --task speech_command --sample 1 --backend hf --gpus 0 \
  --audio data/speech-commands-test/audio/yes/022cd682_nohash_0.wav --checkpoint "$JEV_CHECKPOINT"
```

For the full test, follow the [checkpoint, inference and scoring commands](../../../benchmark/speech_command/SpeechCommands-v2/README.md).
The [per-clip results](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-Speech-Commands-v2-Test)
include playable audio, reference labels, predictions and scores for all 12 candidates.

## Prepare data and fine-tune

[Train the twelve-class speech command head with FunASR](../../../finetune/speech_commands.md) using disjoint training and validation speakers, then evaluate on the official test archive.

Read the [data format guide](../../../finetune/README.md). Choice targets are
exact candidate keys, Noul targets are probabilities in 0–1, and Score targets
are continuous native levels in 0..K−1. Streaming targets/masks align to 160 ms steps.

Training uses [one visible GPU](../../../docs/environment.md#select-one-gpu). Validation runs without a GPU.

```bash
python finetune/train.py --data examples/tasks/speech_command/samples.jsonl --allow-eval-examples --validate-only
python finetune/train.py \
  --data examples/tasks/speech_command/samples.jsonl --allow-eval-examples \
  --checkpoint "$JEV_CHECKPOINT" --output runs/speech_command-sft --trainable heads
```

The explicit evaluation-example flag is only for a throwaway format smoke test.
Use your own disjoint training data for real adaptation and untouched test data
for evaluation. Five tutorial records cannot establish training quality.
