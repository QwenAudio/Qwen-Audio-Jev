# Fine-tune Jev-Tiny for English speech commands with FunASR

English · [简体中文](speech_commands_zh.md)

A command detector needs to recognize words like *yes* and *stop* and also to
handle other speech and background sound. This recipe trains the Choice head
for ten named commands plus `unknown` and `silence`. It preserves the SDK
example's question, question ID and candidate order through training and
evaluation. [Compare on your own recording](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev?demo=command-unknown)
· [Download the trained checkpoint and per-clip predictions](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-Speech-Commands)

## Prepare the data

From the root of this Jev checkout, run the following in Bash. Use a fresh
output directory. Preparation requires Python 3.10 or later and verifies both
archives against the publisher's SHA-256 values before writing the manifests.

```bash
export JEV_SOURCE="$PWD"
export WORK="$PWD/runs/speech-commands"
mkdir -p "$WORK"
for archive in speech_commands_v0.02.tar.gz speech_commands_test_set_v0.02.tar.gz; do
  curl -fL --retry 3 -o "$WORK/$archive" \
    "https://storage.googleapis.com/download.tensorflow.org/data/$archive"
done
python finetune/prepare_speech_commands.py \
  --archive "$WORK/speech_commands_v0.02.tar.gz" \
  --test-archive "$WORK/speech_commands_test_set_v0.02.tar.gz" \
  --output-dir "$WORK/subset"
python benchmark/prepare_speech_commands.py \
  --archive "$WORK/speech_commands_test_set_v0.02.tar.gz" --output-dir "$WORK/test"
```

The default seed of 42 selects 64 training examples and 16 validation examples
per class. The 768 training rows contain 538 speakers and all 25 out-of-vocabulary
words. The 192 validation rows contain 105 other speakers. Speech examples
retain their original WAV bytes. The preparer uses the official split lists,
excludes test speakers, and checks waveform hashes after padding to one second
to catch duplicates with different headers or durations. The companion test
archive supplies the final 4,890 evaluation recordings. Audio by Pete Warden
and the Speech Commands contributors is distributed under CC BY 4.0.
[Dataset paper](https://arxiv.org/abs/1804.03209) · [Dataset catalog](https://www.tensorflow.org/datasets/catalog/speech_commands)

The 64 training and 16 validation `silence` examples are generated from
separate seeds using white noise, filtered noise and hum. The test set uses
real recorded background sound. The generated `subset/protocol.json` records
the source hashes, exact train/validation manifest hashes, counts and unknown
word coverage. Both manifests carry the provenance for each recording.

## Train and select an epoch

Use Linux, FFmpeg, matching CUDA builds of PyTorch and TorchAudio, and one GPU
with native BF16 support. Keep the variables from the previous block in the
same shell. Clone FunASR into a new directory under `WORK` and install the
training dependencies. [FunASR setup](https://github.com/modelscope/FunASR/blob/02926a2e583ceecc75a049c6f75085b64be87da9/examples/qwen_audio_jev/finetune/README.md)

For training, use [one visible GPU](../docs/environment.md#select-one-gpu) and keep the allocation from your scheduler.

```bash
git clone https://github.com/modelscope/FunASR.git "$WORK/FunASR"
git -C "$WORK/FunASR" checkout --detach 02926a2e583ceecc75a049c6f75085b64be87da9
export RECIPE="$WORK/FunASR/examples/qwen_audio_jev/finetune"
python -m pip install -e "$WORK/FunASR[train]" -r "$JEV_SOURCE/requirements/hf.txt" openai-whisper
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny \
  --revision 63057b786f90c0faf5a98ffaa285e05c9bb76a5d --local-dir "$WORK/original"
export PYTHONPATH="$JEV_SOURCE/src${PYTHONPATH:+:$PYTHONPATH}"
inputs=(--jev-source "$JEV_SOURCE" --checkpoint "$WORK/original" --seq-length 2048
        --train "$WORK/subset/train.jsonl" --validation "$WORK/subset/validation.jsonl")
python "$RECIPE/train.py" "${inputs[@]}" --check-inputs
python "$RECIPE/train.py" "${inputs[@]}" --output "$WORK/train" \
  --trainable heads --epochs 3 --learning-rate 0.0001 --seed 42
python "$RECIPE/export.py" --run "$WORK/train" --weights model.pt.best --jev-source "$JEV_SOURCE" \
  --decision-head --output "$WORK/choice-head"
```

FunASR trains only the active Choice head and saves the checkpoint with the
lowest validation loss as `model.pt.best`. Training uses an effective batch
size of one. To continue an interrupted run, repeat the training command with
`--resume`, keeping the same input files, settings and output directory.
The export writes `decision-head.json` and `choice.safetensors`. SDK 0.3.0 or later can run this head on the original Tiny checkpoint. The full HF export is also available. [Choose an export and run one recording](README.md#export-your-funasr-checkpoint)

## Compare both checkpoints

```bash
for version in original tuned; do
  head=()
  if [ "$version" = tuned ]; then
    head=(--decision-head "$WORK/choice-head/decision-head.json")
  fi
  python benchmark/run.py --data "$WORK/test/test.jsonl" \
    --checkpoint "$WORK/original" "${head[@]}" --gpus 1 --seq-length 2048 \
    --output "$WORK/results/$version.jsonl"
  python benchmark/evaluate.py --data "$WORK/test/test.jsonl" \
    --predictions "$WORK/results/$version.jsonl" \
    --output "$WORK/results/$version-metrics.json"
done
```

Compare the two predictions for each test ID. Report accuracy for the ten named
words, and count how often each model predicts a named word for background or
other speech. The original Tiny predicted a command for 265/408 background
recordings and 389/408 out-of-vocabulary recordings with this prompt. Accuracy
here counts all 4,890 official paths, including repeated WAVs. Errors per
one-second test clip are distinct from false activations per hour on a continuous
stream. Overlap with the original model's pretraining data is unknown.
[Original test results and audio](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-Speech-Commands-v2-Test)
· [Fine-tuned results](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-Speech-Commands#evaluation)

Of the 4,074 named commands, 28 previously missed recordings became correct and 25 previously correct recordings became errors. Listen to each of these [25 regressions](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-Speech-Commands-v2-Test/viewer/decision_changes/regressed) or to any of the [390 corrections across all twelve classes](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-Speech-Commands-v2-Test/viewer/decision_changes/corrected) with both sets of probabilities.

## Check the paired results without downloading weights

Python’s standard library can count the paired outcomes from the released CSV. The 4,890 paths comprise 390 corrections, 25 regressions, 4,021 correct predictions shared by both models and 454 errors shared by both.

```python
from collections import Counter
import csv
from io import StringIO
from urllib.request import urlopen

url = "https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-Speech-Commands/resolve/9afcace609c64bcd7645d468a9a5494e0ff7ccbb/evaluation/by-clip.csv"
with urlopen(url) as response:
    rows = list(csv.DictReader(StringIO(response.read().decode("utf-8"))))

print(len(rows))
print(Counter(row["paired_result"] for row in rows))
```
