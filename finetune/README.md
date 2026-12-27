# Prepare your data and fine-tune

To try data preparation without a model or your own recordings, start with the
[speaker split notebook](speaker_splits.ipynb) · [Open in Colab](https://colab.research.google.com/github/QwenAudio/Qwen-Audio-Jev/blob/main/finetune/speaker_splits.ipynb).
Use a CPU runtime to create two FunASR manifests and their audio. The notebook
needs no training environment. [中文指南](check-splits.md#中文指南)

Start with `examples/tasks/<task>/README.md`. Each task provides five real audio
examples, inference commands and a labelled `samples.jsonl`. Inspect these
examples, then prepare your own data in the same format. Run commands from the
repository root. Follow the root README to install the HF environment and
FFmpeg. Start with Tiny and `--trainable heads` to check the workflow.

The [ESC-10 notebook](esc10.ipynb) runs a complete FunASR experiment on one native BF16 CUDA GPU, from preparing environmental recordings to evaluating the original and exported checkpoints.

The [Speech Commands recipe](speech_commands.md) adapts the Choice head for ten English words, background sound and other speech. It compares both checkpoints on all 4,890 official test recordings.

The [CREMA-D listener-vote recipe](crema_d.md) trains the Noul head on fractions from real audio-only ratings and holds out entire actors.

After exporting a portable Tiny decision head, you can [compare it with the original head from Node.js or a browser](../examples/hosted-head/README.md). The hosted example returns both predictions and the head weight checksum.

## Check the split before training

Different clip IDs can share an original recording. After preparing the manifests,
[check for overlapping recordings and groups](check-splits.md) before selecting a
checkpoint. This offline check needs only Python and the local files. The ESC-10
example shows how a random split can share eight source recordings even when
all clip IDs and samples differ. If you have only a training pool,
[create a validation set by source](check-splits.md#hold-out-whole-recordings).
For Choice tasks you can keep all classes in both sets. [中文指南](check-splits.md#中文指南)

## Choose a training entry point

Both trainers accept the labelled JSONL format below and use Jev's processor, decision heads and supervised loss.

| Entry point | Data and checkpoints |
| --- | --- |
| [Jev's single-GPU trainer](train.py) | Pass the training manifest with `--data`. The run writes a complete HF model directory and `TRAINING_COMPLETE.json` when training finishes. |
| [FunASR recipe](https://github.com/modelscope/FunASR/blob/29096a3ed28277d1b3f98a3cb74abe18c219f957/examples/qwen_audio_jev/finetune/README.md) · [中文版](https://github.com/modelscope/FunASR/blob/29096a3ed28277d1b3f98a3cb74abe18c219f957/examples/qwen_audio_jev/finetune/README_zh.md) | Pass separate `--train` and `--validation` manifests. FunASR saves and validates each epoch, can resume from the last completed epoch and can export the best checkpoint as an HF directory or a single trained head. |

For Hugging Face datasets with audio embedded in Parquet shards, use `prepare_parquet.py` to create Jev training and validation manifests. It preserves the encoded recordings and maps `ClassLabel` indices to candidate names. The [downloadable MINDS-14 banking-intent head](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-MInDS14-en-US) was trained on US English and evaluated on US, British and Australian English recordings. [Import a Hugging Face Audio dataset](https://github.com/modelscope/FunASR/blob/29096a3ed28277d1b3f98a3cb74abe18c219f957/examples/qwen_audio_jev/finetune/README.md#import-a-hugging-face-audio-dataset) · [中文步骤](https://github.com/modelscope/FunASR/blob/29096a3ed28277d1b3f98a3cb74abe18c219f957/examples/qwen_audio_jev/finetune/README_zh.md#导入-hugging-face-audio-数据集)

To fine-tune on a CPU, set `export JEV_TRAIN_DEVICE=cpu` in the FunASR walkthrough above. This selects `--device cpu --trainable heads` for Tiny and trains in float32. GPU training remains the default. [Open the CPU fine-tuning notebook in Colab](https://colab.research.google.com/github/QwenAudio/Qwen-Audio-Jev/blob/main/finetune/speech_commands_cpu.ipynb) or [run it locally in Jupyter](speech_commands_cpu.ipynb). The [Speech Commands CPU tutorial](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-Speech-Commands-CPU-Tutorial) uses 48 training, 12 validation and 36 held-out recordings from separate speakers to fit a yes/no/other classifier.

Score the original HF checkpoint and the trained HF directory against the same held-out test manifest. [Compare Tiny checkpoints on a CPU](../benchmark/README.md#compare-tiny-checkpoints-on-a-cpu) · [Jev benchmark](../benchmark/README.md) · [Using your own data with FunASR](https://github.com/modelscope/FunASR/blob/1ef6fd11ac06775a08a496c486dc33de42716ad5/examples/qwen_audio_jev/finetune/task-guide.md)

If you exported only a portable head ZIP, [compare it with the original Tiny on a labelled split](../examples/decision_heads/README.md#check-a-labelled-split). The [Chinese walkthrough](../examples/decision_heads/README.zh-CN.md) uses the same five recordings to show how average error can decrease even as individual predictions get worse.

## Use Fun-ASR-Nano recordings for language identification

If your recordings are already indexed in `wav.scp`, the FunASR recipe joins each audio path to a decision label by utterance ID. The Nano tutorial uses its original English and Chinese recordings. A one-epoch Tiny run trained on 20 clips and validated on 10. Both the original and fitted heads classified all 10 correctly. Some speakers occur in both splits. [Run the Nano tutorial](https://github.com/modelscope/FunASR/blob/1ef6fd11ac06775a08a496c486dc33de42716ad5/examples/qwen_audio_jev/finetune/README.md#use-existing-fun-asr-nano-recordings) · [中文教程](https://github.com/modelscope/FunASR/blob/1ef6fd11ac06775a08a496c486dc33de42716ad5/examples/qwen_audio_jev/finetune/README_zh.md#复用-fun-asr-nano-的录音索引)

To classify a new recording on CPU, complete the tutorial and its lightweight export, then use the same `RECIPE`, `WORK`, `JEV_SOURCE` and `JEV_CHECKPOINT` paths. Install the SDK 0.3.0 or later with the HF runtime and put FFmpeg on your path. The command below adds one audio path to the training template. It preserves the question, its ID (`language`), candidate order and descriptions. The SDK expands a string list to labels with matching text descriptions, so keep the template’s explicit `null` values for this classifier. [Install the SDK](../docs/dependencies.md#install-from-a-wheel) · [Training request](https://github.com/modelscope/FunASR/blob/1ef6fd11ac06775a08a496c486dc33de42716ad5/examples/qwen_audio_jev/finetune/nano_language/request.json)

```bash
AUDIO="$JEV_SOURCE/examples/audios/noul-reference.wav"  # Or set this to your own recording.
python - "$RECIPE/nano_language/request.json" "$AUDIO" "$WORK/new-language-request.json" <<'PYTHON'
import json
import sys
from pathlib import Path

template, audio, output = map(Path, sys.argv[1:])
request = json.loads(template.read_text(encoding="utf-8"))
request["audio"] = [str(audio.expanduser().resolve(strict=True))]
output.write_text(json.dumps(request, ensure_ascii=False), encoding="utf-8")
PYTHON
qwen-audio-jev --gpus 0 --checkpoint "$JEV_CHECKPOINT" \
  --decision-head "$WORK/compact/decision-head.json" --input "$WORK/new-language-request.json"
```

The bundled LibriSpeech clip comes from a different speaker and is outside both Nano splits. With the one-epoch head, the two-thread CPU run returned `English` at 0.99387 and `Chinese` at 0.00613 under `answers.language`. [Recording credits](../examples/AUDIO_ATTRIBUTION.md)

## Export your FunASR checkpoint

Choose the output for the validation-selected `model.pt.best`. Set `RUN` to the completed training directory, `RECIPE` to `examples/qwen_audio_jev/finetune` in your FunASR checkout, and `JEV_SOURCE` to the Jev SDK source checkout. Both commands below are supported in FunASR commit `1ef6fd11ac06`. [FunASR export guide](https://github.com/modelscope/FunASR/blob/1ef6fd11ac06775a08a496c486dc33de42716ad5/examples/qwen_audio_jev/finetune/README.md#export-one-lightweight-decision-head)

**A lightweight head** works for `--trainable heads` with a single active Choice, Noul or Score task and an original HF base with a verified export receipt. Run the export on the original training base. For inference, set `JEV_CHECKPOINT` to a local copy of that exact base. For Tiny on CPU, use SDK 0.3.0 or later and set `REQUEST` to a request JSON with the trained question, ID and criteria order. [Install the SDK](../docs/dependencies.md#install-from-a-wheel)

```bash
python "$RECIPE/export.py" --run "$RUN" --weights model.pt.best --jev-source "$JEV_SOURCE" \
  --decision-head --output "$RUN/compact"
qwen-audio-jev --gpus 0 --checkpoint "$JEV_CHECKPOINT" \
  --decision-head "$RUN/compact/decision-head.json" --input "$REQUEST"
```

Share `decision-head.json` and its sibling safetensors file together. New eligible runs record `base_receipt_sha256` in `config.yaml`. For an older run with a training fingerprint, supply `--base-receipt-sha256` from the independently recorded original training revision. The exporter verifies the saved fingerprint, actual base files and inactive heads.

**A full HF directory** includes the backbone and all decision layers. Choose this for mixed tasks, adaptor or full-model training, or bases without `HF_EXPORT_COMPLETE.json`. Pass the new directory as `--checkpoint` for inference.

```bash
python "$RECIPE/export.py" --run "$RUN" --weights model.pt.best --jev-source "$JEV_SOURCE" \
  --output "$RUN/hf-export"
```

## Calibrate a supervised checkpoint

For the ms-swift decision trainer, use the [Jev-Tiny supervised fine-tuning and optional RLCD recipe](ms_swift/README.md) on CPU or [one BF16 GPU](ms_swift/README.md#run-on-one-gpu).

The optional RLCD stage uses the trained decision head and the same labelled audio
manifests as SFT. Each question takes one model forward. From its valid outputs
the trainer draws 32 actions, with 5% uniform exploration, and uses a leave-one-out
baseline for the policy-gradient update. Choice and Noul optimize the Brier
discrepancy. Score also includes 0.25 times the normalized ranked probability
score, which takes the order of the rating levels into account. [Jev report, section 3.2](https://arxiv.org/html/2610.21614v1#S3.SS2)

Use the SDK functions `rlcd_loss(logits, request, target, mask)` for training and
`calibration_loss(logits, request, target, mask)` for validation. The sampled
training loss can be negative. Select checkpoints by the deterministic validation
discrepancy, then compare calibration and task accuracy on an untouched test set.
Both objectives ignore masked windows and unused output logits. For soft Noul
labels, the target is a two-outcome distribution. Fractional Score labels allocate
mass to adjacent levels as in supervised training. For these soft targets the
discrepancy measures distance from that target distribution.

## One example per JSONL line

Training, evaluation and demos share the same labelled JSONL format. `request`
contains inference inputs; `target` is stored separately and never included in
the model question. Relative audio paths resolve against the JSONL directory.

With the SDK from this checkout, every JSON object must have unique field
names. If validation reports `train.jsonl:3: Duplicate JSON key 'target'`,
check line 3 against the original annotation and fix the exporter. A normal
JSON viewer may show only the last value. Check the raw text before editing.
The same rule applies to `split` and nested option names in `request.criteria`.

```json
{"id":"language-0001","task_id":"language","split":"train","request":{"task":"choice","question_id":"language","question":"Which language is spoken in audio_0?","criteria":{"English":null,"Mandarin Chinese":null,"Japanese":null},"audio":["audio/0001.wav"]},"target":"English","provenance":{"source":"my-labelled-data","speaker_id":"speaker-001"}}
```

| Field | How to prepare it |
| --- | --- |
| `id` | A unique, nonempty string. Predictions must match these IDs exactly. |
| `task_id` | An application task such as `language` or `emotion`. |
| `split` | `train`, `validation`, `test` or `demo`. Preserve the actual data split. |
| `request.task` | The model output head: `choice`, `noul` or `score`. |
| `request.question` | The question, including reference text, time window or proposition when needed. |
| `request.criteria` | The answer options, true/false descriptions, or rating levels ordered from low to high. |
| `request.audio` | One or two local audio paths, in the order used by the question. |
| `target` | A human annotation or other documented supervision value. |
| `provenance` | Source IDs, original split, speaker/recording groups, annotation source and license. |

Each offline request has one supervised decision, including a request with two
recordings. Omit `supervision_mask` or use `[1]` to include that decision. Streaming rows can mask individual steps.

Use separate `train.jsonl`, `validation.jsonl` and `test.jsonl` files. Split by
speaker, session or original recording as appropriate. Keep excerpts, augmented
versions and related questions from the same source together. Reserve the test
set for final evaluation.

## Labels for the three heads

**Choice:** Supply 2–64 options as an object, a list of names or an ordered list
of `name` and `description` records. The target is the exact option key.
Keep candidate order the same during preparation and inference. The model
selects an answer from the candidates supplied with each question.

```json
{"id":"scene-1","task_id":"scene","split":"train","request":{"task":"choice","question":"Which acoustic scene best describes audio_0?","criteria":{"park":"An outdoor park","bus":"Inside a bus","cafe":"Inside a cafe"},"audio":["audio/scene.wav"]},"target":"park"}
```

For Arrow-based training, [export per-row options](#keep-each-rows-choices-in-arrow) before loading the dataset.

**Noul:** the target is a probability in 0–1 that the proposition in the question
is true. Hard labels use `0` or `1`. For a synthetic-speech question, `1` means
synthetic. For speaker verification, supply two clips and use `1` for the same
speaker.

```json
{"id":"speaker-pair-1","task_id":"speaker_verification","split":"train","request":{"task":"noul","question":"Are audio_0 and audio_1 spoken by the same person?","criteria":{"true":"Same speaker.","false":"Different speakers."},"audio":["audio/reference.wav","audio/comparison.wav"],"audio_roles":["reference","comparison"]},"target":1}
```

**Score:** with K ordered levels, the native target is a continuous value in
`0..K-1`. Training preserves fractional values through adjacent-level
interpolation. `score_values` maps predictions back to human rating units. In
the following example, MOS=4.25 corresponds to `target=3.25`.

```json
{"id":"quality-1","task_id":"quality","split":"train","request":{"task":"score","question":"Rate overall speech quality from 1 to 5.","criteria":["Very poor","Poor","Fair","Good","Excellent"],"score_values":[1,2,3,4,5],"audio":["audio/quality.wav"]},"target":3.25}
```

| Original scale | K | Native target | Output mapping |
| --- | --- | --- | --- |
| MOS 1–5 | 5 | MOS − 1 | `score_values=[1,2,3,4,5]` |
| SpeechOcean/TMHINT human rating 0–10 | 10 | Original rating × 9 / 10 | `score_values=[0,10/9,...,10]`; write explicit numbers in JSON. |
| SNR bins | 10 | Level 0–9 | Levels have no direct dB mapping unless a mapping is explicitly defined. |

Score benchmark MAE/RMSE divide native predictions and targets by K−1 to obtain
errors on the 0–1 scale. Each task's examples retain their source questions and
rating conventions; tasks can use different values of K.

### Keep each row's choices in Arrow

When the candidates or their order vary by recording, export **before** loading
the original JSONL with an Arrow-based reader. For example, Datasets 2.20.0
and 2.21.0 with PyArrow 21.0.0 can turn
`{"down":null,"go":null}` and `{"go":null,"up":null}` into the same set of
three fields. The label `go` still looks valid, but the second example now has
an extra option and a different target index.

From the repository root, use the original labelled Choice file for each split.
The export uses the Python standard library and the checkout. It leaves the
input and recordings in place and requires a new output path.

```bash
python benchmark/export_choice_records.py --data data/train.jsonl --output ordered/train.jsonl
python finetune/train.py --data ordered/train.jsonl --validate-only
```

The second row now has
`"criteria":[{"name":"go","description":null},{"name":"up","description":null}]`.
Both forms work with Jev. The records preserve the difference between a missing
option and an option with a null description. A list of names uses each name
as its own description. Use the output directory as the audio root in readers
that resolve relative paths separately. Load files with the same task and
criteria format together. If a reader already merged the options, start again
from the original annotations.

With Hugging Face Datasets 2.20.0 and 2.21.0, a first chunk containing only
null descriptions can cause a later string to fail with a cast error during
non-streaming reads. When the other fields have consistent types, declare
both option fields as strings in the dataset schema. A string field accepts
nulls. Keep the list around the record so each option stays together.

```python
import json

import pyarrow as pa
from datasets import Features, Value, load_dataset

path = "ordered/train.jsonl"
with open(path, encoding="utf-8") as source:
    first = json.loads(next(source))
features = Features.from_arrow_schema(pa.Table.from_pylist([first]).schema)
features["request"]["criteria"] = [{"name": Value("string"), "description": Value("string")}]
train = load_dataset("json", data_files=path, split="train", features=features)
```

### 在 Arrow 读取前保留每条录音的候选顺序

不同录音的选项或顺序不同时，请在读取原始 JSONL 前运行上面的导出命令。
例如第二条录音原本只有 `go` 和 `up`，合并字段后可能多出 `down`。
即使目标名称仍是 `go`，它的位置也会改变。导出后按顺序保留每个选项及其描述，
包括 `null`。训练集和验证集分别转换，音频根目录设为输出文件所在目录。
如果选项已被合并，请从原始标注重新导出。若首个数据块的描述全是空值，后续才出现
文字，Datasets 2.20.0 和 2.21.0 的非流式读取可能报类型错误。在其他字段类型一致时，
可按上例显式指定两个选项字段的类型，保留原始空值。

## Select a question from labelled ChatML

The [Tiny model card](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny#ask-choice-noul-and-score-questions-with-transformers)
asks three questions about one recording. Each training row needs one decision.
Provide one user message and one labelled assistant reply per example. Use
`--question-id` once per conversion to match a question and answer by key,
regardless of their order. An unknown ID or missing answer stops the import and
identifies the source line. If you previously imported multi-question ChatML,
rebuild your manifests from the annotations. Older versions kept only the first
question and used the task name as its ID.

Run from the repository root with the SDK installed and a local `recording.wav`.
The converter uses FFmpeg from your PATH first, then the binary supplied by
the [SDK's HF extra](../docs/dependencies.md#install-from-a-wheel) on supported platforms.
Suppose a listener heard sea waves in the foreground and
no speech. The illustrative annotations below use the exact Choice key, a Noul
label of 0 and a zero-based Score of 2. Replace them with your own annotations.
Keep model probabilities and predicted ratings out of the ground truth.

```python
import json

prompt = {
    "state": {"audio": [{"id": "audio_0", "role": "input"}]},
    "questions": {
        "q1": {"type": "choice", "instructions": "Which sound is most prominent in audio_0?",
               "criteria": {"sea waves": "sea waves", "dog": "dog"}},
        "speech": {"type": "noul", "instructions": "Does audio_0 contain speech?"},
        "waves": {"type": "score", "instructions": "How prominent are the sea waves in audio_0?",
                  "criteria": ["absent", "in the background", "in the foreground"]},
    },
}
labels = {"answers": {"speech": {"noul": 0}, "waves": {"score": 2}, "q1": {"choice": "sea waves"}}}
example = {"id": "clip-1", "messages": [
    {"role": "user", "content": [
        {"type": "input_audio", "input_audio": {"data": "recording.wav"}},
        {"type": "text", "text": json.dumps(prompt)}]},
    {"role": "assistant", "content": json.dumps(labels)},
]}
with open("annotations.jsonl", "x", encoding="utf-8") as f:
    print(json.dumps(example), file=f)
```

```bash
python benchmark/prepare.py --native annotations.jsonl --question-id waves \
  --task wave_prominence --split train --output data/waves/train.jsonl
python finetune/train.py --data data/waves/train.jsonl --validate-only
```

The output keeps `id=clip-1`, sets `task_id=wave_prominence` and uses
`request.question_id=waves`, `request.task=score` and `target=2`. Select `speech`
to import Noul with default criteria `[0, 1]`, or `q1` for Choice. Use separate
output files and keep all questions for the same recording in the same split.
For held-out data set `--split test` and validate with `benchmark/run.py`.

Keep the same prompt ID for training, validation and inference. For a
single question, omitting `--question-id` keeps the previous behavior of using
`--task` as the prompt ID. The selector applies only to offline ChatML.

## Tiny streaming labels

Use a streaming-trained Tiny checkpoint and its matching tokenizer. Input audio
must be 16 kHz mono. Every 2560 samples form one 160 ms decision step. Keep each
continuous recording intact and align the `target` and `supervision_mask` arrays
with its decision steps.

```json
{"id":"vad-stream-1","task_id":"streaming_vad","split":"train","request":{"task":"noul","question":"Is human speech active now?","audio":["audio/three-steps.wav"],"streaming":true,"pad_final_chunk":false},"target":[0,1,1],"supervision_mask":[1,1,1]}
```

This example requires exactly 480 ms of audio. For a partial final 160 ms step,
explicitly enable `pad_final_chunk` and include its target. For rolling SNR, mask
the initial 1.28 s warmup and windows without a defined speech/noise energy
ratio using mask=0. A masked target can be -100. Masks are supervision metadata
and are never provided to the model. See the real
[streaming_vad](../examples/tasks/streaming_vad/README.md) and
[streaming_snr](../examples/tasks/streaming_snr/README.md) examples.

## Import CSV data

### Try six command recordings

From the Jev checkout, use the [training CSV](commands-train.csv) and
[validation CSV](commands-validation.csv) to prepare the 12-way Speech Commands
task. Each split has one example of “down”, “go” and “up”. The
[six recordings](ms_swift/README.md#recordings-and-license) come from six
speakers. No model download is needed for this check.

```bash
DATA=$(mktemp -d "$PWD/commands.XXXXXXXX")
for split in train validation; do
  PYTHONPATH="$PWD/src" python benchmark/prepare.py --task speech_command \
    --csv "finetune/commands-$split.csv" --split "$split" --output "$DATA/$split.jsonl"
done
PYTHONPATH="$PWD/src" python finetune/train.py --data "$DATA/train.jsonl" --validate-only
```

Expect three records per split. Use `$DATA` in the FunASR checks below.
These six clips verify the workflow. For an accuracy comparison, use the
[full Speech Commands recipe](speech_commands.md) and the held-out test set.

### Import your own recordings

Non-streaming CSV files need `id,audio_0,target`; add `audio_1` for paired audio.
Paths resolve against the CSV directory. Optional `question` and `criteria`
columns override the task template. Store criteria JSON using normal CSV
escaping. Score targets in CSV must already use native level coordinates.

Save the table as UTF-8. A byte order mark is accepted. Use one header per
column and the same number of cells in every record. For example, the two
records below use the same ordered choices. A comma inside the question or
the JSON belongs inside a quoted cell.

```csv
id,audio_0,target,question,criteria
clip-1,a.wav,English,"Which language, English or Cantonese?","{""English"":null,""Cantonese"":null}"
clip-2,b.wav,Cantonese,"Which language, English or Cantonese?","{""English"":null,""Cantonese"":null}"
```

Replace the paths and labels with your own recordings. Keep speakers separate
between training and validation. If you see `Duplicate CSV column 'target'` or
`Duplicate JSON key 'English'`, check the source file and line in the error.
Keep the intended label or candidate only once. The converter checks for
duplicate keys in native JSONL, nested questions and answers, and audio maps too.
For native imports, keep the source audio accessible. If `--audio-map` maps
`a.wav` to `train/down.wav`, the importer requires that file relative to the
map. It stops if the file is missing, even when `a.wav` exists. If an earlier
import used a broken mapping, correct the path and rebuild the manifest from
the original annotations. Converted clips are cached
by recording content and segment bounds, so reusing an attachment ID with a
different recording cannot silently reuse an earlier clip.

```bash
DATA="$PWD/data/my-language"
PYTHONPATH="$PWD/src" python benchmark/prepare.py --task language --csv my-data/train.csv \
  --split train --output "$DATA/train.jsonl"
PYTHONPATH="$PWD/src" python benchmark/prepare.py --task language --csv my-data/validation.csv \
  --split validation --output "$DATA/validation.jsonl"
PYTHONPATH="$PWD/src" python finetune/train.py --data "$DATA/train.jsonl" --validate-only
```

## Check the recordings before a FunASR run

Use the [FunASR recipe environment](https://github.com/modelscope/FunASR/blob/1ef6fd11ac06775a08a496c486dc33de42716ad5/examples/qwen_audio_jev/finetune/README.md#install-training-dependencies-and-get-the-tiny-checkpoint) with its `JEV_SOURCE` and `JEV_CHECKPOINT` variables. From the Jev repository root, set `DATA` to the directory with your train and validation JSONL files. Set `FUNASR_SOURCE` to the FunASR clone used for setup. The commands create a separate worktree for the input check. If you already have this revision checked out, set `FUNASR_DIR` to it and run the Python command.

```bash
FUNASR_DIR=$(mktemp -d)
revision=1ef6fd11ac06775a08a496c486dc33de42716ad5
git -C "$FUNASR_SOURCE" fetch -q --depth 1 origin "$revision" &&
  git -C "$FUNASR_SOURCE" worktree add -q --detach "$FUNASR_DIR" "$revision"
PYTHONPATH="$FUNASR_DIR" python "$FUNASR_DIR/examples/qwen_audio_jev/finetune/train.py" \
  --jev-source "$JEV_SOURCE" --checkpoint "$JEV_CHECKPOINT" \
  --train "$DATA/train.jsonl" --validation "$DATA/validation.jsonl" \
  --seq-length 2048 --check-inputs
```

`INPUTS_CHECKED` reports the longest packed input in each split. The check decodes both recordings of a paired Noul or Score request on CPU and checks their combined token length. Use the same sequence length for training. The [ESC-10 notebook](esc10.ipynb) keeps its original FunASR revision for reproducing that experiment.

## Train and load the result

The following GPU example uses the language data from your own recordings.
For the six command recordings, continue with the FunASR trainer using the
training and validation paths in `$DATA`.

For GPU runs, use [one visible GPU](../docs/environment.md#select-one-gpu) and keep the allocation from your scheduler.

```bash
# Validate labels, paths and streaming alignment without weights or a GPU.
python finetune/train.py --data data/my-language/train.jsonl --validate-only

python finetune/train.py \
  --data data/my-language/train.jsonl --checkpoint "$JEV_CHECKPOINT" \
  --output runs/my-language-sft --trainable heads --epochs 3 --learning-rate 0.0001

python examples/task_demo.py --task language --audio my-data/new-recording.wav \
  --checkpoint runs/my-language-sft
```

The final command reuses the task demo's question and candidates. For custom
candidates, pass `--question` and `--criteria`, or give the CLI your own request
JSON. Compare checkpoints using the same independent test manifest and the
benchmark inference/evaluation commands.

| `--trainable` | Updated parameters | Use case |
| --- | --- | --- |
| `heads` (default) | Decision heads used by the data | Initial workflow checks and task adaptation. |
| `adaptor` | Decision heads and audio adaptor | Adapt the alignment between audio and language representations. |
| `all` | Entire model | Full-parameter example when one GPU has sufficient memory; Base is large. |

External training loops can import the same differentiable forward and loss
functions used by the CLI. For a normalized labelled example, pass the packed
processor inputs and the row's target to the matching head:

```python
from qwen_audio_jev.training import decision_states, supervised_loss

states = decision_states(model, inputs)
logits = getattr(model.jev_decision_head, row["request"]["task"])(states)
loss = supervised_loss(logits, row["request"], row["target"], row.get("supervision_mask"))
```

Training uses a separate differentiable forward path while preserving the public
inference interface's gradient restrictions. The output is a complete HF model
directory with tokenizer/frontend resources, training logs, optimizer state and
`TRAINING_COMPLETE.json`. Choose a new output directory outside the source
checkpoint. This example uses one GPU, microbatch=1 and AdamW; it does not
automatically resume training or reproduce the production distributed recipe.

Five rows demonstrate the format and exercise the code. Publisher training
records retain `split=train`; test-source and derived tutorial records use
`split=demo`, with public source identity and attribution in provenance.
Intelligibility audio requires a publisher download and verified local import.
The trainer rejects demo records by default. Use `--allow-eval-examples`
only for a throwaway format smoke test; a model trained on those records cannot
be used to claim held-out performance on that test set.
