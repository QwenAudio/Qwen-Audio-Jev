# Task tutorials

[简体中文](TASKS.zh-CN.md)

Each of the 31 tasks has five labelled records, request JSON and runnable
commands. Audio for 30 tasks is bundled from public sources with per-file
attribution and licenses. Intelligibility audio requires a publisher download
and verified local import. The examples are separate from formal benchmark runs.

Run these commands from the repository root.
For copy-ready question/criteria patterns, see [Calling Examples](CALLING_EXAMPLES.md).
For an application that combines Noul and Choice, see [Route a recording with Jev-Tiny and Oída](../docs/oida-audio-routing.md).

## Preview a task on CPU

Use a Python 3.10+ environment and install the SDK from this checkout. You can
inspect a request and check its local audio paths before downloading weights
or installing PyTorch.

```bash
python -m pip install -e .
python examples/task_demo.py --list
python examples/task_demo.py --task language --sample 1 --print-request
python examples/task_demo.py --task language --sample 1 --validate-only
```

Select `--sample 1..5`. Each task README links to its audio, `demo.json` and
`samples.jsonl`. `--print-request` shows the question and its answer space.
A successful `--validate-only` check returns `"status": "VALIDATED"`.

## Run a demo

### Identify the language of one clip on CPU

The preview above did not load a model. To get a prediction on Linux x86-64,
follow [Run Jev-Tiny on CPU](../docs/environment.md#run-jev-tiny-on-cpu)
to prepare FFmpeg, the Python environment and a complete **Jev-Tiny**
checkpoint. Keep that environment active and run this from the checkout root.
The input is [language sample 1](tasks/language/README.md), a bundled
10.56-second FLEURS recording. No microphone or audio upload is involved.

```bash
OMP_NUM_THREADS=2 python examples/task_demo.py --task language --sample 1 \
  --backend hf --gpus 0 --checkpoint "${JEV_CHECKPOINT:?Set the local Tiny checkpoint path first}" \
  --output language-decision.json && \
  python -c 'import json; print(json.load(open("language-decision.json"))["answers"]["language"]["choice"])'
```

On the original [Tiny checkpoint](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/tree/63057b786f90c0faf5a98ffaa285e05c9bb76a5d),
this printed `English` in one offline CPU run (Linux, Python 3.12,
Transformers 5.3.0, PyTorch/TorchAudio 2.10.0 CUDA builds with no visible GPU).
The result is a choice among 20 candidate languages, not a transcript.
`answers.language.probabilities` maps candidate names to numbers between 0
and 1. This one labelled example is not a measure of accuracy.

Read the JSON only after the command exits successfully. The output path
must be new; for another run choose a new filename in both places.
If decoding fails, check that `ffmpeg -version` runs in the same shell.
If the checkpoint is incomplete, correct the local path or finish an
authorized download before retrying.

To try your own WAV on CPU, follow [turn completion](tasks/turn_completion/README.md#try-your-own-wav-on-cpu)
or [speech quality](tasks/quality/README.md#try-your-own-wav-on-cpu).
For other tasks, pass a task ID from the tables below to `examples/task_demo.py --task`
and add `--gpus 0` to run Tiny on CPU.
The `qwen-audio-jev` CLI takes `choice`, `noul` or `score` for `--task`.

### Run on GPU

Complete the [Quick Start](../README.md#quick-start) to set up the GPU backend
and checkpoint, then run the same request:

```bash
python examples/task_demo.py --task language --sample 1 --checkpoint "$JEV_CHECKPOINT"
```

The demo uses Hugging Face by default. To run the same sample with FunASR vLLM,
activate the [vLLM environment](../docs/vllm.md#installation) and select the backend:

```bash
python examples/task_demo.py --task language --sample 1 --backend vllm
```

For custom audio understanding, provide your question and candidates:

```bash
python examples/task_demo.py --task audio_qa --audio my-recording.wav \
  --question 'Which sound is most prominent in audio_0?' \
  --criteria '{"rain":"Falling rain","traffic":"Road traffic","music":"Music"}' \
  --checkpoint "$JEV_CHECKPOINT"

python examples/task_demo.py --task language --audio my-speech.wav \
  --question 'Which language is spoken in audio_0?' \
  --criteria '["English","Mandarin Chinese","Japanese"]' \
  --checkpoint "$JEV_CHECKPOINT"
```

Choice candidates define the answer space for this question. Noul returns the
probability of its stated proposition. Score returns a native expected level
and an optional mapping to human units. These interfaces do not generate
free-form text. Streaming requires a matching streaming-trained Tiny checkpoint.

## Choose a task and benchmark

Each `benchmark/<task>/<benchmark>/` directory explains publisher acquisition,
format conversion, inference, metrics and result status. See the
[benchmark workflow](../benchmark/README.md).

## Choice

| Task and five examples | Task ID | Benchmark | Audio |
| --- | --- | --- | --- |
| [Audio question answering](tasks/audio_qa/README.md) | `audio_qa` | [MMAU](../benchmark/audio_qa/MMAU/README.md) | Bundled public clips |
| [Spoken-language understanding](tasks/speech_understanding/README.md) | `speech_understanding` | [MMSU](../benchmark/speech_understanding/MMSU/README.md) | Bundled public clips |
| [Banking-service intent recognition](tasks/intent/README.md) | `intent` | [MINDS-14](../benchmark/intent/MINDS-14/README.md) | Bundled public clips |
| [Chinese dialect classification](tasks/dialect/README.md) | `dialect` | [KeSpeech](../benchmark/dialect/KeSpeech/README.md) | Bundled public clips |
| [Instrument family classification](tasks/instrument/README.md) | `instrument` | [NSynth](../benchmark/instrument/NSynth/README.md) | Bundled public clips |
| [Acoustic scene classification](tasks/scene/README.md) | `scene` | [CochlScene](../benchmark/scene/CochlScene/README.md) | Bundled public clips |
| [Human non-speech sound classification](tasks/non_speech_sound/README.md) | `non_speech_sound` | [NonSpeech7k](../benchmark/non_speech_sound/NonSpeech7k/README.md) | Bundled public clips |
| [Speech emotion classification](tasks/emotion/README.md) | `emotion` | [MELD](../benchmark/emotion/MELD/README.md) | Bundled public clips |
| [Urban sound classification](tasks/urban_sound/README.md) | `urban_sound` | [UrbanSound8K](../benchmark/urban_sound/UrbanSound8K/README.md) | Bundled public clips |
| [Perceived speaker gender classification](tasks/speaker_gender/README.md) | `speaker_gender` | [LibriSpeech](../benchmark/speaker_gender/LibriSpeech/README.md) | Bundled public clips |
| [Spoken command classification](tasks/speech_command/README.md) | `speech_command` | [SpeechCommands-v2](../benchmark/speech_command/SpeechCommands-v2/README.md) | Bundled public clips |
| [Language identification](tasks/language/README.md) | `language` | [FLEURS-20](../benchmark/language/FLEURS-20/README.md) | Bundled public clips |
| [Perceived speaker age group](tasks/speaker_age/README.md) | `speaker_age` | [Samromur-Age](../benchmark/speaker_age/Samromur-Age/README.md) | Bundled public clips |

## Noul

For custom calls, use fixed `true`/`false` protocol keys with descriptions in
the question's language. The output is the probability of the `true` proposition;
see the [Noul calling pattern](CALLING_EXAMPLES.md#noul).

| Task and five examples | Task ID | Benchmark | Audio |
| --- | --- | --- | --- |
| [Speaker verification](tasks/speaker_verification/README.md) | `speaker_verification` | [VoxCeleb1-O](../benchmark/speaker_verification/VoxCeleb1-O/README.md) | Bundled public clips |
| [Yes/no audio question answering](tasks/yes_no_qa/README.md) | `yes_no_qa` | [Clotho-AQA](../benchmark/yes_no_qa/Clotho-AQA/README.md) | Bundled public clips |
| [Clip-level conversational turn completion](tasks/turn_completion/README.md) | `turn_completion` | [SmartTurn-v3.2](../benchmark/turn_completion/SmartTurn-v3.2/README.md) | Bundled public clips |
| [Sarcasm detection](tasks/sarcasm/README.md) | `sarcasm` | [PodSarc](../benchmark/sarcasm/PodSarc/README.md) | Bundled public clips |
| [Synthetic speech detection](tasks/synthetic_speech/README.md) | `synthetic_speech` | [In-the-Wild](../benchmark/synthetic_speech/In-the-Wild/README.md) | Bundled public clips |
| [Segment-level speech activity](tasks/speech_activity/README.md) | `speech_activity` | [AMI-derived](../benchmark/speech_activity/AMI-derived/README.md) | Bundled public clips |
| [Overlapping speech detection](tasks/speech_overlap/README.md) | `speech_overlap` | [AMI-derived](../benchmark/speech_overlap/AMI-derived/README.md) | Bundled public clips |

## Score

| Task and five examples | Task ID | Benchmark | Audio |
| --- | --- | --- | --- |
| [Overall perceived speech quality](tasks/quality/README.md) | `quality` | [NISQA](../benchmark/quality/NISQA/README.md) | Bundled public clips |
| [Speech quality with respect to noise](tasks/noisiness/README.md) | `noisiness` | [NISQA](../benchmark/noisiness/NISQA/README.md) | Bundled public clips |
| [Speech quality with respect to discontinuities](tasks/discontinuity/README.md) | `discontinuity` | [NISQA](../benchmark/discontinuity/NISQA/README.md) | Bundled public clips |
| [Speech quality with respect to coloration](tasks/coloration/README.md) | `coloration` | [NISQA](../benchmark/coloration/NISQA/README.md) | Bundled public clips |
| [Speech quality with respect to loudness](tasks/loudness/README.md) | `loudness` | [NISQA](../benchmark/loudness/NISQA/README.md) | Bundled public clips |
| [Pronunciation accuracy](tasks/pronunciation_accuracy/README.md) | `pronunciation_accuracy` | [SpeechOcean762](../benchmark/pronunciation_accuracy/SpeechOcean762/README.md) | Bundled public clips |
| [Speech fluency](tasks/fluency/README.md) | `fluency` | [SpeechOcean762](../benchmark/fluency/SpeechOcean762/README.md) | Bundled public clips |
| [Speech prosody](tasks/prosody/README.md) | `prosody` | [SpeechOcean762](../benchmark/prosody/SpeechOcean762/README.md) | Bundled public clips |
| [Speech intelligibility](tasks/intelligibility/README.md) | `intelligibility` | [TMHINT-QI](../benchmark/intelligibility/TMHINT-QI/README.md) | Publisher import |

## Qwen-Audio-3.1-Jev-Tiny Streaming

| Task and five examples | Task ID | Benchmark | Audio |
| --- | --- | --- | --- |
| [Streaming speech activity](tasks/streaming_vad/README.md) | `streaming_vad` | [AMI-streaming](../benchmark/streaming_vad/AMI-streaming/README.md) | Bundled public clips |
| [Streaming rolling SNR](tasks/streaming_snr/README.md) | `streaming_snr` | [DNS5-derived](../benchmark/streaming_snr/DNS5-derived/README.md) | Bundled public clips |

## Prepare your own data and fine-tune

Follow the [fine-tuning data guide](../finetune/README.md). Each JSONL line has
inference inputs under `request`, a separate `target`, and relative audio paths.
Choice targets are option keys; Noul uses hard labels or soft probabilities;
Score uses continuous zero-based levels. Streams have aligned target/mask arrays.

Publisher training examples retain `split=train`; test-source and derived
tutorial examples use `split=demo`. The trainer rejects demo records by default.
Use independent training data for real adaptation. Five examples demonstrate
formats and cannot establish benchmark or training quality.

Training uses [one visible GPU](../docs/environment.md#select-one-gpu). Validation runs without a GPU.

```bash
python finetune/train.py --data my-data/train.jsonl --validate-only
python finetune/train.py --data my-data/train.jsonl \
  --checkpoint "$JEV_CHECKPOINT" --output runs/my-task-sft --trainable heads
```

## Reference index

- [Task catalog](tasks/catalog.json): machine-readable requests and audio availability.
- `tasks/<task>/samples.jsonl`: five labelled records; `demo.json`: one inference request.
- [Audio manifest](audio_manifest.json) and task `audio_sources.json`: public identity, licenses and hashes.
- [Inference API](README.md) and [protocol](../docs/input-output.md).
- [Workflow guide](../docs/workflow-guide.md).
- [Audio attribution and source terms](AUDIO_ATTRIBUTION.md).
