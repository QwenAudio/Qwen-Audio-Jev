# Qwen-Audio-Jev

English | [简体中文](README.zh-CN.md) | [日本語ガイド](docs/quickstart-ja.md) · [Technical report](https://arxiv.org/abs/2610.21614)

Jev answers a question about one or two recordings in a single forward pass. Pick an example, play the audio, then select **Decide with Tiny**. No installation or upload is needed.

- [Which instrument is playing?](https://funaudiollm-qwen-audio-jev.hf.space/?demo=tiny-instrument) Get probabilities for ten instrument families (Choice). [Play the four-second clip](https://www.funasr.com/en/docs/qwen-audio-jev.html).
- [Do both clips feature the same speaker?](https://funaudiollm-qwen-audio-jev.hf.space/?demo=tiny-speakers) See the probability that the speakers match (Noul).
- [How clear is the speech?](https://funaudiollm-qwen-audio-jev.hf.space/?demo=tiny-score) See how Tiny rates the recording on a five-point scale (Score).

**Reply or wait?** [Listen to two speakers](https://qwenaudio.github.io/qwen-audio-jev/turn-completion/?lang=en) with the same 512 ms of silence added at the end. [Try it online](https://funaudiollm-qwen-audio-jev.hf.space/?demo=turn-completion) with **Load A** or **Load B**, then select **Check turn**. [Route both clips in n8n](examples/tasks/turn_completion/README.md#n8n).

[**Rate your own speech recording**](https://funaudiollm-qwen-audio-jev.hf.space/?demo=rate-my-speech). Choosing a file or recording up to 30 seconds sends it to the public demo. Select **Decide with Tiny** and read the **mapped score** from 1 to 5. For private clips, [run the same question locally with FunASR](https://www.funasr.com/en/docs/qwen-audio-jev.html#jev-cpu).

[**Run in Colab**](https://colab.research.google.com/github/QwenAudio/Qwen-Audio-Jev/blob/main/examples/first_audio_decision.ipynb) · [31 task examples](examples/TASKS.md) · [GPU setup](#quick-start) · [Fine-tuning with FunASR](https://github.com/modelscope/FunASR/blob/main/examples/qwen_audio_jev/finetune/task-guide.md)

<details>
<summary><strong>Try Tiny from Python without downloading weights</strong></summary>

Install the client with `python -m pip install gradio_client`. This example sends the URL of the public four-second clip to the [Hugging Face Space](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev). The Space runs Tiny on CPU. You can run this outside the repository without signing in.

```python
from gradio_client import Client, handle_file

client = Client("https://funaudiollm-qwen-audio-jev.hf.space", token=False, verbose=False)
clip = "https://raw.githubusercontent.com/QwenAudio/Qwen-Audio-Jev/main/examples/audios/choice.wav"
result, _ = client.predict(
    mode="choice",
    question="Listen to audio_0 and identify the instrument family.",
    audio_0=handle_file(clip),
    api_name="/decide_tiny",
)
for item in result["confidences"]:
    print(f"{item['label']}: {item['confidence']:.2%}")
```

In our run, `bass` scored 99.84% with ten labels. Add `options_text="bass\nguitar\nflute",` inside `client.predict()` and run it again. With just three labels, `bass` scored 99.93%. These probabilities depend on the options you supply. For private recordings, use the local setup below.

</details>

## Try Tiny on CPU

On Linux x86-64 or Apple silicon, [run the CLI without cloning the repository](https://www.funasr.com/en/deploy/qwen-audio-jev.html). Validate the request and audio path before downloading the weights. Then compare the CLI result with the linked FunASR Python example.

Run the same four-second instrument example locally with the [WAV file](examples/audios/choice.wav) and [request JSON](examples/choice.json). Use Linux x86-64 with Bash, Git and Python 3.10–3.12. The command downloads about 1.73 GiB of model weights in addition to the Python packages.

Already have matching PyTorch and TorchAudio builds? Activate that environment, enter the checkout and start at `python -m pip install '.[hf]'`.

```bash
git clone --depth 1 https://github.com/QwenAudio/Qwen-Audio-Jev.git &&
cd Qwen-Audio-Jev &&
python3 -m venv .venv &&
source .venv/bin/activate &&
python -m pip install torch torchaudio \
  --index-url https://download.pytorch.org/whl/cpu &&
python -m pip install '.[hf]' &&
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny \
  --revision 63057b786f90c0faf5a98ffaa285e05c9bb76a5d \
  --local-dir checkpoints/jev-tiny &&
qwen-audio-jev --gpus 0 --checkpoint checkpoints/jev-tiny --input examples/choice.json
```

Look for `answers.instrument_family.choice` in the printed JSON. On this clip, Tiny chose **bass** with a probability of **0.9983** in one CPU run. The `probabilities` field lists all ten candidates. The probability applies to this recording and candidate list.

<details>
<summary>What if the correct instrument is missing?</summary>

[Listen to the four-second clip](https://www.funasr.com/en/docs/qwen-audio-jev.html). In the [Tiny demo](https://funaudiollm-qwen-audio-jev.hf.space/?demo=tiny-instrument), run **Decide with Tiny**, delete only the `bass` line in **Options**, then run again. Tiny must pick from the remaining labels.

To reproduce both lists locally, run this [four-request batch](examples/choice_candidates.jsonl) after the CPU setup above. Use a new output filename each time.

```bash
qwen-audio-jev --gpus 0 --checkpoint checkpoints/jev-tiny --batch examples/choice_candidates.jsonl --output choices.jsonl
```

Here are the top choices from one CPU run on the same [NSynth bass note](examples/AUDIO_ATTRIBUTION.md#original-four-interface-clips).

| Question ID | All ten options | Without `bass` |
| --- | --- | --- |
| `instrument_family` (lines 1–2) | bass 99.83% | guitar 58.22% |
| `q1` (lines 3–4, as in the demo) | bass 99.84% | string 52.63% |

Compare across a row to isolate the effect of removing a label. Compare down a column to see why the [question ID](docs/input-output.md) matters. It appears in the prompt. Keep it fixed when comparing candidate lists, and use the output line number to track each request.

</details>

- **Change the question** in the [notebook](examples/first_audio_decision.ipynb) or [identify the language of another clip](examples/TASKS.md#identify-the-language-of-one-clip-on-cpu). In the same shell, set `export JEV_CHECKPOINT="$PWD/checkpoints/jev-tiny"` to reuse the weights in other examples.
- [Transcribe speech with FunASR and identify its language with Tiny](docs/huggingface.md#transcribe-and-identify-the-language-in-one-process) in the same Python process.
- [Should a voice assistant reply after a pause?](examples/tasks/turn_completion/README.md#same-pause-different-decisions) Add the same 512 ms of silence to two clips and compare Tiny’s decisions on CPU. [Replay the Pipecat stop event](examples/tasks/turn_completion/README.md#pipecat-turn-detection). [Hear the same sentence with SenseVoice and Jev in a LiveKit session](examples/tasks/turn_completion/README.md#livekit-session-with-sensevoice).
- [Export SenseVoice subtitles](docs/transcript-review.md#from-sensevoice-to-subtitles) with just Python, then use Tiny to find the least clear parts of the recording.
- **Already have the weights?** See [CPU setup and memory use](docs/environment.md#run-jev-tiny-on-cpu). For GPU inference see [Hugging Face](docs/huggingface.md) or [FunASR vLLM](docs/vllm.md). For speech activity every 160 ms, [listen to a streaming example](https://qwenaudio.github.io/qwen-audio-jev/speech-regions/).

## Train on your recordings

[Train, resume and export with four generated WAVs](https://github.com/modelscope/FunASR/blob/main/examples/qwen_audio_jev/finetune/README.md). To use your own data, [match a Fun-ASR-Nano `wav.scp` to labels](https://github.com/modelscope/FunASR/blob/main/examples/qwen_audio_jev/finetune/README.md#use-existing-fun-asr-nano-recordings) and [check the splits](finetune/check-splits.md). The [split notebook](https://colab.research.google.com/github/QwenAudio/Qwen-Audio-Jev/blob/main/finetune/speaker_splits.ipynb) shows how to hold out entire sessions without downloading a model.

[Train three Jev-Tiny heads with ms-swift in Colab](https://colab.research.google.com/github/QwenAudio/Qwen-Audio-Jev/blob/main/finetune/ms_swift/quickstart.ipynb). Download the Choice head and [test it on your own recording](https://huggingface.co/spaces/FunAudioLLM/Qwen-Audio-Jev?demo=portable-head). [Local CPU or single-GPU training, resume and RLCD calibration](finetune/ms_swift/README.md).

## Try a fine-tuned Tiny model

| What do you want to hear? | Where to start |
| --- | --- |
| Which of ten environmental sounds is this, such as sea waves or a dog barking? | [Run the CPU classifier](docs/huggingface.md#classify-environmental-sounds-with-transformers) · [ModelScope weights and sample](https://modelscope.cn/models/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-ESC10) · [Train it on ESC-10](finetune/esc10.ipynb) |
| Is this one of ten English commands, another word, or background sound? | [Compare models on a recording](https://funaudiollm-qwen-audio-jev.hf.space/?demo=command-unknown) · [Train the command classifier](finetune/speech_commands.md) · [Listen to 25 commands it got wrong after training](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-Speech-Commands-v2-Test/viewer/decision_changes/regressed) |
| What fraction of people hearing only the voice would choose “happy”? | [Compare the original and tuned models](https://funaudiollm-qwen-audio-jev.hf.space/?demo=listener-joy) · [Reproduce the listener-vote experiment](finetune/crema_d.md) |
| How close is a 1–5 speech quality rating to the listeners’ average? | [Hear a noisy clip where tuning gets closer](https://funaudiollm-qwen-audio-jev.hf.space/?demo=nisqa-live-score) · [Hear a clean clip where it moves farther away](https://funaudiollm-qwen-audio-jev.hf.space/?demo=nisqa-live-reference) · [Compare errors on five clips](examples/decision_heads/README.md#check-a-labelled-split) · [Rate your own recording on CPU](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-NISQA-Live#score-a-recording-on-cpu) |

In one CREMA-D recording the actor was asked to sound happy, yet **0 of 8** audio-only listeners chose happy. Play that clip in the comparison above to hear what the listeners judged and see both predictions for the same question. [Inspect the original votes](examples/tasks/emotion/README.md#what-did-listeners-hear)

<a href="https://qwenaudio.github.io/qwen-audio-jev/request-examples.html?lang=en#full-clip-demos">
  <img src="docs/assets/decision-demo.gif" alt="Four-task walkthrough: select Choice, Noul, Score, or Streaming decisions; type a prompt and answer criteria; add audio; inspect candidate probabilities, a proposition probability, a rating, or continuous decisions." width="960" />
</a>

**Select a task → write a prompt → define the answers → add audio → decide.**
[Hear the singer from the GIF](https://qwenaudio.github.io/qwen-audio-jev/request-examples.html?lang=en#full-clip-demos) under **Choice**.
Select **Noul** to check whether two clips have the same speaker, or **Score** for the speech quality rating.
[Follow Tiny’s speech activity decisions](https://qwenaudio.github.io/qwen-audio-jev/request-examples.html?lang=en#streaming)
every 160 ms from 12.80 to 19.20 seconds in the recording. [Animation guide](docs/assets/decision-demo.md).

## Highlights

- **Unified decision modeling across speech, sound, and music.** A shared
  audio-language backbone follows natural-language questions to perform semantic
  understanding, acoustic recognition, speaker verification, turn completion,
  and perceptual quality assessment through Choice, Noul, and Score.
- **Single-pass inference with native decision outputs.** Dedicated heads
  directly produce candidate distributions, proposition probabilities, and
  expected ratings in one forward pass, eliminating autoregressive answer
  decoding and free-text answer parsing.
- **Full-clip and causal streaming support.** The larger variant handles general-purpose
  decisions on complete recordings. The compact Tiny variant supports both full-clip
  inference and streaming decisions at 160 ms audio steps.

## Model Architecture and Family

<a href="docs/assets/jev-architecture.pdf">
  <img src="docs/assets/jev-architecture.png" alt="Qwen-Audio-Jev model architecture" width="800" />
</a>

Qwen-Audio-Jev combines an audio encoder, an audio-to-language adaptor, a language
backbone, and dedicated decision heads. The backbone processes the audio together
with the question and answer specification; the requested head directly returns
a Choice, Noul, or Score result. Both variants omit the AR text output head.

### Model Family

| Model | Audio encoder parameters | Language model | Intended use |
| --- | --- | --- | --- |
| **Qwen-Audio-3.1-Jev** | ~636M | Qwen3.5-35B-A3B MoE, ~35B total and ~3B active parameters per token | General-purpose audio decisions, including audio question answering, speaker verification, and audio quality assessment |
| **Qwen-Audio-3.1-Jev-Tiny** | ~160M | Qwen3.5-0.8B, dense, ~0.8B parameters | Deployments with limited inference resources |

Download the original [Jev](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev) and [Tiny](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny) weights from Hugging Face or use ModelScope ([Jev](https://modelscope.cn/models/FunAudioLLM/Qwen-Audio-3.1-Jev), [Tiny](https://modelscope.cn/models/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny)). A [community ZeroGPU demo by hugging-apps](https://huggingface.co/spaces/hugging-apps/qwen-audio-jev) also hosts Jev.

[Detect speech or monitor signal quality as audio arrives](docs/flide.md#live-audio). A Python client sends 160 ms packets to a local Jev-Tiny GPU server and prints one JSON record per decision.

Run Tiny locally with a community runtime. Both [ONNX Runtime on CPU](docs/tiny-onnx.md) and [MLX on Apple GPU](docs/tiny-mlx.md) accept one or two recordings per decision, or a single recording in streaming mode. You can also run [C++ with Q8 GGUF on CPU](docs/tiny-cpu-gguf.md). Reproduce the [Canton Bite pronunciation game’s two-stage Cantonese check](docs/canton-bite.md) with two of its word cards.

## Supported Tasks

| Task | Purpose | Output |
| --- | --- | --- |
| `choice` | Select a category or answer from candidates | Selected option and candidate probabilities |
| `noul` | Evaluate a proposition, such as whether two recordings are from the same speaker | Probability that the proposition is true, 0–1 |
| `score` | Rate ordered attributes such as audio quality | Level probabilities, expected level index, and optional mapped rating via `score_values` |

Both models support single-GPU inference. Jev-Tiny can also run locally on a CPU with the original Hugging Face weights. [CPU setup and example](docs/environment.md#run-jev-tiny-on-cpu)

| Interface | Task coverage | Usage demos |
| --- | --- | --- |
| Choice | Audio QA and spoken-language understanding; intent, dialect, scene, instrument, non-speech sound, emotion, command, language, speaker gender, and age classification | [Choice task demos](examples/TASKS.md#choice) |
| Noul | Speaker verification, yes/no audio QA, turn completion, speech activity, overlapping speech, sarcasm, and synthetic speech detection | [Noul task demos](examples/TASKS.md#noul) |
| Score | Overall speech quality, noise, coloration, discontinuity, loudness, pronunciation accuracy, fluency, prosody, and intelligibility | [Score task demos](examples/TASKS.md#score) |
| Streaming decisions | Speech activity probability and rolling SNR levels, updated every 160 ms | [Streaming task demos](examples/TASKS.md#qwen-audio-31-jev-tiny-streaming) |

The [interactive demo page](https://qwenaudio.github.io/qwen-audio-jev/#demos)
pairs 34 complete-audio cases and two streaming cases with recorded predictions.

Explore [31 tasks with five labelled examples each](examples/TASKS.md). The [workflow guide](docs/workflow-guide.md) connects [training data preparation](finetune/README.md) with [inference and evaluation](benchmark/README.md). For integration, see the [calling examples](examples/CALLING_EXAMPLES.md), [FunASR AutoModel](#funasr-automodel) and [FunASR vLLM](docs/vllm.md).

## Performance

### Benchmark Results

Results across Choice, Noul, Score and streaming decisions.

| Task / benchmark | Metric | Qwen-Audio-3.1-Jev | Qwen-Audio-3.1-Jev-Tiny |
| --- | --- | --- | --- |
| Audio QA / MMAU Full | Accuracy ↑ | 79.23% | 71.79% |
| Spoken-language understanding / MMSU | Accuracy ↑ | 82.38% | 66.58% |
| Audio reasoning / MMAR | Accuracy ↑ | 67.70% | 52.90% |
| Acoustic scene classification / CochlScene | Accuracy ↑ | 79.16% | 78.24% |
| Instrument classification / NSynth | Accuracy ↑ | 73.44% | 77.20% |
| Language identification / FLEURS-20 | Accuracy ↑ | 99.10% | 40.10% |
| Speech emotion recognition / MELD | Accuracy ↑ | 56.85% | 53.93% |
| Speech commands / Speech Commands v2 | Accuracy ↑ | 93.48% | 83.15% |
| Speaker verification / VoxCeleb1-O | Accuracy ↑ | 94.20% | 93.23% |
| Yes/no audio QA / Clotho-AQA | Accuracy ↑ | 77.14% | 69.67% |
| Turn completion / Smart Turn v3.2 | Accuracy ↑ | 96.39% | 95.49% |
| Synthetic speech detection / In-the-Wild | Accuracy ↑ | 69.04% | 69.46% |
| Overall speech quality / NISQA | Pearson ↑ | 0.8164 | 0.8057 |
| Overall speech quality / VoiceMOS/BVCC | Pearson ↑ | 0.8673 | 0.8785 |
| Pronunciation accuracy / SpeechOcean762 | Pearson ↑ | 0.4117 | 0.3291 |
| Speech intelligibility / TMHINT-QI | Pearson ↑ | 0.6085 | 0.6415 |
| Streaming speech activity / AISHELL-4 | Accuracy ↑ | — | 92.03% |
| Streaming rolling SNR | Ordinal MAE ↓ | — | 0.6348 levels |

See [Benchmark Results](docs/benchmarks.md) for all classification, judgment,
quality, and streaming metrics and their scale definitions.

### Inference Latency

#### Non-streaming Tasks

For the examples below, Jev and Jev-Tiny complete audio decision tasks with
lower calling latency than Gemini 3.1 Pro. Values are **median latency in
seconds** for resident Jev inference and end-to-end Gemini API calls, including
network overhead.

<table>
<thead>
<tr>
<th rowspan="2">Audio / task</th>
<th rowspan="2">Question</th>
<th rowspan="2">Options / criteria</th>
<th rowspan="2">Jev</th>
<th rowspan="2">Jev-Tiny</th>
<th colspan="3">Gemini 3.1 Pro</th>
</tr>
<tr>
<th>LOW</th>
<th>MEDIUM</th>
<th>HIGH</th>
</tr>
</thead>
<tbody>
<tr>
<td><strong><a href="examples/tasks/audio_qa/README.md">Audio question answering (Choice)</a></strong><br>Sample 2<br><a href="examples/audios/tasks/d5830ca2119098263922490c.wav">audio_0 (4.000 s)</a></td>
<td>Which sound is present in audio_0?</td>
<td><code>[&quot;air_conditioner&quot;, &quot;car_horn&quot;, &quot;children_playing&quot;, &quot;dog_bark&quot;, &quot;drilling&quot;, &quot;engine_idling&quot;, &quot;gun_shot&quot;, &quot;jackhammer&quot;, &quot;siren&quot;, &quot;street_music&quot;]</code></td>
<td>0.320</td>
<td>0.046</td>
<td>4.372</td>
<td>4.522</td>
<td>12.772</td>
</tr>
<tr>
<td><strong><a href="examples/tasks/language/README.md">Language identification (Choice)</a></strong><br>Sample 1<br><a href="examples/audios/tasks/1b5c5fd5692b6bd3498997be.wav">audio_0 (10.560 s)</a></td>
<td>Which language is spoken in audio_0?</td>
<td><code>[&quot;Mandarin Chinese&quot;, &quot;Cantonese&quot;, &quot;English&quot;, &quot;Japanese&quot;, &quot;Korean&quot;, &quot;French&quot;, &quot;German&quot;, &quot;Spanish&quot;, &quot;Italian&quot;, &quot;Portuguese&quot;, &quot;Russian&quot;, &quot;Arabic&quot;, &quot;Hindi&quot;, &quot;Vietnamese&quot;, &quot;Thai&quot;, &quot;Indonesian&quot;, &quot;Malay&quot;, &quot;Turkish&quot;, &quot;Persian&quot;, &quot;Tamil&quot;]</code></td>
<td>0.340</td>
<td>0.047</td>
<td>4.555</td>
<td>5.606</td>
<td>8.559</td>
</tr>
<tr>
<td><strong><a href="examples/tasks/speaker_verification/README.md">Speaker verification (Noul)</a></strong><br>Sample 1<br><a href="examples/audios/tasks/103c3f15eb3715ebc6243d14.wav">audio_0 (3.505 s) / reference</a><br><a href="examples/audios/tasks/428b6bd1ef1f1bba4486d471.wav">audio_1 (3.025 s) / comparison</a></td>
<td>Are audio_0 and audio_1 spoken by the same person?</td>
<td><code>{&quot;true&quot;: &quot;Same speaker.&quot;, &quot;false&quot;: &quot;Different speakers.&quot;}</code></td>
<td>0.336</td>
<td>0.048</td>
<td>7.044</td>
<td>15.718</td>
<td>11.155</td>
</tr>
<tr>
<td><strong><a href="examples/tasks/turn_completion/README.md">Smart Turn / turn completion (Noul)</a></strong><br>Sample 1<br><a href="examples/audios/tasks/f6bcaeb0ba76bc35d427c459.wav">audio_0 (5.680 s)</a></td>
<td>Has the speaker finished their current conversational turn by the end of this audio?</td>
<td><code>{&quot;true&quot;: &quot;The speaker has finished their turn.&quot;, &quot;false&quot;: &quot;The speaker has not finished their turn.&quot;}</code></td>
<td>0.322</td>
<td>0.046</td>
<td>6.282</td>
<td>7.087</td>
<td>10.015</td>
</tr>
<tr>
<td><strong><a href="examples/tasks/quality/README.md">Speech quality (Score)</a></strong><br>Sample 1<br><a href="examples/audios/tasks/2e24e465731963e98d81f4b2.wav">audio_0 (11.610 s)</a></td>
<td>Rate the overall perceptual speech quality from 1 to 5.</td>
<td><code>[&quot;Very poor (1)&quot;, &quot;Poor (2)&quot;, &quot;Fair (3)&quot;, &quot;Good (4)&quot;, &quot;Excellent (5)&quot;]</code><br><code>score_values = [1, 2, 3, 4, 5]</code></td>
<td>0.346</td>
<td>0.047</td>
<td>4.967</td>
<td>5.917</td>
<td>4.965</td>
</tr>
</tbody>
</table>

## Quick Start

### 1. Choose a model

Both checkpoints support the default Hugging Face backend and FunASR vLLM.
For complete recordings over HTTP, [serve either checkpoint with upstream vLLM](docs/vllm.md#upstream-vllm-http) and try the included WAVs. For live Tiny decisions, use the streaming examples below.

| Model | `--variant` | Non-streaming | Streaming |
| --- | --- | --- | --- |
| Qwen-Audio-3.1-Jev | `qwen-audio-3.1-jev` | Supported | — |
| Qwen-Audio-3.1-Jev-Tiny | `qwen-audio-3.1-jev-tiny` | Supported | Supported |

For Tiny streaming, choose by **how the audio arrives**. Already have the
recording? [Process the file](examples/README.md#process-an-audio-file) to get
a sequence of decisions. Receiving samples over time? Follow the
[Hugging Face packet example](examples/README.md#waveform-packets-in-python) or
the [native vLLM packet example](docs/streaming.md#receive-waveform-chunks-with-native-vllm).
The 160 ms step measures audio consumed, not how fast a result will arrive.

Each checkpoint must be a complete local HF Jev directory containing the
configuration, safetensors, tokenizer, and mel filters. See
[HF Models and Loading](docs/huggingface.md) for the directory layout.

Download the official checkpoints from ModelScope and run the Tiny language example on a Linux CPU. [ModelScope guide (中文)](docs/modelscope.md)

### 2. Install

For a Python application, [install the SDK wheel with pip](docs/dependencies.md#install-from-a-wheel). To run the repository examples, clone the checkout below.

```bash
git clone https://github.com/QwenAudio/Qwen-Audio-Jev.git
cd Qwen-Audio-Jev
```

To inspect a bundled question and validate its audio paths before setting up a GPU
or downloading weights, follow [Preview a task on CPU](examples/TASKS.md#preview-a-task-on-cpu).

For a resident engine that processes multiple requests on one GPU, follow the
[FunASR vLLM installation](docs/vllm.md#installation) in a separate environment, then continue at step 3.

For the default Hugging Face backend, start on Linux with Python 3.10–3.12 and matching
CUDA builds of PyTorch and TorchAudio. The setup script installs Transformers 5.3.0 or later
and the audio dependencies, and prepares FFmpeg if needed.

```bash
python scripts/setup_hf.py --venv .venv
source .venv/bin/activate
```

For vendor images with existing dependency conflicts, add
`--allow-existing-conflicts` to the setup command. See
[Dependency Installation](docs/dependencies.md) for details.

### 3. Set the checkpoint and GPU

Use the checkpoint for the model selected in step 1. The loader detects Qwen-Audio-3.1-Jev
or Qwen-Audio-3.1-Jev-Tiny from the checkpoint configuration.
For the GPU path, [check the allocated device](docs/environment.md#select-one-gpu)
before running the example. Keep any GPU selection made by your scheduler.

```bash
export JEV_CHECKPOINT="/path/to/jev-hf"

mkdir -p runs
JEV_RUN_DIR=$(mktemp -d "$PWD/runs/inference.XXXXXX")
```

The command below uses this checkpoint and output directory. Start a new run
directory when repeating them; existing output files are never overwritten.

### 4. Run inference

Run the bundled Choice request with the backend you installed.

```bash
# Hugging Face
qwen-audio-jev --input examples/choice.json --output "$JEV_RUN_DIR/choice.json"
```

```bash
# FunASR vLLM
qwen-audio-jev --backend vllm --input examples/choice.json --output "$JEV_RUN_DIR/choice-vllm.json"
```

For the base checkpoint with vLLM, see the [tested GPU memory settings](docs/vllm.md#validation-on-one-gpu).
For additional inference patterns, see [batch requests](examples/README.md#batch-requests),
the [Python API](examples/README.md#python), and
[waveform-packet input](examples/README.md#waveform-packets-in-python).

### FunASR AutoModel

For applications built with FunASR, use `funasr.AutoModel` to load a local Jev
checkpoint and return structured decisions. Follow the
[FunASR installation guide](https://github.com/modelscope/FunASR/blob/8d56c0f5191f7d71ecc5166d819dd6552bac0be1/examples/qwen_audio_jev/README.md#prepare-the-environment-and-checkpoint) and the
[speech-quality calling example](examples/CALLING_EXAMPLES.md#funasr-automodel).
On Tiny CPU, [run all three questions in one batch](https://www.funasr.com/en/docs/qwen-audio-jev.html#run-choice-noul-and-score-with-one-model-load)
with `batch_size=3` to load the weights once.

[Environment](docs/environment.md) · [HF Models and Loading](docs/huggingface.md) ·
[Third-Party Notices](THIRD_PARTY_NOTICES.md)

## Roadmap

- [x] Release the model inference interfaces, HF loading, CLI, and Python API.
- [x] Support streaming VAD and rolling SNR, with file and waveform-packet examples.
- [x] Publish task demos, benchmark summaries, and audio provenance.
- [ ] Extend non-streaming understanding and decision capabilities to longer audio.
- [ ] Expand streaming decisions to support more general audio understanding and decision tasks.

## Citation

```bibtex
@misc{chen2026qwenaudiojev,
  title         = {{Qwen-Audio-Jev}: A Unified Interface for Audio Decisions},
  author        = {Daren Chen and Guoguo Chen and Peixin Chen and Xie Chen and
                   Yanni Chen and Zhigao Chen and Zhiyun Fan and Ying Fang and
                   Zhifu Gao and Qing Gu and Jiajun He and Yunjie Ji and
                   Kangqi Jing and Jingbei Li and Xiangang Li and Yalin Li and
                   Zengxi Li and Baiji Liu and Yaming Liu and Ying Liu and
                   Zhaoci Liu and Yexin Lu and Yiping Peng and Yuezhang Peng and Zhendong Peng and
                   Yu Pu and Yang Shi and Xin Shu and Xingchen Song and Biao Tian and
                   Xiaoyu Tian and Peiyao Wang and
                   Tianzi Wang and Wupeng Wang and Yuzhong Wu and Yunchong Xiao and
                   Menglong Xu and Nan Yang and Jianwei Yu and Jixing Yu and
                   Renjie Yu and Shimin Zhang and Sitong Zhao and Ruichen Zheng and Guangdong Zhou},
  year          = {2026},
  eprint        = {2610.21614},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SD},
  doi           = {10.48550/arXiv.2610.21614},
  url           = {https://arxiv.org/abs/2610.21614}
}
```
