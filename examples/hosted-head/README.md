# Compare a fine-tuned Jev-Tiny head from JavaScript

Send a head ZIP and a recording to the [official Space](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev?demo=nisqa-live-score) to get the original and fine-tuned answers as JSON. The Space runs Tiny on CPU. The client needs internet access and uploads the selected files to the Space.

## Try a telephone quality rating in Node.js

Start in the repository root with Node.js 22 or later.

```sh
cd examples/hosted-head
npm ci
node compare.mjs
```

The example downloads the published NISQA head and one recording, `c02_f3.wav`, then asks both heads to rate the same audio. On the 1–5 scale, the original Tiny returned **4.874**, the fine-tuned head **3.287**, and 24 listeners gave a mean of **1.375**. For the same clip, `adapted.score` is 2.287 on the zero-based 0–4 index. These values describe one noisy clip. The [model card](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-NISQA-Live) gives the held-out evaluation and the [recording credits](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev/blob/b9528ed86387625a667e79d05f845dc800774138/examples/AUDIO_ATTRIBUTION.md#nisqa-listener-comparison) identify the source.

To compare a head exported by the [FunASR CPU training notebook](../../finetune/speech_commands_cpu.ipynb), supply the ZIP and your recording. If its template specifies two audio roles, supply both files in role order.

```sh
node compare.mjs /path/to/head.zip /path/to/recording.wav
node compare.mjs /path/to/pair-head.zip /path/to/reference.wav /path/to/comparison.wav
```

The Space accepts original Tiny head packages of up to 200 KiB and recordings totaling up to 30 seconds. Each package carries its question, task, criteria and optional score scale.

## Read the result

The `/compare_portable_head_json` endpoint returns one object in `result.data[0]`. The example prints that object. `request` contains the packaged question and ordered criteria. `sha256` identifies the head weight file inside the ZIP. Both `original` and `adapted` follow the task’s answer format.

| Task | Fields to read |
| --- | --- |
| Choice | `choice` is the winning candidate. `probabilities` maps candidate names to probabilities. |
| Noul | `noul` is the probability that the proposition in the question is true. |
| Score | `probabilities` uses zero-based level keys, and `score` is the expected level index. If the package defines `score_values`, `mapped_score` is the expected rating on that scale. |

## Use files selected in a browser

Open [index.html](index.html) from your checkout in Chrome, or serve it with any static web server. On GitHub you can use **Download raw file** and open the saved HTML. The page loads its JavaScript client from a CDN, so it needs an internet connection. This route works without installing Node.js.

For a first comparison, download the [16 KiB NISQA head ZIP](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev/resolve/b9528ed86387625a667e79d05f845dc800774138/examples/portable/nisqa-live-score.zip?download=true) and the [noisy telephone recording](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev/resolve/b9528ed86387625a667e79d05f845dc800774138/examples/quality/c02_f3.wav?download=true). Select both files and click **Compare heads**. The page displays the complete JSON. You can also reuse its submit handler in your own web app.

In the handler, `handle_file(input.files[0])` uploads a selected file. Pass the head as `package`, the recording as `first`, and either a second recording or `null` as `second`. After prediction, read `result.data[0].adapted` for the fine-tuned answer.

To keep recordings on your machine, [compare the same ZIP on a local CPU](../decision_heads/README.md#compare-a-portable-zip-on-cpu)
using the Python SDK. It returns the same four JSON fields. [中文步骤](../decision_heads/README.zh-CN.md)
