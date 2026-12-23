# HF Models and Loading

`JevForAudioDecision` extends Hugging Face `PreTrainedModel`. It includes an
audio encoder, an adaptor, a native Qwen3.5 backbone from Transformers,
and the Choice, Noul, and Score decision heads. Qwen-Audio-3.1-Jev uses a mixture-of-experts
(MoE) language model, while Qwen-Audio-3.1-Jev-Tiny uses a dense language model.
`JevProcessor` prepares the audio and question, and the model returns logits
for the three decision heads.

To ask a custom question using Transformers directly, run the [Tiny CPU example](#ask-your-own-questions-with-the-transformers-decision-pipeline).
For the native Python API or CLI, install the [SDK wheel with its Hugging Face dependencies](dependencies.md#install-from-a-wheel).

## Weight Downloads

| Variant | Weights |
| --- | --- |
| Qwen-Audio-3.1-Jev | [FunAudioLLM/Qwen-Audio-3.1-Jev](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev) |
| Qwen-Audio-3.1-Jev-Tiny | [FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny) |

The FunASR vLLM backend reads these same checkpoints. Download the complete
directory for your chosen variant, then follow the [vLLM installation and examples](vllm.md).

### Task-specific Tiny weights

Choose an adaptation if its question and labels match your application. For other questions, start with one of the original checkpoints above.

| Task | What to download | Run it |
| --- | --- | --- |
| Ten environmental sound classes | [ESC-10 full checkpoint](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-ESC10) | [Transformers audio-classification pipeline](#classify-environmental-sounds-with-transformers) |
| Ten English commands, other words and background sound | [Speech Commands full checkpoint](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-Speech-Commands) | [Compare your recording in the browser](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev?demo=command-unknown) |
| Fraction of audio-only listeners who would label a delivery happy | [CREMA-D Noul head and scoring script](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-CREMA-D-Listener-Joy) | [Compare both heads on the same recording](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev?demo=listener-joy) |
| Fourteen English banking intents | [MInDS-14 Choice head](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-MInDS14-en-US) (131,392 bytes, for the original Tiny model) | [Listen and compare both heads](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev?demo=minds14-banking) · [Run the head with ONNX on CPU](tiny-onnx.md#use-a-fine-tuned-decision-head) |
| Listener-rated telephone speech quality on a 1–5 scale | [NISQA Live Score head](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-NISQA-Live) (20,692 bytes, for the original Tiny checkpoint) | [Score a recording](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-NISQA-Live#score-a-recording-on-cpu) · [Reproduce the held-out evaluation](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-NISQA-Live/blob/44048dff53a161e25160577a0824bc8c2974e3dd/study/README.md) |

Have a portable head ZIP? [Compare the original and fine-tuned answers locally](../examples/decision_heads/README.md#compare-a-portable-zip-on-cpu) on CPU without uploading a recording. [中文步骤](../examples/decision_heads/README.zh-CN.md)

The listener-vote head is 2,234 bytes and requires the pinned original Tiny weights listed in its model card. The card includes a CPU scoring command. [Training recipes](../finetune/README.md)

### Checkpoint Directory

Both variants use a complete HF Jev directory with `config.json`, tokenizer
files, and `mel_filters.npz`. Weights can be stored in a single
`model.safetensors` file or in shards listed in
`model.safetensors.index.json`. If the model publisher includes
`HF_EXPORT_COMPLETE.json`, native CLI inference checks the size and SHA256 of
every listed file except the root model card (`README.md`). The publisher can
edit that card after export. When publishing a v1 receipt, include all model
and processor assets and omit `README.md` so older CLI versions can also load
the checkpoint after a card update.

Both variants use decision-only checkpoints containing the audio encoder,
adaptor, language decoder, and Choice / Noul / Score heads. AR text output
weights (`lm_head` / `output_layer`) are excluded. The loader does not create
replacement AR heads, and no `ar_head_removed` configuration flag is required.

Loading with standard `AutoModel` requires the model and configuration code
referenced by `auto_map` in the checkpoint. Loading with the repository's
`JevForAudioDecision` uses the model implementation from this checkout.

### Load Qwen-Audio-3.1-Jev or Qwen-Audio-3.1-Jev-Tiny

Point `--checkpoint` to the appropriate checkpoint directory. Use
`--variant` to check that the checkpoint matches the requested variant.
You can also set the directory with `JEV_CHECKPOINT`. If you omit
`--variant`, the loader reads the variant from the checkpoint configuration.
Use `--variant qwen-audio-3.1-jev` for Qwen-Audio-3.1-Jev or
`--variant qwen-audio-3.1-jev-tiny` for Qwen-Audio-3.1-Jev-Tiny.
The loader also recognizes checkpoint architecture keys `base` and `tiny`.
Use weights and a tokenizer trained for the system/request → user/audio/`<decide>`
layout. Older prompt checkpoints require their matching inference code; changing
only the tokenizer does not migrate a model.
For the GPU examples below, [select one GPU](environment.md#select-one-gpu) before launching the CLI.

```bash
qwen-audio-jev \
  --variant qwen-audio-3.1-jev --checkpoint /path/to/jev-base-hf \
  --input /path/to/request.json --output output-base.json

qwen-audio-jev \
  --variant qwen-audio-3.1-jev-tiny --checkpoint /path/to/jev-tiny-hf \
  --input /path/to/request.json --output output-tiny.json
```

The Python API accepts the same request:

```python
import json
from pathlib import Path

from qwen_audio_jev import JevModel

path = Path("/path/to/request.json")
request = json.loads(path.read_text(encoding="utf-8"))

base = JevModel(checkpoint="/path/to/jev-base-hf", variant="qwen-audio-3.1-jev")
base_result = base.infer(request, base_dir=path.parent)

tiny = JevModel(checkpoint="/path/to/jev-tiny-hf", variant="qwen-audio-3.1-jev-tiny")
tiny_result = tiny.infer(request, base_dir=path.parent)
```

See [Inference Environments and Model Weights](environment.md) for BF16 weight sizes and
[Input and Output](input-output.md) for request fields.

## Ask your own questions with the Transformers decision pipeline

The original Tiny checkpoint accepts Choice, Noul and Score questions through its custom decision pipeline. This example was tested with Python 3.12, PyTorch 2.10.0 and Transformers 5.26.0. Keep compatible packages already installed and put FFmpeg on your PATH. Review the code at the specified model revision before enabling `trust_remote_code`.

```bash
python -m pip install torch "transformers>=5.3.0"
python -m pip check
```

The example fetches a five-second ESC-50 recording of sea waves by ikbenraar (CC BY). Transformers downloads and caches the pinned Tiny checkpoint on the first run. [Recording credit and license](https://github.com/karolpiczak/ESC-50/blob/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/LICENSE#L510)

```python
from urllib.request import urlopen

import torch
from transformers import pipeline

url = (
    "https://raw.githubusercontent.com/karolpiczak/ESC-50/"
    "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/audio/5-200461-A-11.wav"
)
with urlopen(url) as source:
    audio = source.read()

decide = pipeline(
    "decision",
    model="FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny",
    revision="7f2287fa927c0194cec8021a95de9d4489517683",
    trust_remote_code=True,
    device="cpu",
    dtype=torch.float32,
)
answers = decide({
    "state": {"audio": [{"id": "audio_0", "role": "input"}]},
    "assets": {"audio_0": audio},
    "questions": {
        "source": {"type": "choice", "instructions": "Which sound is most prominent in audio_0?",
                   "criteria": {"sea waves": "sea waves", "dog": "dog"}},
        "speech": {"type": "noul", "instructions": "Does audio_0 contain speech?"},
        "waves": {"type": "score", "instructions": "How prominent are the sea waves in audio_0?",
                  "criteria": ["absent", "in the background", "in the foreground"]},
    },
})
print(answers["source"]["probabilities"])
print(answers["speech"]["noul"])
print(answers["waves"]["score"])
```

On a float32 CPU run, Choice assigned **0.9981** to sea waves, Noul estimated **0.2156** for speech, and Score returned **1.3620** on the 0–2 scale. Score is the probability-weighted index of the levels in the order supplied. Each question uses its own forward pass.

For your own recording, replace `audio` in `assets` with a local WAV path and edit the questions and criteria. The Tiny model card describes how to compare two recordings. The Base model card gives the corresponding GPU setup. [Tiny model card](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny#ask-choice-noul-and-score-questions-with-transformers) · [Base model card](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev#ask-choice-noul-and-score-questions-with-transformers)

## Classify environmental sounds with Transformers

The fine-tuned ESC-10 checkpoint accepts a recording directly through the
Transformers audio classification pipeline. Its training question and ten sound
labels are fixed. Use the CPU dependencies above and point the pipeline at a local
recording. The ESC-10 example was also tested with Transformers 5.3.0.

```python
from transformers import pipeline

classify = pipeline(
    "audio-classification",
    model="FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-ESC10",
    trust_remote_code=True,
    device=-1,
    dtype="float32",
)
print(classify("recording.wav", top_k=3))
```

Each result contains a label and its probability. Use `top_k=None` for all ten.
The [model card](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-ESC10#use-transformers-on-a-cpu)
provides a credited sea-waves sample, and the
[FunASR training notebook](../finetune/esc10.ipynb) reproduces the fine-tuning run.

## Using `from_pretrained()`

After installing the repository, load the model and processor directly:

```python
import torch
from qwen_audio_jev import JevForAudioDecision, JevProcessor

checkpoint = "/path/to/jev-base-hf"  # Use /path/to/jev-tiny-hf for Qwen-Audio-3.1-Jev-Tiny.
processor = JevProcessor.from_pretrained(checkpoint)
model = JevForAudioDecision.from_pretrained(
    checkpoint, dtype=torch.bfloat16, device_map={"": "cuda:0"},
)
inputs = processor("/path/to/request.json").to("cuda:0")
with torch.inference_mode():
    output = model(**inputs)
```

`output.choice_logits`, `output.noul_logits`, and `output.score_logits`
correspond to the three decision heads. For structured JSON with probabilities
and score mappings, use `JevModel.predict()` as shown in the
[Python example](../examples/README.md#python) or use the CLI.

## Transcribe and identify the language in one process

FunASR transcribes the speech. Jev-Tiny scores the same recording against three candidate languages. Both models run on CPU in one Python process with [SDK 0.6.1 or later](dependencies.md#install-from-a-wheel) or a checkout containing [#138](https://github.com/QwenAudio/Qwen-Audio-Jev/pull/138). If SDK 0.6.0 has already loaded the audio frontend, upgrade and restart the Python process or notebook kernel.

Start in the repository root with the native SDK and its `hf` dependencies installed. Install FunASR in that environment and point the variables at local model directories. The example uses [Paraformer](https://modelscope.cn/models/iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch) and the [original Tiny checkpoint](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/tree/63057b786f90c0faf5a98ffaa285e05c9bb76a5d).

```bash
python -m pip install funasr
python -m pip check
export ASR_CHECKPOINT=/path/to/paraformer
export JEV_CHECKPOINT=/path/to/jev-tiny
```

```python
import os

import soundfile as sf
import torch
from funasr import AutoModel
from qwen_audio_jev import JevForAudioDecision, JevProcessor

clip = "examples/audios/tasks/601158e75e991eeff3dface8.wav"
samples, rate = sf.read(clip, dtype="float32")
assert rate == 16000 and samples.ndim == 1
asr = AutoModel(model=os.environ["ASR_CHECKPOINT"], device="cpu", ncpu=2, disable_update=True)
print(asr.generate(input=samples)[0]["text"])

checkpoint = os.environ["JEV_CHECKPOINT"]
processor = JevProcessor.from_pretrained(checkpoint)
model = JevForAudioDecision.from_pretrained(checkpoint, dtype=torch.float32, local_files_only=True)
labels = ["English", "French", "Mandarin Chinese"]
inputs = processor({
    "task": "choice",
    "question": "Which language is spoken in audio_0?",
    "criteria": dict.fromkeys(labels),
    "audio": [clip],
})
with torch.inference_mode():
    probabilities = model(**inputs).choice_logits[0, :len(labels)].softmax(-1)
print(dict(zip(labels, probabilities.tolist())))
```

On the [bundled recording](../examples/audios/tasks/601158e75e991eeff3dface8.wav), Paraformer returned “这并不是告别这是一个篇章的结束也是新篇章的开始” with spaces between characters. Tiny gave Mandarin Chinese a probability of 0.821 among the three choices. A recording in a different language still gets one of these three labels. Replace `clip` with a 16 kHz mono WAV to try your own recording.

## Loading with `AutoModel`

If the checkpoint includes its model and configuration code, you can use
the standard Hugging Face interface:

```python
from transformers import AutoModel
import torch

model = AutoModel.from_pretrained(
    "/path/to/jev-tiny-hf", trust_remote_code=True,  # Use /path/to/jev-base-hf for Qwen-Audio-3.1-Jev.
    dtype=torch.bfloat16, device_map={"": "cuda:0"}, local_files_only=True,
)
```

Load model code from sources you trust. The loader validates all parameters,
freezes them, and sets evaluation mode. Run forward passes with gradients
disabled and one question per request. Keep the allocated device visible and
use `cuda:0` in the single-device map, regardless of its host GPU number.

The model reads the hidden state of `<decide>` at the end of the User audio
message for its decision. Qwen-Audio-3.1-Jev-Tiny streaming reads each `<decide_streaming>` state;
see [Streaming](streaming.md). The response protocol maps Score outputs to the requested scale.
See [Input and Output](input-output.md) for the formula.

## Dependencies

Follow [HF Dependency Installation](dependencies.md) to set up PyTorch,
TorchAudio, Transformers, Accelerate, Safetensors, and the audio frontend.
FLA and causal-conv1d are optional. PyTorch provides the fallback implementation.
BF16 results can vary across kernels.
