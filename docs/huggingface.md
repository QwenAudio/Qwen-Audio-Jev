# HF Models and Loading

`JevForAudioDecision` extends Hugging Face `PreTrainedModel`. It includes an
audio encoder, an adaptor, a native Qwen3.5 backbone from Transformers 5.3.0,
and the Choice, Noul, and Score decision heads. Qwen-Audio-3.1-Jev uses a mixture-of-experts
(MoE) language model, while Qwen-Audio-3.1-Jev-Tiny uses a dense language model.
`JevProcessor` prepares the audio and question, and the model returns logits
for the three decision heads.

To use the native Python API or CLI without cloning this repository, install the
[SDK wheel with its Hugging Face dependencies](dependencies.md#install-from-a-wheel).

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

```bash
CUDA_VISIBLE_DEVICES=0 qwen-audio-jev \
  --variant qwen-audio-3.1-jev --checkpoint /path/to/jev-base-hf \
  --input /path/to/request.json --output output-base.json

CUDA_VISIBLE_DEVICES=0 qwen-audio-jev \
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

## Classify environmental sounds with Transformers

The fine-tuned ESC-10 checkpoint accepts a recording directly through the
Transformers audio classification pipeline. Its training question and ten sound
labels are fixed. On a CPU, install PyTorch, Transformers 5.3.0 and FFmpeg,
then point the pipeline at a local recording.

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
disabled and one question per request. To use physical GPU 1, set
`CUDA_VISIBLE_DEVICES=1` and keep `cuda:0` in the device map.

The model reads the hidden state of `<decide>` at the end of the User audio
message for its decision. Qwen-Audio-3.1-Jev-Tiny streaming reads each `<decide_streaming>` state;
see [Streaming](streaming.md). The response protocol maps Score outputs to the requested scale.
See [Input and Output](input-output.md) for the formula.

## Dependencies

Follow [HF Dependency Installation](dependencies.md) to set up PyTorch,
TorchAudio, Transformers, Accelerate, Safetensors, and the audio frontend.
FLA and causal-conv1d are optional. PyTorch provides the fallback implementation.
BF16 results can vary across kernels.
