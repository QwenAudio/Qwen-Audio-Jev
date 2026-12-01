# Inference Environments and Model Weights

Both backends read the same complete local Hugging Face checkpoint and use one
visible BF16-capable CUDA GPU. Choose an environment for the backend you intend to run.

| Backend | GPU environment | Setup |
| --- | --- | --- |
| Hugging Face (CLI default) | Linux, Python 3.10–3.12, matching CUDA builds of PyTorch and TorchAudio, Transformers 5.3.0 | [HF dependency installation](dependencies.md) |
| FunASR vLLM | Tested on Linux with Python 3.12, PyTorch and TorchAudio 2.10.0, vLLM 0.19.1 and Transformers 5.5.4 | [vLLM installation and cache](vllm.md#installation) |

The HF reference environment used x86_64 Linux and Python 3.12. Transformers
5.3.0 requires PyTorch 2.4 or later.

## BF16 Weight Sizes

| Variant | BF16 weight size |
| --- | ---: |
| Qwen-Audio-3.1-Jev (35B-A3B) | Approximately 64.9 GiB |
| Qwen-Audio-3.1-Jev-Tiny (0.8B language backbone) | Approximately 1.73 GiB |

These sizes exclude the AR text output head, which is absent from both variants.
Inference also uses GPU memory for audio features, intermediate activations,
and runtime allocations. Actual usage depends on audio duration and sequence length.

```bash
export CUDA_VISIBLE_DEVICES=0
export JEV_CHECKPOINT=/path/to/jev-hf
```

To use physical GPU 1, set `CUDA_VISIBLE_DEVICES=1`. The process sees it as
`cuda:0`. The CLI and Python API support single-GPU inference. Use an explicit
single-device map when loading the model directly.

See [HF Models and Loading](huggingface.md) for the Qwen-Audio-3.1-Jev and Qwen-Audio-3.1-Jev-Tiny download
links and checkpoint layout. Prepare the complete checkpoint directory
for your chosen variant before running inference.

Keep the source checkout available to the installed SDK. The HF audio frontend
uses the bundled FunASR source. The vLLM backend loads the installed FunASR
engine and caches an extracted copy of the text backbone. Both use the tokenizer
and mel filters from the checkpoint. Start with a local WAV file. Compressed
audio formats require FFmpeg. Keep private audio and requests out of source control.
