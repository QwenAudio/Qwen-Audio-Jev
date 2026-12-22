# Inference Environments and Model Weights

Both GPU backends read the same complete Hugging Face checkpoint and use one
visible BF16-capable CUDA GPU. The native HF backend also runs Jev-Tiny on CPU.

| Backend | GPU environment | Setup |
| --- | --- | --- |
| Hugging Face (CLI default) | Linux, Python 3.10–3.12, matching CUDA builds of PyTorch and TorchAudio, Transformers 5.3.0 or later | [HF dependency installation](dependencies.md) |
| FunASR vLLM | Tested on Linux with Python 3.12, PyTorch and TorchAudio 2.10.0, vLLM 0.19.1 and Transformers 5.5.4 | [vLLM installation and cache](vllm.md#installation) |

For Jev-Tiny community runtimes, see [ONNX Runtime on CPU](tiny-onnx.md), [MLX on an Apple GPU](tiny-mlx.md) and [C++ with GGUF on CPU](tiny-cpu-gguf.md). To call Tiny from a local HTTP client, see the [Flide GPU server example](flide.md).

The HF reference environment used x86_64 Linux and Python 3.12. Transformers
5.3.0 requires PyTorch 2.4 or later.

## Run Jev-Tiny on CPU

Start in a Qwen-Audio-Jev checkout on Linux x86-64 with Python 3.10–3.12.
Use the same virtual environment for the CPU builds of
PyTorch and TorchAudio and the Jev SDK. If your environment already has a matching pair, skip to `python -m pip install '.[hf]'`.
The worker runs in float32. A
five-second clip used about 6.4 GiB of process memory in a two-core Linux run.

```bash
python -m venv .venv-cpu
source .venv-cpu/bin/activate
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
python -m pip install '.[hf]'
```

The native audio reader uses FFmpeg from your PATH when available. Otherwise
it uses the executable supplied by the `imageio-ffmpeg` wheel.

Stop and fix any setup error before continuing. Installing the SDK does not
install model weights. If you already have a complete Tiny snapshot, replace
the example path below with its absolute directory (the one containing
`config.json`, the tokenizer, export manifest and safetensors weights):

```bash
export JEV_CHECKPOINT="/absolute/path/to/your/jev-tiny"
```

Otherwise, **only if you want to download the official weights**, use the
following alternative. It contacts the Hub and writes to the local directory:

```bash
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny \
  --revision 63057b786f90c0faf5a98ffaa285e05c9bb76a5d \
  --local-dir "$PWD/checkpoints/jev-tiny-63057b7" && \
  export JEV_CHECKPOINT="$PWD/checkpoints/jev-tiny-63057b7"
```

After a successful setup, the local snapshot, installed dependencies and
bundled WAV are enough to [produce and read a language decision](../examples/TASKS.md#identify-the-language-of-one-clip-on-cpu)
without a network connection. Select `--backend hf --gpus 0`: omitting
`--gpus 0` selects a GPU by default. This CPU path is for Tiny, not the
35B-A3B model or the vLLM backend.

In Python use `JevModel(checkpoint=checkpoint, gpus=0).predict(...)` with the
same audio, question and criteria as on GPU. The CLI also accepts
`qwen-audio-jev --gpus 0 --checkpoint "$JEV_CHECKPOINT" --input examples/choice.json`.
CPU and GPU probabilities can differ because they use different precision.

## BF16 Weight Sizes

| Variant | BF16 weight size |
| --- | ---: |
| Qwen-Audio-3.1-Jev (35B-A3B) | Approximately 64.9 GiB |
| Qwen-Audio-3.1-Jev-Tiny (0.8B language backbone) | Approximately 1.73 GiB |

These sizes exclude the AR text output head, which is absent from both variants.
Inference also uses GPU memory for audio features, intermediate activations,
and runtime allocations. Actual usage depends on audio duration and sequence length.

## Select one GPU

On a cluster or in a container, keep the GPU visibility set by the scheduler
or container runtime. On a self-managed machine with several GPUs, first select
one you are authorized to use in your shell (for example, `export CUDA_VISIBLE_DEVICES=3`
only if host GPU 3 is yours). The GPU backend needs one BF16-capable CUDA GPU.
Tiny CPU users can skip this section.

Before starting the GPU CLI, check what the same Python environment sees:

```bash
python - <<'PY'
import torch

count = torch.cuda.device_count()
if count != 1:
    raise SystemExit(f"Expected one visible CUDA GPU; found {count}. Check your allocation.")
print("cuda:0:", torch.cuda.get_device_name(0))
PY
```

This only checks visibility; it does not load weights or test BF16 inference.

```bash
export JEV_CHECKPOINT=/path/to/jev-hf
```

The single visible GPU is addressed by the process as
`cuda:0`. The CLI and Python API support single-GPU inference. Use an explicit
single-device map when loading the model directly.

See [HF Models and Loading](huggingface.md) for the Qwen-Audio-3.1-Jev and Qwen-Audio-3.1-Jev-Tiny download
links and checkpoint layout. Prepare the complete checkpoint directory
for your chosen variant before running inference.

The SDK wheel includes the native HF audio frontend. The vLLM backend loads the installed FunASR
engine and caches an extracted copy of the text backbone. Both use the tokenizer
and mel filters from the checkpoint. Start with a local WAV file. Compressed
audio formats require FFmpeg. Keep private audio and requests out of source control.
