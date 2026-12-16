# HF Dependency Installation

This setup installs the default Hugging Face backend with Transformers 5.3.0.
For `--backend vllm`, use the separate [FunASR vLLM installation](vllm.md#installation),
which pins Transformers 5.5.4.

Follow the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/)
to install matching PyTorch and TorchAudio builds for your CUDA driver. For Tiny CPU inference, follow the [CPU setup](environment.md#run-jev-tiny-on-cpu). For GPU inference run:

```bash
python scripts/setup_hf.py --venv .venv
source .venv/bin/activate
```

For vendor images with existing pip dependency conflicts, pass
`--allow-existing-conflicts`. The setup script preserves the installed PyTorch,
TorchAudio, and Triton builds and rejects any new dependency conflicts.
If the selected binaries are installed in an active Python virtual environment,
run the setup command from that environment and choose a new directory for
`--venv`. The managed environment installs its own dependencies and reuses the
selected binaries from their original locations. Keep that parent environment
available. To install directly into the activated environment, use the
manual commands below. Model loading and worker startup happen when you run inference.

If your image includes Hugging Face `kernels`, the setup command resolves
`kernels<0.15` inside the Jev environment. Transformers 5.3.0 can fail at
import with `Either a revision or a version must be specified` when paired
with kernels 0.15 or 0.16. Inside a vendor environment you manage manually,
use `python -m pip install -r requirements/hf.txt "kernels<0.15"` when
`python -m pip show kernels` reports an installed version.

`requirements/hf.txt` pins Transformers 5.3.0, Safetensors 0.7.0,
Accelerate 1.12.0, and the audio frontend dependencies. FLA and causal-conv1d
are optional accelerators. Transformers falls back to PyTorch when they are unavailable.

If you manage your own environment, run:

```bash
python -m pip install -e .
python scripts/install_dependencies.py --profile hf --install
```

If system FFmpeg is unavailable, the setup script installs the static binary
from imageio-ffmpeg 0.6.0 in the virtual environment.

## Install from a wheel

Install matching PyTorch and TorchAudio builds. The native audio reader uses
FFmpeg from your PATH when available. Otherwise the `[hf]` extra supplies it
through `imageio-ffmpeg` on supported platforms. The `imageio-ffmpeg` 0.6.0 wheels include
executables for glibc-based Linux (2.17 or newer) on x86-64 and ARM64, macOS Intel and Apple silicon, and
32- and 64-bit x86 Windows. Other platforms can use a system FFmpeg.
To install the [published SDK wheel](https://github.com/QwenAudio/Qwen-Audio-Jev/releases/tag/sdk-v0.6.1) with the native Hugging Face runtime, run:

```bash
python -m pip install "qwen-audio-jev[hf] @ https://github.com/QwenAudio/Qwen-Audio-Jev/releases/download/sdk-v0.6.1/qwen_audio_jev-0.6.1-py3-none-any.whl#sha256=68d9025948720d0dfd96570200264b3cfc913070750c8d5085ee7a27eb8e16f6"
```

[Use FunASR and Jev in one Python process](huggingface.md#transcribe-and-identify-the-language-in-one-process) to transcribe and classify the same recording.

Run the installed CLI on a public recording using the [Speech Commands Choice head](../examples/decision_heads/installed.md#speech-commands) or the [CREMA-D listener-joy Noul head](../examples/decision_heads/installed.md#crema-d-listener-joy). Both examples reuse one original Tiny checkpoint.

To transfer the wheel offline, download it and `SHA256SUMS` from the release assets.
To build your own wheel from a checkout, run `python -m pip wheel --no-deps . --wheel-dir dist`.
Install a local copy with `python -m pip install './qwen_audio_jev-0.6.1-py3-none-any.whl[hf]'`.
With a complete Tiny checkpoint and a local WAV, run:

```bash
qwen-audio-jev --gpus 0 --checkpoint "$JEV_CHECKPOINT" --task noul \
  --question 'Does audio_0 contain speech?' --audio recording.wav
```

Set `JEV_CHECKPOINT` to the complete original Tiny checkpoint or a Tiny HF
export from the FunASR recipe. The wheel bundles the audio frontend. Request
artifacts use the system temporary directory by default with a wheel install.
Use `--work-dir` or `JEV_WORK_DIR` to choose another location.

### Use the training objectives

With PyTorch installed, the wheel exposes the supervised, sampled calibration, and validation objectives in `qwen_audio_jev.training`. For example, evaluate a two-option decision with equal logits and a known reference:

```python
import torch
from qwen_audio_jev.training import calibration_loss, rlcd_loss

logits = torch.tensor([[0.0, 0.0]], requires_grad=True)
question = {"task": "choice", "criteria": ["speech", "music"]}
print(calibration_loss(logits, question, "speech").item())  # 0.5
loss = rlcd_loss(logits, question, "speech", generator=torch.Generator().manual_seed(42))
loss.backward()
```

For full training, resume, and export, the [FunASR recipe](https://github.com/modelscope/FunASR/blob/d7379ad0beb1cbfb848a084b04a27337ac3a943c/examples/qwen_audio_jev/finetune/README.md#calibrate-after-supervised-training) takes `--jev-source` pointing to the [recommended SDK checkout](https://github.com/QwenAudio/Qwen-Audio-Jev/tree/2379a53f6a5fdb6923d1a557ffa0df808fd963b3). The trainer and exporter live in FunASR. The example audio and `benchmark/run.py` and `benchmark/evaluate.py` live in the SDK checkout.
