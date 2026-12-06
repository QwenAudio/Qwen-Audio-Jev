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
Model loading and worker startup happen when you run inference.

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

Install matching PyTorch and TorchAudio builds and put FFmpeg on your PATH.
To install the [published SDK wheel](https://github.com/QwenAudio/Qwen-Audio-Jev/releases/tag/sdk-v0.1.0) with the native Hugging Face runtime, run:

```bash
python -m pip install "qwen-audio-jev[hf] @ https://github.com/QwenAudio/Qwen-Audio-Jev/releases/download/sdk-v0.1.0/qwen_audio_jev-0.1.0-py3-none-any.whl#sha256=014557e01f2a8792cfe9c2310ecff6e02e27a4badbd31fb28800eb316ab081be"
```

To transfer the wheel offline, download it and `SHA256SUMS` from the release assets.
To build your own wheel from a checkout, run `python -m pip wheel --no-deps . --wheel-dir dist`.
Install a local copy with `python -m pip install './qwen_audio_jev-0.1.0-py3-none-any.whl[hf]'`.
With a complete Tiny checkpoint and a local WAV, run:

```bash
qwen-audio-jev --gpus 0 --checkpoint "$JEV_CHECKPOINT" --task noul \
  --question 'Does audio_0 contain speech?' --audio recording.wav
```

Set `JEV_CHECKPOINT` to the complete original Tiny checkpoint or a Tiny HF
export from the FunASR recipe. The wheel bundles the audio frontend. Request
artifacts use the system temporary directory by default with a wheel install.
Use `--work-dir` or `JEV_WORK_DIR` to choose another location.
