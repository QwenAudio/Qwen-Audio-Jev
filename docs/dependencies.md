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
