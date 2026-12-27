# HF Dependency Installation

This setup installs the default Hugging Face backend with Transformers 5.3.0 or later.
For `--backend vllm`, use the separate [FunASR vLLM installation](vllm.md#installation),
which includes optional constraints for reproducing the GPU example.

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

If Transformers 5.3.x and Hugging Face `kernels` are already installed,
the installer requests `kernels<0.15`. Transformers 5.3.0 can fail at import
with `Either a revision or a version must be specified` when paired with
kernels 0.15 or 0.16. For this specific combination, use an isolated environment
or install `python -m pip install 'kernels<0.15'` in that environment.

From a checkout with matching PyTorch and TorchAudio builds, run:

```bash
python -m pip install '.[hf]'
python -m pip check
```

The HF extra and `requirements/hf.txt` use minimum versions. To reproduce the
original direct dependencies in a separate environment, add
`-c requirements/hf-reference.txt` to the install command. FLA and causal-conv1d
are optional accelerators. Transformers falls back to PyTorch when they are unavailable.

To preview the binary constraints or install into an editable checkout, run:

```bash
python -m pip install -e .
python scripts/install_dependencies.py --profile hf
python scripts/install_dependencies.py --profile hf --install
```

If system FFmpeg is unavailable, the setup script uses the binary bundled with
imageio-ffmpeg.

## Install from a wheel

Download the wheel and `SHA256SUMS` from the [SDK releases](https://github.com/QwenAudio/Qwen-Audio-Jev/releases).
Keep only one Jev SDK wheel in the download directory and verify its checksum.
With matching PyTorch and TorchAudio builds installed, run these commands in Bash from that directory.

```bash
wheels=(./qwen_audio_jev-*-py3-none-any.whl)
python -m pip install "${wheels[0]}[hf]"
python -m pip check
```

For the older [SDK 0.6.2](https://github.com/QwenAudio/Qwen-Audio-Jev/releases/tag/sdk-v0.6.2),
use the command on its release page to avoid replacing existing packages with the
versions pinned by that wheel's `[hf]` extra. The native audio reader uses system
FFmpeg when available and otherwise looks for the bundled executable.

[Use FunASR and Jev in one Python process](huggingface.md#transcribe-and-identify-the-language-in-one-process) to transcribe and classify the same recording.

Run the installed CLI on a public recording using the [Speech Commands Choice head](../examples/decision_heads/installed.md#speech-commands) or the [CREMA-D listener-joy Noul head](../examples/decision_heads/installed.md#crema-d-listener-joy). Both examples reuse one original Tiny checkpoint.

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
