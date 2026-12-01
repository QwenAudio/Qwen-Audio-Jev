# Dependency profiles

- `interface.txt` covers the CLI and request validation.
- `hf.txt` covers Hugging Face model inference and audio preprocessing. Install
  a compatible `torch` and `torchaudio` pair before installing this profile.

For FunASR vLLM, use the [vLLM installation](../docs/vllm.md#installation) in
its own environment. The version pins in `hf.txt` target the default HF backend.

Run `python scripts/install_dependencies.py --profile hf` to inspect the plan
and add `--install` to execute it. The HF installer constrains the existing
Torch, TorchAudio and Triton versions and runs `pip check` after installation.

See [installation instructions](../docs/dependencies.md) and
[third-party notices](../THIRD_PARTY_NOTICES.md).
