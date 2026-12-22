# Dependency profiles

- `interface.txt` covers the CLI and request validation.
- `hf.txt` covers Hugging Face model inference and audio preprocessing. Install
  a compatible `torch` and `torchaudio` pair before installing this profile.

For FunASR vLLM, use the [vLLM installation](../docs/vllm.md#installation) in
its own environment.

The native HF profile accepts compatible versions already installed. In a
clean environment with matching torch and torchaudio builds, you can reproduce
the original direct dependency versions with
`python -m pip install '.[hf]' -c requirements/hf-reference.txt` from the repository root.
The constraints are optional and do not lock transitive dependencies.

Run `python scripts/install_dependencies.py --profile hf` to inspect the plan
and add `--install` to execute it. The HF installer constrains the existing
Torch, TorchAudio and Triton versions and runs `pip check` after installation.

See [installation instructions](../docs/dependencies.md) and
[third-party notices](../THIRD_PARTY_NOTICES.md).
