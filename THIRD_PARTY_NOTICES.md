# Third-party components

Qwen-Audio-Jev Contributors hold the copyright to the project's original
application code and modifications, distributed under the [MIT License](LICENSE).
The upstream code and external packages below retain their own licenses,
copyright notices, and attribution.

The machine-readable [component inventory](third_party/components.json) records
each component's role, delivery method, public license reference and SHA256 of
each listed license file. License texts are kept with the bundled frontend
source or in [third_party/licenses](third_party/licenses). The inventory
identifies the upstream source for each license.

## Bundled source

The official HuggingFace entry point uses Transformers' native Qwen3.5-MoE
implementation and plain PyTorch audio modules. The audio modules in
`src/qwen_audio_jev/hf/audio_jev.py` are adapted from Megatron-based
audio encoder and adaptor sources and retain their NVIDIA notices and applicable terms.
The HF profile requires Transformers 5.3.0 or later. Current inference dependencies and
installation steps are specified in `requirements/hf.txt` and the dependency guide.

| Component | Included material | License and attribution |
| --- | --- | --- |
| NVIDIA Megatron-LM / Megatron Core | Audio encoder and adaptor code adapted in `src/qwen_audio_jev/hf/audio_jev.py` | [Upstream license](third_party/licenses/megatron-runtime/LICENSE) and original file-level notices. The licensing reference is the public Core 0.10.0 release. |
| FunASR | Selected audio decoding and frontend code in `third_party/runtime/FunASR` | [Upstream MIT license](third_party/runtime/FunASR/LICENSE), original file notices and [upstream acknowledgments](third_party/runtime/FunASR/Acknowledge.md). |
| OpenAI Whisper | Selected audio constants and mel filter loading code. The HF model package supplies `mel_filters.npz`. | [MIT license](third_party/runtime/FunASR/funasr/models/sense_voice/whisper_lib/LICENSE). |

Modified frontend files carry modification notices. The
[change record](third_party/runtime/portability_changes.json) describes the edits,
and the [source manifest](third_party/runtime/source_manifest.json) records the
published files and their SHA256 checksums.

## External dependencies

These packages are installed into the user's environment. They are not vendored
as Python packages or binary wheels in this source distribution. Exact frontend
pins and installation steps are in the requirements files and dependency guide;
CUDA extension license references below do not establish binary ABI
compatibility.

| Component | License material |
| --- | --- |
| PyYAML | [MIT](third_party/licenses/pyyaml/LICENSE) |
| PyTorch | [BSD-3-Clause and complete distribution third-party notices](third_party/licenses/torch/LICENSE) |
| TorchAudio | [BSD-2-Clause](third_party/licenses/torchaudio/LICENSE) |
| Transformers | [Apache-2.0](third_party/licenses/transformers/LICENSE) |
| NumPy | [BSD-3-Clause](third_party/licenses/numpy/LICENSE.txt) and [bundled-source notices](third_party/licenses/numpy/LICENSES_bundled.txt) |
| SoundFile | [BSD-3-Clause](third_party/licenses/soundfile/LICENSE) |
| libsndfile | [LGPL-2.1-or-later](third_party/licenses/libsndfile/COPYING). A SoundFile binary wheel may bundle this native library; retain the license and version information supplied with the selected wheel or system package. |
| regex | [Original Apache-2.0 license and CNRI attribution](third_party/licenses/regex/LICENSE.txt), plus the [complete CNRI Python license text](third_party/licenses/regex/CNRI-Python.txt) |
| tqdm | [Original attribution and MIT terms](third_party/licenses/tqdm/LICENCE), plus the [complete MPL-2.0 text](third_party/licenses/tqdm/MPL-2.0.txt) |
| einops | [MIT](third_party/licenses/einops/LICENSE) |
| packaging | [License selection](third_party/licenses/packaging/LICENSE): [Apache-2.0](third_party/licenses/packaging/LICENSE.APACHE) or [BSD-2-Clause](third_party/licenses/packaging/LICENSE.BSD) |
| psutil | [BSD-3-Clause](third_party/licenses/psutil/LICENSE) |
| causal-conv1d | [BSD-3-Clause](third_party/licenses/causal-conv1d/LICENSE) |
| Flash Linear Attention | [MIT](third_party/licenses/fla/LICENSE) |
| Triton | [MIT](third_party/licenses/triton/LICENSE) |
| setuptools (build dependency) | [MIT](third_party/licenses/setuptools/LICENSE) |
| FFmpeg (system executable) | [Upstream licensing document](third_party/licenses/ffmpeg/LICENSE.md) and complete [LGPL-2.1](third_party/licenses/ffmpeg/COPYING.LGPLv2.1), [LGPL-3.0](third_party/licenses/ffmpeg/COPYING.LGPLv3), [GPL-2.0](third_party/licenses/ffmpeg/COPYING.GPLv2) and [GPL-3.0](third_party/licenses/ffmpeg/COPYING.GPLv3) texts. Applicable terms depend on the selected executable's build configuration; no executable is bundled. |

Installed distributions can include further dependencies and native libraries.
Their shipped license files remain authoritative for those distributions; this
inventory covers the direct application/frontend/model components and bundled
source, rather than claiming to be an SBOM for every possible user
environment. NVIDIA drivers, CUDA toolkit and other system components are
obtained separately under their respective vendor terms.

## Model packages and example audio

Hugging Face model packages supply weights, tokenizer files, and mel filters
under their accompanying licenses and notices. The public example clips are
distributed under CC BY 4.0. See the [example audio attribution](examples/AUDIO_ATTRIBUTION.md)
for the source datasets, sample identifiers, and authors.
