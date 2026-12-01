# FunASR vLLM inference

The Jev CLI and Python SDK use the engine in [the FunASR Jev integration](https://github.com/modelscope/FunASR/pull/3989). FunASR loads the audio encoder, adaptor and decision heads from the official checkpoint and runs the Qwen3.5 text backbone through vLLM. Several requests can share one engine.

Install this checkout and a FunASR checkout that includes the Jev branch in `funasr.auto.auto_model_vllm.AutoModelVLLM`. The split integration targets vLLM 0.19.1 and PyTorch 2.10.0. Install the matching Transformers and audio dependencies shown below. Keep FFmpeg on your path and select a single CUDA GPU. Set `JEV_CHECKPOINT` to the complete, local Tiny or base checkpoint.

```sh
python -m pip install "vllm==0.19.1" "transformers==5.5.4" openai-whisper
python -m pip install "funasr @ git+https://github.com/modelscope/FunASR.git@bc715fb9aa291dc33216f7d4b90f9ae688828ce3"
python -m pip install -e /path/to/Qwen-Audio-Jev
qwen-audio-jev --backend vllm --input examples/choice.json
qwen-audio-jev --backend vllm --batch examples/batch.jsonl --output decisions.jsonl
```

From the root of this repository, the same request can be passed to the SDK or directly to FunASR.

```python
import json
import os
from pathlib import Path

from qwen_audio_jev import JevVLLMModel

if __name__ == "__main__":
    examples = Path("examples")
    request = json.loads((examples / "choice.json").read_text())
    model = JevVLLMModel(os.environ["JEV_CHECKPOINT"])
    response = model.infer(request, base_dir=examples)
    print(response["answers"][request["question_id"]])
```

For the FunASR entry point, pass the same local checkpoint to `AutoModelVLLM`. The optional `jev_base_dir` resolves relative audio paths. FunASR returns one record per request containing its key and the official decision response.

```python
import json
import os
from pathlib import Path

from funasr.auto.auto_model_vllm import AutoModelVLLM

if __name__ == "__main__":
    examples = Path("examples")
    request = json.loads((examples / "choice.json").read_text())
    engine = AutoModelVLLM(model=os.environ["JEV_CHECKPOINT"], max_model_len=2048)
    rows = engine.generate(inputs=[request], jev_base_dir=examples)
    print(rows[0]["decision"]["answers"][request["question_id"]])
```

Choice, Noul and Score use the released Jev decision heads. The Tiny streaming-file format produces one decision per 160 ms chunk. See the [official examples](../examples/README.md) for request fields, supported variants and handling of the last chunk.


## Validation on one GPU

On a single L20Z with 81,559 MiB of device memory, the FunASR split engine ran the official Tiny and base examples with `max_model_len=2048` and `max_num_seqs=2`. The vLLM GPU memory fractions were 0.30 for Tiny and 0.88 for the base model. The prepared base text weights use 63.61 GiB of additional cache space.

For the base checkpoint, select it via `JEV_CHECKPOINT` and allow the engine to use the tested GPU memory fraction.

```sh
qwen-audio-jev --backend vllm --gpu-memory-utilization 0.88 --batch examples/batch.jsonl --output base-decisions.jsonl
```

In Python, use `JevVLLMModel(os.environ["JEV_CHECKPOINT"], gpu_memory_utilization=0.88, max_num_seqs=2)`.

The default `reference` precision mode uses the released model’s accumulation
and rounding order inside the vLLM worker. Requests can share a scheduled
batch. Each text prefix is evaluated in full, with its own attention and expert
reductions. If your CUDA environment forces TF32 via
`TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`, unset that variable before starting
Python.

Across the nine published requests, single-request and two-request batches
each matched the release reference at all 126 decision positions. The complete
decoder inputs, BF16 decision hidden states, three raw logit tensors and final
JSON responses matched exactly on the tested L20Z. The full model returned
3.61118 for the expected index in the score example.

For optimized vLLM attention and fused expert kernels, pass
`--vllm-precision native` on the CLI or `jev_precision="native"` in the SDK.
This mode shares the reference mode’s checkpoint cache and input format.
Its raw logits, probabilities and expected scores can vary with batch formation.
