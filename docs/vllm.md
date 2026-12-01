# FunASR vLLM inference

The Jev CLI and Python SDK use the engine in [the FunASR Jev integration](https://github.com/modelscope/FunASR/pull/3989). FunASR loads the audio encoder, adaptor and decision heads from the official checkpoint and runs the Qwen3.5 text backbone through vLLM. Several requests can share one engine.

Install this checkout and a FunASR checkout that includes the Jev branch in `funasr.auto.auto_model_vllm.AutoModelVLLM`. The split integration targets vLLM 0.19.1 and PyTorch 2.10.0. Install the matching Transformers and audio dependencies shown below. Keep FFmpeg on your path and select a single CUDA GPU. Set `JEV_CHECKPOINT` to the complete, local Tiny or base checkpoint.

```sh
python -m pip install "vllm==0.19.1" "transformers==5.5.4" openai-whisper
python -m pip install "funasr @ git+https://github.com/modelscope/FunASR.git@5421382a6dc96842dc1d887c71f16cc9df1c9917"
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

Across nine official requests and 126 decision positions, the class, binary decision, or most probable score level agreed with the Hugging Face reference throughout. Probabilities, raw logits and expected scores can differ. For the base score example, the reference expected index was 3.61118 and the split engine returned 3.85534. With the three-line CLI batch and default worker scheduling, the same base score index was 3.81954. Separate base engine runs can produce different probability values even with the same requested settings. The verification covered file-based requests, including the Tiny 160 ms format.
