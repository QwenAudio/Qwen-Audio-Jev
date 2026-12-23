# Run Jev-Tiny on Apple silicon with MLX

The community MLX-VLM runtime runs the original Jev-Tiny checkpoint on the Apple GPU. It supports one- and two-recording decisions and a streaming session for 16 kHz mono waveform packets. This walkthrough was tested on an Apple M4 with MLX-VLM 0.8.3, 16 GB of unified memory, macOS 26.5.1 and Python 3.12. [Upstream Jev implementation](https://github.com/Neywa-Labs/mlx-vlm/tree/v0.8.3/mlx_vlm/models/qwen_audio_jev) · [Original Tiny weights and license](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/tree/63057b786f90c0faf5a98ffaa285e05c9bb76a5d)

## Install and download

From the root of the Jev repository, create an environment for MLX-VLM and download the tested checkpoint.

```bash
python3.12 -m venv .venv-mlx
source .venv-mlx/bin/activate
python -m pip install mlx-vlm huggingface-hub
python -m pip check
export JEV_CHECKPOINT="$(hf download --quiet FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny --revision 63057b786f90c0faf5a98ffaa285e05c9bb76a5d)"
```

## Classify a clip, compare two speakers or rate speech

The following Python reads the question, answer criteria and recording paths from the ordinary SDK examples and calls the MLX runtime. To use your own recordings, change the paths, keeping their order for a two-recording question.

```python
import json
import os
from pathlib import Path

from mlx_vlm import load, predict

model, processor = load(os.environ["JEV_CHECKPOINT"])

for task in ("instrument", "speaker_verification", "quality"):
    source = Path("examples/tasks") / task / "demo.json"
    request = json.loads(source.read_text())
    name = request["question_id"]
    question = {
        "type": request["task"],
        "instructions": request["question"],
        "criteria": request["criteria"],
    }
    if "score_values" in request:
        question["score_values"] = request["score_values"]
    audio = [str((source.parent / f).resolve()) for f in request["audio"]]
    result = predict(model, processor, None, {name: question}, audio=audio,
                     audio_roles=request.get("audio_roles"))
    print(name, result["answers"][name])
```

On the bundled examples, MLX selected **bass** from 11 instruments, gave the speaker pair a same-speaker probability of **0.9961** and returned a mapped quality rating of **4.153/5**. Choice uses `value` for the winning label, Noul uses `probability`, and the mapped rating is in `metadata["mapped_score"]`. These values are specific to the example recordings and prompts.

## Stream waveform packets

Reuse the loaded model and processor. Supply mono, 16 kHz floating-point samples. The example reads the repository's mono 16 kHz, 16-bit PCM WAV in 997-sample packets. A step ends every 2,560 samples (160 ms). At end of input, `finish` can pad a partial step and retain the timestamp of its last real sample.

```python
import wave
import numpy as np
from mlx_vlm.models.qwen_audio_jev import JevStreamingSession

source = Path("examples/tasks/streaming_vad/demo.json")
request = json.loads(source.read_text())
name = request["question_id"]
session = JevStreamingSession(model, processor, name, {
    "type": request["task"], "instructions": request["question"],
})
with wave.open(str(source.parent / request["audio"][0])) as wav:
    assert (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) == (1, 16000, 2)
    while packet := wav.readframes(997):
        samples = np.frombuffer(packet, dtype="<i2").astype(np.float32) / 32768
        for step in session.push(samples):
            print(step["time_seconds"], step["response"]["answers"][name]["probability"])
for step in session.finish(pad_final_chunk=True):
    print(step["time_seconds"], step["response"]["answers"][name]["probability"])
```

The 32-second VAD example produces 200 decisions. The MLX file path and the PyTorch CPU FP32 SDK agreed on **200/200** speech decisions at a threshold of 0.5. Their maximum absolute probability difference across those windows was **0.044**. On a 48,777-sample excerpt, 997-sample packets produced 20 steps including a padded last step at 3.0485625 s. The packet and file paths made the same 20 threshold decisions, with probabilities differing by up to 0.056. Check decision thresholds with the inference path you intend to deploy. [Official streaming guide](streaming.md)
