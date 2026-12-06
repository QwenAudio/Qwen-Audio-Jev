# Serve Jev-Tiny over HTTP with Flide

Flide is a community-maintained GPU server for audio decisions. This walkthrough sends the repository's full-clip Choice, Noul and Score examples to a local Jev-Tiny server. It was tested on one NVIDIA L20Z with Python 3.12, CUDA 13.0 PyTorch wheels and FFmpeg 7.1.1. [Flide 0.2.3 source](https://github.com/OmniJev/Flide/tree/v0.2.3) · [Comparison with the native HF backend](https://github.com/QwenAudio/Qwen-Audio-Jev/issues/29#issuecomment-7462537875)

## Start the server

From a Jev checkout on Linux, set `JEV_CHECKPOINT` to the absolute path of the complete Tiny checkpoint. Have FFmpeg on your PATH and install the server in its own environment. [Tiny checkpoint and file layout](huggingface.md#weight-downloads)

```bash
uv venv --python 3.12 .venv-flide
source .venv-flide/bin/activate
uv pip install 'flide==0.2.3' 'torch==2.14.0' 'torchvision==0.29.0' 'transformers==5.26.0'
```

The NVIDIA wheel directories below let cuDNN find its libraries during encoder graph capture. Leave the server running in this terminal.

```bash
nvidia_libs=$(python - <<'PY'
from pathlib import Path
import sysconfig

root = Path(sysconfig.get_path("purelib")) / "nvidia"
print(":".join(str(path) for path in sorted(root.glob("**/lib"))))
PY
)
export LD_LIBRARY_PATH="${nvidia_libs}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
flide serve --model "$JEV_CHECKPOINT" --host 127.0.0.1
```

## Send the three examples

In a second terminal at the checkout root, run this standard-library client. It sends the original WAV bytes, question IDs, audio roles, criteria and optional score values to `/v1/systemone`.

```bash
python - examples/choice.json examples/noul.json examples/score.json <<'PY'
import base64
import json
from pathlib import Path
import sys
from urllib.request import Request, urlopen

for filename in sys.argv[1:]:
    path = Path(filename)
    spec = json.loads(path.read_text())
    qid = spec["question_id"]
    question = {"type": spec["task"], "instructions": spec["question"], "criteria": spec["criteria"]}
    if "score_values" in spec:
        question["score_values"] = spec["score_values"]

    audio = []
    for clip in spec["audio"]:
        encoded = base64.b64encode((path.parent / clip).read_bytes()).decode("ascii")
        audio.append("data:audio/wav;base64," + encoded)
    payload = {"questions": {qid: question}, "audio": audio, "audio_roles": spec["audio_roles"]}
    request = Request("http://127.0.0.1:8000/v1/systemone", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=120) as response:
        result = json.load(response)
    print(qid, result["answers"][qid])
    if "score_values" in spec:
        print("mapped score", result["meta"]["mapped_scores"][qid])
PY
```

On the test GPU, the ten-way instrument example selected `bass` (0.997963). The two-clip same-speaker example returned 0.996925. Speech quality had an expected level of 3.125336 on indices 0–4 and a mapped score of 4.125336 on the supplied 1–5 scale.
