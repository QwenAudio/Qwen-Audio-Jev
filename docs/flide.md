# Serve Jev-Tiny over HTTP with Flide

Run [Jev-Tiny](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny) locally with the community [Flide server](https://github.com/OmniJev/Flide/tree/v0.2.4). Choose [live speech detection or signal quality](#live-audio) for audio arriving over time, or [one request per clip or pair](#send-the-three-examples) for classification, speaker comparison and speech quality.

## Start the server

From a Jev checkout on Linux, set `JEV_CHECKPOINT` to the absolute path of the complete Tiny checkpoint. Have FFmpeg on your PATH and install the server in its own environment. [Tiny checkpoint and file layout](huggingface.md#weight-downloads)

```bash
uv venv --python 3.12 .venv-flide
source .venv-flide/bin/activate
uv pip install flide torch torchvision transformers
uv pip check
```

The reference server used Flide 0.2.4, PyTorch 2.14.0, TorchVision 0.29.0 and Transformers 5.26.0. Install the packages together so the resolver can match the binary wheels.

The NVIDIA wheel directories below let cuDNN find its libraries during encoder graph capture. If startup reports `CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED`, check that you set the library path inside the activated environment before starting Flide. Leave the server running in this terminal.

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

## Live audio

Start the [local server](#start-the-server) first. In a second terminal at the repository root, use FFmpeg to send the bundled speech recording to the [Python client](../examples/flide_live.py) at playback speed. Each line appears as the server answers. Only the server needs the model and GPU dependencies.

```bash
set -o pipefail
ffmpeg -nostdin -v error -re -i examples/audios/noul-reference.wav -ac 1 -ar 16000 -f s16le - | python examples/flide_live.py vad
```

Read `speech_probability` for the probability of speech at that point. The recording contains 56,080 samples. Expect 22 lines, ending at 3.505 seconds. The last decision uses 240 samples of zero padding. The timestamp excludes that padding.

To track changes in signal-to-noise ratio, run the second recording through the same server. Omit `-re` to send the file as fast as the server accepts it.

```bash
set -o pipefail
ffmpeg -nostdin -v error -i examples/audios/score.wav -ac 1 -ar 16000 -f s16le - | python examples/flide_live.py snr
```

Read `expected_snr_level` on a 0–9 scale. The [question](../examples/streaming_snr.json) defines the levels in dB and asks about the preceding 1.28 seconds. A value of 8 is a level on that scale, not an 8 dB measurement.

### Connect your own source

Replace the input path with a recording, or pipe your application's raw signed 16-bit little-endian samples into the client. Use one channel at 16 kHz and omit the WAV header. Close stdin when the recording ends. The client reads one sample ahead so it can mark the final packet even when its length is exactly 160 ms. For a producer that sends a whole packet at once, that sample arrives with the next packet.

Each run uses a fresh `stream_id` and sends only new samples, one request at a time. If the connection breaks or the server forgets a stream, start a new run. Retrying an acknowledged packet can count it twice. See the [live protocol](https://docs.flide.org/models/qwen_audio_jev/#live-streams) for session limits. Live sessions require the GPU server. A Mac can process an already recorded clip with Flide 0.2.4.

### What to expect

On one NVIDIA L20Z with Flide 0.2.4, we compared these live requests with a single streaming request per recording using the same 16 kHz audio. All 22 speech decisions agreed at a 0.5 threshold. Two of the 73 signal-to-noise decisions had a different most likely level. Small changes in probabilities can affect decisions near a threshold. These two examples check data flow and timing. They do not measure accuracy or speed.

## Send the three examples

In a second terminal at the checkout root, run this standard-library client. It sends the original WAV bytes, question IDs, audio roles, criteria and optional score values to `/v1/systemone`.

```bash
python - examples/choice.json examples/noul.json examples/score.json <<'PY'
import base64
import json
from pathlib import Path
import sys
from contextlib import closing
from http.client import HTTPConnection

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
    with closing(HTTPConnection("127.0.0.1", 8000, timeout=120)) as connection:
        connection.request("POST", "/v1/systemone", json.dumps(payload).encode(),
                           headers={"Content-Type": "application/json"})
        with connection.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {response.reason}")
            result = json.load(response)
    print(qid, result["answers"][qid])
    if "score_values" in spec:
        print("mapped score", result["meta"]["mapped_scores"][qid])
PY
```

In the [original Flide 0.2.3 comparison](https://github.com/QwenAudio/Qwen-Audio-Jev/issues/29#issuecomment-7462537875) on one NVIDIA L20Z, the ten-way instrument example selected `bass` (0.997963). The two-clip same-speaker example returned 0.996925. Speech quality had an expected level of 3.125336 on indices 0–4 and a mapped score of 4.125336 on the supplied 1–5 scale.
