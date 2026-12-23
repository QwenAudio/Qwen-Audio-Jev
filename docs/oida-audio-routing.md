# Route a recording with Jev-Tiny and Oída

[Oída](https://github.com/sonicfieldlabs/oida) is a local listening application. In automatic routing mode, its worker asks the original Jev-Tiny two questions before choosing how to process a clip. A Noul decision estimates whether a person is speaking. A Choice decision ranks music, environment, speech, noise and tone. Oída records both answers and the selected route in `oida/audio-route/v1`. [Upstream integration](https://github.com/sonicfieldlabs/oida/pull/42) · [Routing policy](https://github.com/sonicfieldlabs/oida/blob/1833dc88b818695bc9017edc84624ceac7b8451f/oida/audio_decisions.py)

## Start the local worker

This example uses an Apple Silicon Mac with MPS, Python 3.12 and FFmpeg on `PATH`. Start in an empty directory. The first run downloads the original [Tiny checkpoint](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/tree/452b74754c584ac10f33888e222b9a6a21f729d9), whose weights are licensed CC BY-NC-SA 4.0.

```bash
git clone --depth 1 https://github.com/QwenAudio/Qwen-Audio-Jev.git jev
git clone --filter=blob:none --no-checkout https://github.com/sonicfieldlabs/oida.git oida
git -C oida switch --detach 1833dc88b818695bc9017edc84624ceac7b8451f
python3.12 -m venv .venv
.venv/bin/python -m pip install torch torchaudio './jev[hf]'
.venv/bin/python -m pip check
.venv/bin/hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny \
  --revision 452b74754c584ac10f33888e222b9a6a21f729d9 --local-dir tiny
.venv/bin/python oida/scripts/jev_worker.py --checkpoint "$PWD/tiny" \
  --port 5196 --allow-root "$PWD/jev/examples/audios"
```

The original example used [Jev at 470b12b](https://github.com/QwenAudio/Qwen-Audio-Jev/tree/470b12b048efefe750c6a8d18a5b5909d976c3ef) and PyTorch 2.15.0. The commands above use the current SDK and keep the worker and weights fixed.

The worker listens on loopback and accepts absolute file paths under the allowed root. Leave it running. In a second terminal, use the same working directory and check that the worker reports `"ready": true` and `"device": "mps"`.

```bash
curl -fsS http://127.0.0.1:5196/health
```

## Change the route without changing the recording

The client below exercises Oída's routing function with a [LibriSpeech excerpt and an NSynth bass note](../examples/AUDIO_ATTRIBUTION.md). Passing `allow_speech=True` corresponds to Oída's `auto-speech` listening preset. Passing `False` gives the policy used by `auto`.

```bash
OIDA_AUDIO_DECISIONS_URL=http://127.0.0.1:5196 PYTHONPATH="$PWD/oida" .venv/bin/python - <<'PY'
from pathlib import Path
from oida.audio_decisions import decide_route

clips = Path("jev/examples/audios").resolve()
for name, allow_speech in [
    ("noul-reference.wav", True),
    ("noul-reference.wav", False),
    ("choice.wav", False),
]:
    route = decide_route(clips / name, allow_speech=allow_speech, timeout=90)
    if route["status"] != "decided":
        raise RuntimeError(route["reason"])
    answers = route["answers"]
    kind = answers["kind"]["choice"]
    print(name, allow_speech, answers["speech"]["noul"], kind,
          answers["kind"]["probabilities"][kind], route["preset"])
PY
```

| Recording | Allow speech route | P(speech) | Top kind and score | Selected route |
| --- | --- | ---: | --- | --- |
| LibriSpeech | Yes | 0.9900 | speech, 0.8730 | `voice` |
| Same LibriSpeech clip | No | 0.9900 | speech, 0.8730 | `basic` |
| NSynth bass | No | 0.2282 | music, 0.3458 | `basic` |

These are observations from the two bundled clips on MPS. Oída checks speech at 0.8 and uses a 0.6 cutoff for a non-speech kind. The bass note fell below that cutoff. The cutoffs belong to this application. See [Oída's listening guide](https://github.com/sonicfieldlabs/oida/blob/1833dc88b818695bc9017edc84624ceac7b8451f/docs/audio-decisions.md) to connect the worker to its full listening service. Stop the worker with Ctrl+C in the first terminal.
