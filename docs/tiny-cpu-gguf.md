# Run Jev-Tiny Q8 on Linux x86-64 or Apple Silicon

The community port by 0xShug0 runs Jev-Tiny from a single GGUF file. This walkthrough builds the C++ CLI and classifies a bundled instrument recording using the same question and 11 candidates as the Python example. The classification example was tested with four inference threads on Linux x86-64 and an Apple M4 running macOS 26.5.1. [Community implementation](https://github.com/0xShug0/audio.cpp/tree/6f2aa494b0a129401d0b853b51b318d697c8e9b3) · [Community GGUF files](https://huggingface.co/audio-cpp/Audio-Decision/tree/main/qwen-audio-jev)

## Build the CPU runtime

Start in the root of a Qwen-Audio-Jev checkout with Git, CMake 3.20 or later, Ninja, a C++ compiler, curl and jq available. Keep the shell open to reuse the build and weights for the examples. The build and weights go into a new temporary directory.

```sh
jev_work=$(mktemp -d)
git init -q "$jev_work/audio.cpp"
git -C "$jev_work/audio.cpp" fetch --depth 1 https://github.com/0xShug0/audio.cpp.git 6f2aa494b0a129401d0b853b51b318d697c8e9b3
git -C "$jev_work/audio.cpp" checkout -q --detach FETCH_HEAD
cmake -S "$jev_work/audio.cpp" -B "$jev_work/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DAUDIOCPP_MODEL_SET=custom \
  -DAUDIOCPP_MODELS=qwen_audio_jev -DAUDIOCPP_DEPLOYMENT_BUILD=ON \
  -DENGINE_ENABLE_CUDA=OFF -DENGINE_ENABLE_METAL=OFF \
  -DENGINE_ENABLE_ANE=OFF -DENGINE_ENABLE_OPENMP=OFF
cmake --build "$jev_work/build" --target audiocpp_cli --parallel 4
"$jev_work/build/bin/audiocpp_cli" --version
```

The version line for enabled backends should read `backends: cpu`.

## Download the Q8 weights

The pinned file is 1,259,948,768 bytes. The Tiny model's CC BY-NC-SA 4.0 terms also apply to this conversion. [Model license](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/blob/main/LICENSE)

```sh
jev_gguf="$jev_work/tiny-q8.gguf"
curl -fL --retry 2 -o "$jev_gguf" \
  https://huggingface.co/audio-cpp/Audio-Decision/resolve/0912796a3ac31e46cea04c4ac5ebbfeb3003a9fb/qwen-audio-jev/qwen-audio-3.1-jev-tiny-q8_0.gguf
printf '%s  %s\n' 14c2c22fdcb52592e4d417bc1f3ce30814d4263d201e22b063945b0c2779a4be "$jev_gguf" | shasum -a 256 -c -
```

Continue only after the checksum reports `OK`. Reuse that verified file for subsequent runs.

## Classify the bundled NSynth recording

The request supplies the question, candidate order and path to the recording. The NSynth sample is credited to Google Magenta and Jesse Engel et al. under CC BY 4.0. [Sample and attribution](../examples/tasks/instrument/README.md)

```sh
jev_task=examples/tasks/instrument
jev_request="$jev_task/demo.json"
jev_output=$("$jev_work/build/bin/audiocpp_cli" --task cls --family qwen_audio_jev \
  --model "$jev_gguf" --backend cpu --threads 4 \
  --audio "$jev_task/$(jq -r '.audio[0]' "$jev_request")" \
  --text "$(jq -r '.question' "$jev_request")" \
  --request-option "question_id=$(jq -r '.question_id' "$jev_request")" \
  --request-option decision_type=choice \
  --request-option "criteria=$(jq -c '.criteria' "$jev_request")") &&
  printf '%s\n' "$jev_output" | sed -n 's/^custom_schema_output=//p' |
  jq -se --slurpfile request "$jev_request" '
    if length != 1 then error("expected one classifier result") else .[0] end
    | .data.answers[$request[0].question_id] as $answer
    | $answer.choice as $choice | $answer.probabilities[$choice] as $p
    | if (($request[0].criteria | index($choice)) != null)
         and ($p | type == "number" and . >= 0 and . <= 1)
      then {choice: $choice, probability: $p}
      else error("expected a listed instrument and its numeric probability") end'
```

Success prints one JSON object with a candidate from the request and a probability between 0 and 1. A nonzero exit means there is no usable answer. Check the runtime diagnostic first; for a result-format error, inspect `"$jev_output"` and compare the runtime revision above before retrying.

The M4 selected `bass` with probability `0.999987` across the 11 candidates. The CLI's `custom_schema_output` line includes the full probability distribution. For other decision types and the 160 ms streaming interface, see the [audio.cpp model guide](https://github.com/0xShug0/audio.cpp/blob/6f2aa494b0a129401d0b853b51b318d697c8e9b3/docs/models/qwen_audio_jev.md).

### Linux timing and memory

On an Intel Xeon Platinum 8558 running Ubuntu 24.04.2 (GCC 13.3, Release build), three fresh CLI processes each classified the same four-second NSynth WAV as `bass` with probability `0.999984`. All three used the CPU backend and four inference threads.

| Run | Wall time, including model load | Peak RSS (KiB) |
| --- | ---: | ---: |
| 1 | 2.54 s | 1,511,892 |
| 2 | 2.06 s | 1,511,904 |
| 3 | 2.12 s | 1,512,396 |

The largest process used **1.44 GiB** of resident memory. The container allowed 32 GiB. The weight checksum had already read the file, and the OS could reuse its page cache between runs. On Linux with GNU time installed, insert `/usr/bin/time -f 'wall=%e s peak_rss=%M KiB'` just before `"$jev_work/build/bin/audiocpp_cli"` inside the command substitution above. GNU time writes the measurements to stderr and leaves the classifier output on stdout.

## Rate telephone speech with a fine-tuned Score head

The 1.26 GB NISQA Live Q8 file includes both Tiny and the trained Score head. To run this example, use the CPU build above and download the model, its five-level question and one WAV from the same revision.

```sh
(
  set -eu
  export AUDIOCPP_CLI="$jev_work/build/bin/audiocpp_cli"
  mkdir -p "$jev_work/nisqa-live"
  cd "$jev_work/nisqa-live"
  model_url=https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-NISQA-Live/resolve/2ab230d58a2dc33c8bf1a539052a38f0f34e4082
  curl -fsSL --retry 2 "$model_url/gguf/qwen-audio-3.1-jev-tiny-nisqa-live-q8_0.gguf" -o nisqa-live.gguf
  curl -fsSL --retry 2 "$model_url/gguf/score.sh" -o score.sh
  curl -fsSL --retry 2 "$model_url/example.wav" -o example.wav
  printf '%s\n' \
    '10f8df1bd947bcce6f4f5c09c5044ee7d2f9cd003d57d8a5f50dc2df11f73579  nisqa-live.gguf' \
    '4fbf0892fc587052e7b76d1152a0c706b0b51de7c907dedc9de22068da0ca909  score.sh' \
    'f3840d09ae70ee57c427e3c69e5dc09677350d2cec475fd5510bd3805aebd35f  example.wav' | shasum -a 256 -c -
  sh score.sh nisqa-live.gguf example.wav
)
```

Read `data.answers.quality.mapped_score` from the `custom_schema_output` line. With four CPU threads, the noise-impaired reference clip scored **3.310/5 on an Apple M4** and **3.267/5 on Linux x86-64**. Its 24 listeners averaged **1.375/5**. Substitute your own WAV in the last command. Across 200 German call recordings and 32 reference-condition clips on the M4, the original and tuned Q8 files built with the same converter had mean absolute errors of **1.767** and **0.431** rating points. [Reproduce the comparison](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-NISQA-Live/blob/2ab230d58a2dc33c8bf1a539052a38f0f34e4082/gguf/README.md)

## Stream speech activity from PCM on stdin

This Python 3 example uses the first 3.2 seconds of a bundled AMI meeting recording with 1.28 seconds of digital silence on either side. The audio is mono, 16 kHz, signed 16-bit little-endian PCM. Each 2,560-sample packet contains 5,120 bytes and covers 160 ms. The script sends one packet, prints the end time in seconds and the Noul probability of speech, then sends the next packet. [AMI Meeting Corpus Consortium, CC BY 4.0](../examples/tasks/streaming_vad/audio_sources.json)

```sh
python3 - "$jev_work/build/bin/audiocpp_cli" "$jev_gguf" <<'PYTHON'
import json, subprocess, sys, tempfile, wave
from pathlib import Path

with wave.open("examples/audios/tasks/1f80838329b26d99f8524e6d.wav") as wav:
    silence = bytes(5120)
    packets = [silence] * 8 + [wav.readframes(2560) for _ in range(20)] + [silence] * 8

with tempfile.TemporaryDirectory() as events:
    args = [sys.argv[1], "--task", "cls", "--family", "qwen_audio_jev",
            "--model", sys.argv[2], "--backend", "cpu", "--threads", "4",
            "--mode", "streaming", "--audio", "-", "--input-format", "s16le",
            "--input-rate", "16000", "--input-channels", "1", "--out-dir", events,
            "--text", "Is human speech active now?", "--request-option", "question_id=vad",
            "--request-option", "decision_type=noul", "--request-option",
            'criteria={"true":"Human speech is active now.","false":"No human speech is active now."}']
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as cli:
        for packet in packets:
            cli.stdin.write(packet)
            cli.stdin.flush()
            for line in cli.stdout:
                if line.startswith(b"artifact_out[qwen_audio_jev.decision]="):
                    artifact = json.loads((Path(events) / "qwen_audio_jev_decision.json").read_text())
                    step = json.loads(bytes.fromhex(artifact["payload_hex"]))
                    p = step["response"]["answers"]["vad"]["noul"]
                    print(f"{step['time_seconds']:.2f}s  {p:.4f}", flush=True)
                    break
            else:
                raise SystemExit("Stream ended before a decision arrived")
        cli.stdin.close()
        cli.stdout.read()
        if cli.wait():
            raise SystemExit(cli.returncode)
PYTHON
```

The runtime replaces the step artifact on every emission. Reading it before sending the next packet preserves all 36 decisions. At EOF, the CLI also writes the completed timeline under `data.steps` in `custom_schema_output`.

On the M4 above, the first printed decision took 3.1 s including model startup. The remaining decisions arrived about 28 ms apart with this packet-at-a-time driver. At a threshold of 0.5, the first speech detection ended at 1.60 s. Digital silence resumed at 4.48 s, and the next five windows still scored above threshold. The first score below threshold was 0.2205 at 5.44 s. Allow for startup and this observed endpoint delay when using a live microphone.

## Use a browser microphone with RapidSpeech.cpp

[RapidSpeech.cpp](https://github.com/RapidAI/RapidSpeech.cpp/blob/e7d3336459e19fe42f63e5484e107ae00049fe4c/docs/audio-jev.md#server-and-browser) provides a local web interface for Tiny. On macOS with Git, CMake, a C++ compiler and Python 3, build its server and convert the official checkpoint to the GGUF format its loader expects. The [Tiny weights and conversions](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/blob/63057b786f90c0faf5a98ffaa285e05c9bb76a5d/LICENSE) carry CC BY-NC-SA 4.0.

```bash
git clone https://github.com/RapidAI/RapidSpeech.cpp.git
cd RapidSpeech.cpp
git checkout e7d3336459e19fe42f63e5484e107ae00049fe4c
git submodule update --init --recursive
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DRS_BUILD_TESTS=OFF -DRS_METAL=OFF -DGGML_METAL=OFF
cmake --build build --target rs-server --parallel 4

python3 -m venv .venv
source .venv/bin/activate
python -m pip install gguf numpy safetensors huggingface_hub
checkpoint=$(python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny", revision="63057b786f90c0faf5a98ffaa285e05c9bb76a5d"))')
python scripts/convert_audio_jev_to_gguf.py "$checkpoint" tiny-f16.gguf
./build/rs-server --jev-model tiny-f16.gguf --cpu --threads 4 --host 127.0.0.1 --port 8765 --ws-port 8766
```

Open [the local workbench](http://127.0.0.1:8765/jev/). Select **流式** (streaming), **语音活动检测** (speech activity), then **麦克风** and **开始推理**. Allow microphone access, speak, and choose **停止录音**. The timeline shows a speech probability for each 160 ms of audio. You can also upload the [one-second “stop” WAV from Speech Commands](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-Voice-Turn-Replay/resolve/5d22253b2eba2401032031ec5cc35c0655d59ffa/audio/stop-0cb74144.wav). With tail padding enabled, this recording yields six full steps and a final step at 1.00 s. [Recording credit and CC BY 4.0 license](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-Voice-Turn-Replay#sources-selection-and-license)

To connect another client, read `GET /v1/audio/jev` for the WebSocket port and path. Open one connection per recording, send the JSON start request, wait for `ready`, then send binary 16 kHz mono PCM16LE frames. Send `{"type":"finish"}` once and read through `done` to collect the final steps. A partial last chunk requires `pad_final_chunk: true` in this runtime. In a CPU replay, overlapping speech and silence connections each returned the same seven probabilities as when run alone. [Client protocol and examples](https://github.com/RapidAI/RapidSpeech.cpp/blob/e7d3336459e19fe42f63e5484e107ae00049fe4c/docs/audio-jev.md#server-and-browser)
