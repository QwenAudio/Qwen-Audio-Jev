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
