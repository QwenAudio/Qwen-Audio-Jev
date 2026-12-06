# Run Jev-Tiny Q8 on an Apple Silicon CPU

The community port by 0xShug0 runs Jev-Tiny from a single GGUF file. This walkthrough builds the C++ CLI and classifies a bundled instrument recording using the same question and 11 candidates as the Python example. It was tested on an Apple M4 with macOS 26.5.1 and four inference threads. [Community implementation](https://github.com/0xShug0/audio.cpp/tree/6f2aa494b0a129401d0b853b51b318d697c8e9b3) · [Community GGUF files](https://huggingface.co/audio-cpp/Audio-Decision/tree/main/qwen-audio-jev)

## Build the CPU runtime

Start in the root of a Qwen-Audio-Jev checkout with Git, CMake 3.20 or later, Ninja, a C++ compiler, curl and jq available. Run the three code blocks in the same shell. The build and weights go into a new temporary directory.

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

The measured result was `bass` with probability `0.999987` across the 11 candidates. The CLI's `custom_schema_output` line includes the full probability distribution. For other decision types and the 160 ms streaming interface, see the [audio.cpp model guide](https://github.com/0xShug0/audio.cpp/blob/6f2aa494b0a129401d0b853b51b318d697c8e9b3/docs/models/qwen_audio_jev.md).
