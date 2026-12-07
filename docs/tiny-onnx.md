# Run Jev-Tiny with ONNX Runtime on CPU

Use a Jev request JSON to classify a sound, compare two recordings or score an ordered set of levels. The same runner can return speech activity and rolling SNR over 160 ms windows. It uses ahmadw’s community INT8 conversion with ONNX Runtime’s CPU provider. The original model’s CC BY-NC-SA 4.0 license applies to the converted weights. [Community model and licenses](https://huggingface.co/ahmadw/Qwen-Audio-3.1-Jev-Tiny-ONNX-INT8) · [Runtime source](https://huggingface.co/spaces/ahmadw/Qwen-Audio-Jev-Tiny-ONNX/tree/fbee0b143da67aad8238cfe509b9d156460b8bb4)

## Set up

Start in the root of this repository with Python 3.12, Git and FFmpeg on your PATH. These commands install the lightweight Jev prompt builder and ONNX dependencies in a fresh environment. Allow about 1 GB for the model download. The commands below use a POSIX shell.

```sh
jev_onnx_work=$(mktemp -d)
python3.12 -m venv "$jev_onnx_work/env"
. "$jev_onnx_work/env/bin/activate"
python -m pip install . onnxruntime==1.32.0 tokenizers==0.23.3 numpy==2.5.5 huggingface-hub==2.6.0
git clone https://huggingface.co/spaces/ahmadw/Qwen-Audio-Jev-Tiny-ONNX "$jev_onnx_work/runtime"
git -C "$jev_onnx_work/runtime" checkout --detach fbee0b143da67aad8238cfe509b9d156460b8bb4
export PYTHONPATH="$jev_onnx_work/runtime${PYTHONPATH:+:$PYTHONPATH}"
export JEV_ONNX_MODEL="$jev_onnx_work/model"
hf download ahmadw/Qwen-Audio-3.1-Jev-Tiny-ONNX-INT8 \
  --revision cd8c9050f7287a2e173518183be47252e2ea4bd3 --local-dir "$JEV_ONNX_MODEL"
```

## Make a decision

Run the bundled instrument example from the repository root.

```sh
python examples/tiny_onnx.py examples/tasks/instrument/demo.json --model-dir "$JEV_ONNX_MODEL"
```

Read `answers.instrument.choice` for the selected label and `answers.instrument.probabilities` for all eleven scores. To classify your own recording, copy the request, edit its question and candidates, and set `audio` to a file path relative to the new JSON. FFmpeg decodes each file to mono 16 kHz float32. For whole-clip requests, each recording needs at least 201 decoded samples for the frontend’s reflection padding. [Instrument request](../examples/tasks/instrument/demo.json) · [Sample attribution](../examples/tasks/instrument/README.md)

The same executable accepts Noul requests and Score requests with ordered labels and an optional numeric scale. This example returns the expected rating on a 1–5 scale in `answers.quality.mapped_score`.

```sh
python examples/tiny_onnx.py examples/tasks/quality/demo.json --model-dir "$JEV_ONNX_MODEL"
```

### Compare two recordings

Run the speaker-verification example on two different LibriSpeech utterances from speaker 6930. The output field `answers.speaker_verification.noul` is the estimated probability that the two voices belong to the same speaker. [Request and recordings](../examples/tasks/speaker_verification/README.md)

```sh
python examples/tiny_onnx.py examples/tasks/speaker_verification/demo.json --model-dir "$JEV_ONNX_MODEL"
```

For your own pair, keep `audio` in reference/comparison order and set `audio_roles` to `["reference", "comparison"]`. The question can refer to `audio_0` and `audio_1` in that order. The runner encodes each file separately and places both in the same 2,048-token context with the question and criteria. Offline pairs work with Choice, Noul and Score. Streaming uses one `input` recording.

With four CPU threads on an Apple M4, the example gave 0.9965 with INT8 ONNX and 0.9962 with native FP32. Keeping the first recording and substituting [an utterance from speaker 1089](../examples/audios/tasks/0b1785dba56f22af426ccb25.wav) for the second gave 0.1318 and 0.1288, respectively. These two comparisons are examples of the output scale. [Recording credits](../examples/tasks/speaker_gender/audio_sources.json)

## Classify a spoken command with the specialist

The Speech Commands fine-tune distinguishes ten English commands, other words and recordings with no speech. With the setup above, add the 128 KiB Choice head to the existing INT8 graphs at startup. The graph files stay in place. The runner uses CPU ONNX Runtime, NumPy and the fixed training question and label order.

```sh
python -m pip install safetensors==0.8.0 ml-dtypes==0.7.0
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-Speech-Commands adapters/choice.safetensors \
  --revision 9afcace609c64bcd7645d468a9a5494e0ff7ccbb --local-dir "$jev_onnx_work/specialist"
hf download FunAudioLLM/Jev-Tiny-Speech-Commands-v2-Test examples/unknown.wav --repo-type dataset \
  --revision 9a2275ce09e59427fb79ba6bbff291448570628f --local-dir "$jev_onnx_work/test"
python examples/speech_commands_onnx.py "$jev_onnx_work/test/examples/unknown.wav" \
  --model-dir "$JEV_ONNX_MODEL" --head "$jev_onnx_work/specialist/adapters/choice.safetensors"
```

Replace the WAV path with your own recording. The example word is *backward*, outside the ten commands. On an Apple M4, the specialist chose `unknown` with probability 0.4038. The original ONNX model chose `up`. The response includes all twelve probabilities under `answers.speech_command.probabilities`. [Specialist weights and license](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-Speech-Commands/tree/9afcace609c64bcd7645d468a9a5494e0ff7ccbb) · [Test recordings and attribution](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-Speech-Commands-v2-Test/tree/9a2275ce09e59427fb79ba6bbff291448570628f)

The twelve recordings selected before evaluation (one per class) all had the same top prediction with the specialist ONNX model and the native FP32 CPU model. The largest absolute difference across their 144 probabilities was 0.05142. The selected no-speech recording was classified as `left` by both. [Listen to the test recordings](https://qwenaudio.github.io/qwen-audio-jev/speech-commands/) · [Native model evaluation](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-Speech-Commands)

### Full official test

Both ONNX heads used four inference threads on an Apple M4 and were scored on every file in the official Speech Commands v0.02 test archive, including background recordings and words outside the ten commands. Native agreement compares each ONNX prediction with the corresponding BF16 model’s first choice on the same file. The batch comparison reused the common audio representation and the text-only prefix. On 42 clips, all 1,008 probabilities from this calculation exactly matched separate runs of the two unmodified inference paths.

| ONNX model | Accuracy | Macro-F1 | No speech correct | Other words correct | Native agreement |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original Tiny | 4,045 / 4,890 (82.72%) | 78.67% | 156 / 408 | 7 / 408 | 4,759 / 4,890 (97.32%) |
| Speech Commands specialist | 4,408 / 4,890 (90.14%) | 89.21% | 384 / 408 | 135 / 408 | 4,809 / 4,890 (98.34%) |

With the new head, 384 original ONNX errors became correct and 21 originally correct decisions became errors. Across all 58,680 specialist probabilities, the mean absolute difference from native BF16 was 0.0024, and the largest was 0.5160. These numbers describe individual test recordings. [Official data and original predictions](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-Speech-Commands-v2-Test/tree/9a2275ce09e59427fb79ba6bbff291448570628f) · [Both ONNX probability distributions per clip](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-Speech-Commands/blob/main/evaluation/onnx/paired-predictions.jsonl) · [Native specialist predictions](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-Speech-Commands/blob/9afcace609c64bcd7645d468a9a5494e0ff7ccbb/evaluation/predictions.jsonl)

Keep the CPU thread count fixed when comparing results. With the same unmodified Tiny INT8 model on the same M4, two threads produced 4,048 correct predictions, compared with 4,045 at four threads. The top choice changed for 22 of 4,890 recordings. The largest change in a single class probability was 0.06622. Separate runs of the standard inference path at both settings reproduced all 22 changed decisions.

To score the specialist locally, [prepare the official test manifest](../examples/tasks/speech_command/README.md#evaluate-the-official-test-set), set `JEV_TEST` to the resulting `test.jsonl`, and run from the SDK checkout. The classifier loads once for the whole set.

```sh
python - "$JEV_TEST" "$JEV_ONNX_MODEL" "$jev_onnx_work/specialist/adapters/choice.safetensors" > onnx-predictions.jsonl <<'PYTHON'
import json
from pathlib import Path
import sys

from examples.speech_commands_onnx import load_classifier
from jev_onnx.pipeline import load_waveform

manifest, model, head = map(Path, sys.argv[1:])
classify = load_classifier(model, head)
with manifest.open() as rows:
    for line in rows:
        row = json.loads(line)
        audio = manifest.parent / row["request"]["audio"][0]
        print(json.dumps({"id": row["id"], "response": classify(load_waveform(audio))}))
PYTHON
python benchmark/evaluate.py --data "$JEV_TEST" --predictions onnx-predictions.jsonl --output onnx-metrics.json
```

## Read speech activity per window

To inspect how an application uses these probabilities during playback, [replay the same utterance with the avatar quiet and speaking](voice-turns.md).

```sh
python examples/tiny_onnx.py examples/tasks/streaming_vad/demo.json --model-dir "$JEV_ONNX_MODEL" > vad.json
python -c 'import json; r=json.load(open("vad.json")); print([(s["time_seconds"], round(s["response"]["answers"]["streaming_vad"]["noul"], 3)) for s in r["steps"][:4]])'
```

For each recording the example starts a fresh decoder session and supplies successive 2,560-sample packets. It prints the JSON timeline when the file ends. Set `pad_final_chunk` to `true` in the request to include a partial final window. The final timestamp refers to the last real sample. The community graph has a 2,048-token context that includes the question and the streaming decision markers. [Streaming request and audio source](../examples/tasks/streaming_vad/README.md)

## What to expect

On an Apple M4 with four CPU inference threads, the bundled instrument recording returned `bass` (0.999994). The 20-language recording returned `English` (0.670831). The same requests using the original Tiny weights in FP32 on CPU returned 0.999990 and 0.720818 respectively. For the quality example the two mapped ratings were 4.182 and 4.158. [Language sample](../examples/tasks/language/README.md) · [Quality sample](../examples/tasks/quality/README.md)

On the 32-second AMI recording above the two runtimes agreed on 199 of 200 speech decisions at a 0.5 threshold. At 0.64 s the ONNX probability was 0.635 and the FP32 probability was 0.225. On the bundled rolling-SNR example both selected the same level for all 21 windows. These comparisons measure agreement with the original checkpoint on the named recordings. [Run the original Tiny on CPU](environment.md#run-jev-tiny-on-cpu) · [SNR request and audio source](../examples/tasks/streaming_snr/README.md)
