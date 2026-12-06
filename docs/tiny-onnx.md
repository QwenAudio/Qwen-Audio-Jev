# Run Jev-Tiny with ONNX Runtime on CPU

Use a single recording and a Jev request JSON to classify a sound, test a proposition or score an ordered set of levels. The same runner can return speech activity and rolling SNR over 160 ms windows. It uses ahmadw’s community INT8 conversion with ONNX Runtime’s CPU provider. The original model’s CC BY-NC-SA 4.0 license applies to the converted weights. [Community model and licenses](https://huggingface.co/ahmadw/Qwen-Audio-3.1-Jev-Tiny-ONNX-INT8) · [Runtime source](https://huggingface.co/spaces/ahmadw/Qwen-Audio-Jev-Tiny-ONNX/tree/fbee0b143da67aad8238cfe509b9d156460b8bb4)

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

Read `answers.instrument.choice` for the selected label and `answers.instrument.probabilities` for all eleven scores. To classify your own recording, copy the request, edit its question and candidates, and set `audio` to a file path relative to the new JSON. The runtime accepts one recording with the `input` role. It decodes the file to mono 16 kHz float32 with FFmpeg. Whole-clip requests need at least 201 decoded samples for the frontend’s reflection padding. [Instrument request](../examples/tasks/instrument/demo.json) · [Sample attribution](../examples/tasks/instrument/README.md)

The same executable accepts Noul requests and Score requests with ordered labels and an optional numeric scale. This example returns the expected rating on a 1–5 scale in `answers.quality.mapped_score`.

```sh
python examples/tiny_onnx.py examples/tasks/quality/demo.json --model-dir "$JEV_ONNX_MODEL"
```

## Read speech activity per window

```sh
python examples/tiny_onnx.py examples/tasks/streaming_vad/demo.json --model-dir "$JEV_ONNX_MODEL" > vad.json
python -c 'import json; r=json.load(open("vad.json")); print([(s["time_seconds"], round(s["response"]["answers"]["streaming_vad"]["noul"], 3)) for s in r["steps"][:4]])'
```

For each recording the example starts a fresh decoder session and supplies successive 2,560-sample packets. It prints the JSON timeline when the file ends. Set `pad_final_chunk` to `true` in the request to include a partial final window. The final timestamp refers to the last real sample. The community graph has a 2,048-token context that includes the question and the streaming decision markers. [Streaming request and audio source](../examples/tasks/streaming_vad/README.md)

## What to expect

On an Apple M4 with four CPU inference threads, the bundled instrument recording returned `bass` (0.999994). The 20-language recording returned `English` (0.670831). The same requests using the original Tiny weights in FP32 on CPU returned 0.999990 and 0.720818 respectively. For the quality example the two mapped ratings were 4.182 and 4.158. [Language sample](../examples/tasks/language/README.md) · [Quality sample](../examples/tasks/quality/README.md)

On the 32-second AMI recording above the two runtimes agreed on 199 of 200 speech decisions at a 0.5 threshold. At 0.64 s the ONNX probability was 0.635 and the FP32 probability was 0.225. On the bundled rolling-SNR example both selected the same level for all 21 windows. These comparisons measure agreement with the original checkpoint on the named recordings. [Run the original Tiny on CPU](environment.md#run-jev-tiny-on-cpu) · [SNR request and audio source](../examples/tasks/streaming_snr/README.md)
