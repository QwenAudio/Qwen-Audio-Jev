# Streaming Inference

Streaming requires a Qwen-Audio-3.1-Jev-Tiny checkpoint trained with `<decide_streaming>` and its
matching tokenizer. Qwen-Audio-3.1-Jev remains available for complete-audio inference. Adding
a token to an older checkpoint does not train a streaming model.

## Prompt and Time Steps

The System message contains the fixed instruction, two newlines, and compact
task JSON. Audio descriptors contain only `id` and `role`; questions and
criteria belong in the System request. Streaming accepts one audio stream.
The User message starts as follows:

```text
<|audio_start|>[chunk_0 embedding]<decide_streaming>[chunk_1 embedding]<decide_streaming>...
```

Each chunk contains 2560 mono samples at 16 kHz (160 ms). The Whisper frontend
processes each chunk independently into 16 frames of 128-bin mel features.
The Qwen-Audio-3.1-Jev-Tiny encoder and adaptor produce one audio token, immediately followed by
one query token. No newline separates chunks or queries. The causal decoder
retains the complete preceding audio/query history. Every query emits a result;
inference does not apply training-time frame sampling or supervision masks.

Noul defaults to "The proposition is supported by the audio." and
"The proposition is not supported by the audio." Score criteria are serialized
as an ordered object with string indices. Each Score step includes
`score_level`, the argmax level used by native streaming evaluation, alongside
the usual probabilities and expected-level `score`. `score_values` only adds
an output scale mapping.

To turn these probabilities into listening regions,
[try the local player and export Whisper timestamps](speech-regions.md).
The bundled example runs without downloading weights.

## Decode an Audio File

```bash
qwen-audio-jev --variant qwen-audio-3.1-jev-tiny --checkpoint /path/to/stream-trained-tiny-hf \
  --streaming --task noul --question-id vad \
  --question 'Is human speech active now?' --audio /path/to/audio.wav \
  --criteria '{"true":"Human speech is active now.","false":"No human speech is active now."}' \
  --pad-final-chunk --output /path/to/new-stream-results.json
```

In the [FunASR vLLM environment](vllm.md#installation), select the local Tiny
checkpoint via `JEV_CHECKPOINT` and run the bundled VAD request from the repository root.

```bash
qwen-audio-jev --backend vllm --input examples/streaming_vad.json
```

JSON/JSONL requests may instead set `"streaming":true` and
`"pad_final_chunk":true`. FFmpeg decodes the file to mono 16 kHz. Results
include each step's `response`, `end_sample`, and `time_seconds`, plus
`audio_samples` and `padded_samples` for the stream. A partial final chunk
raises an error unless padding is explicitly enabled. The final timestamp
refers to the real audio end and the padding count is recorded.
In the Hugging Face environment, `--check-inputs` checks tokenization, mel features, and query positions on CPU.

```python
from qwen_audio_jev import JevModel

result = JevModel('/path/to/stream-trained-tiny-hf', variant='qwen-audio-3.1-jev-tiny').predict(
    audio='/path/to/audio.wav', task='noul', question='Is human speech active now?',
    criteria={'true': 'Human speech is active now.', 'false': 'No human speech is active now.'},
    streaming=True, pad_final_chunk=True,
)
for step in result['steps']:
    print(step['time_seconds'], step['response'])
```

File decoding evaluates all causal query positions together; it does not
simulate audio arrival latency.

BF16 probabilities can differ between file inference and resident sessions,
which use different batch and sequence shapes. Check thresholds and score
calibration with the same inference path used in your application.

## Receive Waveform Chunks with a Resident Model

Use the Hugging Face environment for the `JevStreamingSession` packet API.

```python
import torch
from qwen_audio_jev import JevForAudioDecision, JevProcessor, JevStreamingSession

checkpoint = '/path/to/stream-trained-tiny-hf'
processor = JevProcessor.from_pretrained(checkpoint, max_length=2048)
model = JevForAudioDecision.from_pretrained(
    checkpoint, dtype=torch.bfloat16, device_map={'': 'cuda:0'}, local_files_only=True,
)
session = JevStreamingSession(
    model, processor, task='noul', question='Is human speech active now?', question_id='vad',
    criteria={'true': 'Human speech is active now.', 'false': 'No human speech is active now.'},
)
for samples in incoming_mono_16khz_chunks:
    # One-dimensional float or signed PCM16 packet at 16 kHz, of any length.
    for result in session.push(samples):
        print(result['time_seconds'], result['response'])
for result in session.finish(pad_final_chunk=True):
    print(result['time_seconds'], result['response'])
```

Pass mono waveform samples at 16 kHz. Floating-point packets keep their supplied
amplitude (full scale is typically −1 to +1). For signed 16-bit NumPy arrays or
PyTorch tensors, `-32768` maps to `-1.0` and `32767` maps to `32767 / 32768`.
Convert other integer formats to floating-point waveform units before calling `push`.

For a microphone sending little-endian PCM16 bytes, use `import numpy as np`
and `samples = np.frombuffer(packet, dtype="<i2").astype(np.int16, copy=True)`.
With SDK 0.4.3 or earlier, pass `samples.astype(np.float32) / 32768` to `push`.

The model stays in memory; each session owns separate history. Every completed
2560-sample chunk emits one result. By default the session reuses completed batches of audio embeddings. The current audio
batch is encoded at its original shape, and the text decoder recomputes the
causal prefix at each step. Context overflow raises an error without silently cropping history.
Start a new session at an application-defined boundary. Do not mix recordings
or questions in one session.

The [paced packet benchmark](../benchmark/streaming_vad/latency/README.md) measures the time from each 160 ms audio boundary to the probability reaching the caller. It includes a four-thread M4 CPU, an L20Z GPU, and fresh processes with different amounts of warm-up.

### Carry decoder state between windows

With SDK v0.6.0 or later, pass `use_cache=True` when creating a native Tiny session to encode each window once and retain its decoder state:

```python
session = JevStreamingSession(
    model, processor, task="noul", question="Is human speech active now?",
    question_id="vad", use_cache=True,
)
```

Create a separate session per recording and question. Keep model weights fixed for its lifetime. The session enforces the same context limit and explicit final-padding rule in both modes. Cached decoding can change probabilities and the winning Choice or Score level. Check operating thresholds on the mode you deploy. Speed depends on hardware and warm-up. [Compare latency and per-window predictions](../benchmark/streaming_vad/latency/decoder-cache.md)

## Receive waveform chunks with native vLLM

Install the [FunASR vLLM environment](vllm.md#installation). Create a native Tiny engine,
then start one session for each recording and question. The input iterator supplies
mono 16 kHz floating-point or signed PCM16 packets as they arrive.

```python
import os
from qwen_audio_jev import JevVLLMModel

model = JevVLLMModel(os.environ["JEV_CHECKPOINT"], jev_precision="native",
                     seq_length=2048, gpu_memory_utilization=0.30)


def detect_speech(packets):
    session = model.streaming_session(task="noul", question="Is human speech active now?",
                                      question_id="vad")
    for packet in packets:
        yield from session.push(packet)
    yield from session.finish(pad_final_chunk=True)
```

Each 160 ms decision uses the same packet and timestamp contract described above.
The native engine reuses previous acoustic embeddings and evaluates the growing
text prefix through vLLM for each decision. Native BF16 probabilities can cross
classification thresholds differently from the reference backend. Calibrate on
the session implementation you deploy.

For a voice-agent example, [replay a short interruption](voice-turns.md) to see which 20 ms packets the application forwards while the avatar is talking.

## Task Examples

See `examples/streaming_vad.json` and `examples/streaming_snr.json`.
Rolling SNR asks about the preceding 1.28 seconds
and includes the current ten-level boundaries: -10, -5, 0, 5, 10, 15, 20, 25,
30 dB.
