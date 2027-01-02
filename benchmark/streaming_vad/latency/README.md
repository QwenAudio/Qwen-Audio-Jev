# How long after a 160 ms window is the speech decision available?

The model emits one probability for every 160 ms of audio. A voice application also needs to know how long it waits *after* those samples are available. This replay releases a 20 ms PCM packet on a separate thread every 20 ms, even when inference falls behind. Every packet is kept. **Result lag** is the elapsed time from the scheduled end of a window until the Python caller has its speech probability.

On one NVIDIA L20Z, 0 of 160 first-recording windows met a 160 ms deadline in fresh processes with the model already loaded. Running 40 silent windows in a separate session before opening the audio stream took 7.9–8.0 s. With that warm-up, **72/80 windows (90%)** met the deadline across two fresh processes. The native FP32 path on one four-thread Apple M4 fell progressively behind. Its last result arrived 62.0–71.1 s after the end of each 6.4 s recording.

![Result lag by audio window. The M4 panel shows the accumulating queue for three excerpts; the L20Z panel compares the first excerpt across fresh processes with zero, one, or forty warm-up windows.](packet-lag.png)

| Device and pre-stream warm-up | Recording in process | Ready within 160 ms | Median lag (ms) | p95 lag (ms) |
| --- | --- | ---: | ---: | ---: |
| M4, 0 windows | First | 0/40 | 33,628 | 67,519 |
| M4, 0 windows | Second and third | 0/80 | 29,387 | 59,901 |
| L20Z, 0 windows | First | 0/160 | 1,325 | 3,344 |
| L20Z, 0 windows | Second and third | 307/320 | 87 | 116 |
| L20Z, 1 windows | First | 3/120 | 464 | 752 |
| L20Z, 1 windows | Second and third | 233/240 | 87 | 137 |
| L20Z, 40 windows | First | 72/80 | 87 | 177 |
| L20Z, 40 windows | Second and third | 154/160 | 87 | 106 |

The timing includes packet queueing, Python dispatch and inference. Model loading, creating the session, optional warm-up, microphone hardware, audio drivers and network transport are outside the clock. Each recording uses a fresh session on the same resident model. The first recording in each process includes first-use overhead. A separate warm-up session is closed before replay, so its silence never enters the recording’s context.

SDK v0.6.0 also supports an optional decoder cache. See the [paired cached and full-prefix measurements](decoder-cache.md) for the effect on decision lag and probabilities.

## Recompute the tables and locate deadline misses

From the repository root, run either command with NumPy installed.

```sh
python benchmark/summarize_streaming_latency.py benchmark/streaming_vad/latency/windows.csv
python benchmark/summarize_streaming_latency.py benchmark/streaming_vad/latency/decoder-cache.csv
```

You can also pass a CSV from a single `measure_streaming_latency.py` invocation.
The summary pools individual windows by host, decoder mode and warm-up when
those columns are available, separating run 1 from later recordings. Use
`--deadline-ms` to vary the 160 ms budget without rerunning inference.

Each missed deadline is counted at the first timestamp beyond that budget.

- `late_at_arrival` means the last packet arrived late.
- `late_in_queue` means it arrived in time but the last push started late.
- `late_in_push` means the last push started in time but the result arrived late.

For example, 156 of the 160 cold L20Z first-recording windows in `windows.csv`
had missed the deadline before the last push began. Four crossed it during
that push. These timestamps locate the crossing. Queue delays can include
work on earlier packets, so they do not isolate model execution time.

## Reproduce

Install the [native environment](../../../docs/environment.md), use SDK [v0.5.0](https://github.com/QwenAudio/Qwen-Audio-Jev/releases/tag/sdk-v0.5.0), and download [the Tiny checkpoint](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/tree/63057b786f90c0faf5a98ffaa285e05c9bb76a5d). From a repository checkout, set `JEV_CHECKPOINT` to the local checkpoint directory. The command expects a new CSV filename.

```sh
python benchmark/measure_streaming_latency.py \
  --model "$JEV_CHECKPOINT" --device cuda:0 --threads 4 \
  --max-windows 40 --warmup-windows 0 --output gpu-cold.csv \
  examples/audios/tasks/b758d43137757a7985c4c257.wav \
  examples/audios/tasks/a799352242fa2cf696135cfd.wav \
  examples/audios/tasks/1f80838329b26d99f8524e6d.wav
```

Repeat in a fresh process with `--warmup-windows 1` or `40` and a new output filename. For native CPU, use `--device cpu`. For your own recording, pass a mono, 16 kHz PCM16 WAV. The runner measures complete windows up to the specified limit and discards a partial final window. The question is “Is human speech active now?” and the output is the Noul probability.

## Recordings, systems and raw measurements

The three clips are the first 6.4 s from the 0, 32 and 64 s offsets of the **same AMI meeting, ES2002a**. They exercise packet delivery and model latency. Measuring VAD accuracy requires speech labels and a separate evaluation. [AMI attribution and original file hashes](../../../examples/tasks/streaming_vad/audio_sources.json) · [Annotated VAD evaluation](../AMI-streaming/README.md)

- Apple M4, macOS 26.5.1, four CPU threads, PyTorch 2.10.0 FP32, one process.
- NVIDIA L20Z, one GPU, four host CPU threads, PyTorch 2.8.0a0 (nv25.06), CUDA 12.9, BF16. In order, the nine processes received 0, 1, 0, 1, 0, 40, 0, 40 and 1 silent warm-up windows.
- Both hosts used Transformers 5.3.0, SDPA and the PyTorch fallback for the gated delta layers. The Tiny weight SHA-256 was `72fbe9eac8c61e70bbb814a6cce835de8ce0e4f0a2b98d03f414bd2166f17560`.

[Download all 1,200 windows](windows.csv). `audio_end_ms`, `last_packet_arrival_ms`, `last_push_start_ms` and `result_ready_ms` use the start of each recording as time zero. Subtract `audio_end_ms` from `result_ready_ms` to recover `result_lag_ms`. The largest measured packet-release delay was 10.0 ms on the M4 and 86.2 ms on the L20Z. The returned speech probabilities matched for all 120 corresponding windows across the nine GPU processes. Percentiles pool individual windows within each table row. Measurements cover a single stream, these checkpoint and software versions, and short recordings. The [C++ Q8 CPU streaming example](../../../docs/tiny-cpu-gguf.md#stream-speech-activity-from-pcm-on-stdin) uses a different runtime and reports its own timings.
