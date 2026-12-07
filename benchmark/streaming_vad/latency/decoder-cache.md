# Does caching the streaming decoder reduce the wait for a decision?

SDK v0.6.0 adds an incremental decoder to the native Tiny packet API. The default evaluates the complete causal prefix. With `use_cache=True`, the first window prefills the prompt. Each subsequent window encodes one acoustic token and advances the decoder once for the acoustic token and once for the decision token.

## Measured decision lag

Three 6.4 s AMI excerpts arrived in 20 ms packets on one NVIDIA L20Z. At each 160 ms boundary the clock kept running until the application received the VAD probability. The deadline below allows a further 160 ms after that boundary. Each mode and warm-up setting used one fresh process with the checkpoint already loaded. The second and third recordings used a fresh session on the same model.

| Decoder | Silent warm-up windows | Recording | Within 160 ms | Median lag (ms) | p95 lag (ms) |
| --- | ---: | --- | ---: | ---: | ---: |
| Full prefix | 0 | First | 0/40 | 955 | 1189 |
| Cached | 0 | First | 30/40 | 104 | 534 |
| Full prefix | 0 | Second and third | 80/80 | 89 | 92 |
| Cached | 0 | Second and third | 80/80 | 41 | 43 |
| Full prefix | 40 | First | 40/40 | 88 | 90 |
| Cached | 40 | First | 40/40 | 40 | 40 |
| Full prefix | 40 | Second and third | 77/80 | 88 | 126 |
| Cached | 40 | Second and third | 80/80 | 40 | 43 |

The 40-window warm-up took 8.93 s for the default decoder and 4.94 s for the cached decoder. The runs were collected in this order: full-prefix cold, cached cold, cached warm, full-prefix warm. The four-process comparison covers a single stream and one GPU. [Download the 480 windows](decoder-cache.csv) or see the [9-process full-prefix GPU baseline and M4 timing](README.md).

On a four-thread Apple M4, a separate FP32 prototype replayed the first clip sequentially without a packet-arrival clock. The median processing time for windows 2–40 was 1.99 s for the default calculation and 2.47 s with incremental state. Both modes took longer than 160 ms on all 39 windows. The [community C++ CPU example](../../../docs/tiny-cpu-gguf.md) includes its own measured timings.

## Differences in probabilities

With BF16 on the L20Z, VAD speech probabilities changed by up to **0.196519**. At a threshold of 0.5, **2/120** decisions changed across the three excerpts. With FP32 on the M4, the largest change was 0.00000191 across the first 40 windows. Applications can use the probabilities in the CSV to compare other thresholds.

The same GPU also ran a two-way Choice question about speech on the first 51 contiguous windows of the original AMI clip, crossing the 48-window encoder batch boundary. The largest class probability change was 0.025616 and 0/51 top choices changed. For the full first [rolling SNR example](../../../examples/tasks/streaming_snr/samples.jsonl), the largest ten-level probability change was 0.098121 and 0/21 top levels changed. These counts compare execution modes on identical inputs. [Questions, timestamps and per-class probabilities](decoder-cache-heads.json)

## Reproduce on a GPU

Install [SDK v0.6.0](https://github.com/QwenAudio/Qwen-Audio-Jev/releases/tag/sdk-v0.6.0) in the [native environment](../../../docs/dependencies.md) and point `JEV_CHECKPOINT` to the [Tiny checkpoint](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/tree/63057b786f90c0faf5a98ffaa285e05c9bb76a5d). From the SDK v0.6.0 source checkout:

```sh
python benchmark/measure_streaming_latency.py \
  --model "$JEV_CHECKPOINT" --device cuda:0 --threads 4 \
  --decoder-cache --max-windows 40 --warmup-windows 0 --output cached-cold.csv \
  examples/audios/tasks/b758d43137757a7985c4c257.wav \
  examples/audios/tasks/a799352242fa2cf696135cfd.wav \
  examples/audios/tasks/1f80838329b26d99f8524e6d.wav
```

Omit `--decoder-cache` to repeat with the full prefix, or set `--warmup-windows 40` for a warmed run. Use a fresh process and output filename for each run. Both machines used Transformers 5.3.0 and its PyTorch gated-delta fallback. The GPU used CUDA 12.9 and PyTorch 2.8.0a0 (nv25.06), and the M4 used PyTorch 2.10.0. [Checkpoint checksum, AMI attribution and timing boundaries](README.md#recordings-systems-and-raw-measurements)
