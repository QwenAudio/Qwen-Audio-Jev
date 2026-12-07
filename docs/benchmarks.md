# Benchmark Results

## Choice

Accuracy and macro-F1 are percentages. **MMAU Full** combines Test Mini and Test.
A dash means not reported.

| Benchmark | Qwen-Audio-3.1-Jev accuracy ↑ | Qwen-Audio-3.1-Jev-Tiny accuracy ↑ | Qwen-Audio-3.1-Jev macro-F1 ↑ | Qwen-Audio-3.1-Jev-Tiny macro-F1 ↑ |
| --- | --- | --- | --- | --- |
| CochlScene | 79.16 | 78.24 | 78.96 | 78.08 |
| NSynth | 73.44 | 77.20 | 73.48 | 78.14 |
| NonSpeech7k | 92.69 | 92.41 | 92.35 | 92.55 |
| DiDiSpeech | 100.00 | 100.00 | 100.00 | 100.00 |
| MELD | 56.85 | 53.93 | 38.84 | 33.24 |
| MMAU Full | 79.23 | 71.79 | — | — |
| MMSU | 82.38 | 66.58 | — | — |
| MMAR | 67.70 | 52.90 | — | — |
| UrbanSound8K | 64.55 | 65.17 | 59.80 | 59.51 |
| LibriSpeech gender | 98.93 | 98.59 | 98.93 | 98.58 |
| MINDS-14 | 82.88 | 46.41 | 83.33 | 44.00 |
| Speech Commands v2 | 93.48 | 83.15 | 93.30 | 78.88 |
| FLEURS-20 | 99.10 | 40.10 | 99.10 | 36.34 |
| Samrómur-Age | 67.50 | 55.50 | 68.17 | 52.91 |

For a new Tiny measurement using the SDK example question on all 4,890 recordings
in the dedicated 12-class Speech Commands v2 test archive, see the
[reproduction guide](../benchmark/speech_command/SpeechCommands-v2/README.md) and
[per-recording results](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-Speech-Commands-v2-Test).

### ESC-50 with 50 candidate labels

Both original checkpoints answered “Which sound is most prominent in audio_0?”
twice for every ESC-50 clip. Order A shuffled the 50 labels deterministically
for each filename. Order B moved its first 25 labels to the end. Each clip,
question and label set was identical across checkpoints. Every Choice label was
also used as its own description.

| Measure | Qwen-Audio-3.1-Jev | Qwen-Audio-3.1-Jev-Tiny |
| --- | ---: | ---: |
| Accuracy, order A | 1,028/2,000 (51.40%) | 426/2,000 (21.30%) |
| Accuracy, order B | 1,023/2,000 (51.15%) | 484/2,000 (24.20%) |
| Same top label in A and B | 406/2,000 (20.30%) | 117/2,000 (5.85%) |
| Accuracy, two-pass probability mean | 1,551/2,000 (77.55%) | 747/2,000 (37.35%) |

The two-pass mean averages the probabilities for each **sound label** across
orders. It requires two forward passes per clip. The evaluation covers all
2,000 clips and five original folds, with 40 clips per class. Neither checkpoint
was fitted on ESC-50 for this run. Original pretraining overlap is unknown.

[Per-clip answers, all 400,000 probabilities, source audio and runnable manifests](https://huggingface.co/datasets/FunAudioLLM/Jev-ESC50-Base-Tiny-Option-Order/tree/6f34b4edddb812b51be473aaf5985e47cc1b993d) ·
[Standard benchmark runner](../benchmark/README.md) ·
[Try order A](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev?demo=esc50-order-a) ·
[Try order B on the same recording](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev?demo=esc50-order-b) ·
[Earlier Tiny evaluation](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-ESC50-Option-Order)

For a spoken-word example, [reverse the two French variety candidates](../benchmark/language/french-pronunciation-order/README.md) on eight human recordings of the same two words.

## Noul

Accuracy, ROC AUC, and EER are percentages. Brier scores use probabilities
on the 0–1 scale. A Noul response is a probability; applications choose their
own operating threshold. Segment-level activity and overlap results are distinct
from the Qwen-Audio-3.1-Jev-Tiny streaming VAD evaluation below.

| Benchmark | Qwen-Audio-3.1-Jev accuracy ↑ | Qwen-Audio-3.1-Jev-Tiny accuracy ↑ | Qwen-Audio-3.1-Jev ROC AUC ↑ | Qwen-Audio-3.1-Jev-Tiny ROC AUC ↑ | Qwen-Audio-3.1-Jev EER ↓ | Qwen-Audio-3.1-Jev-Tiny EER ↓ | Qwen-Audio-3.1-Jev Brier ↓ | Qwen-Audio-3.1-Jev-Tiny Brier ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| VoxCeleb1-O | 94.20 | 93.23 | 98.41 | 98.01 | 5.66 | 6.85 | 0.0471 | 0.0532 |
| Clotho-AQA | 77.14 | 69.67 | 84.14 | 77.00 | 22.36 | 29.28 | 0.1759 | 0.2344 |
| PodSarc | 99.86 | 99.86 | 100.00 | 99.98 | 0.13 | 0.23 | 0.0010 | 0.0014 |
| In-the-Wild synthetic speech detection | 69.04 | 69.46 | 72.55 | 78.70 | 33.36 | 27.94 | 0.2276 | 0.2029 |
| AMI segment-level speech activity | 93.70 | 91.30 | 98.49 | 96.36 | 5.20 | 8.40 | 0.0474 | 0.0743 |
| AMI speech overlap | 89.80 | 86.90 | 94.68 | 94.83 | 10.00 | 11.40 | 0.0910 | 0.1163 |
| Smart Turn v3.2 | 96.39 | 95.49 | 99.20 | 99.00 | 3.65 | 4.57 | 0.0314 | 0.0379 |

## Score

MAE and RMSE are computed on ratings **normalized to 0–1**. They are not
errors on the 1–5 MOS scale. Pearson and Spearman are correlations. For a
1–5 MOS response from this repository, pass `score_values=[1,2,3,4,5]` and read
`mapped_score`; see the [output protocol](input-output.md#score).

| Benchmark / dimension | Qwen-Audio-3.1-Jev MAE ↓ | Qwen-Audio-3.1-Jev-Tiny MAE ↓ | Qwen-Audio-3.1-Jev RMSE ↓ | Qwen-Audio-3.1-Jev-Tiny RMSE ↓ | Qwen-Audio-3.1-Jev Pearson ↑ | Qwen-Audio-3.1-Jev-Tiny Pearson ↑ | Qwen-Audio-3.1-Jev Spearman ↑ | Qwen-Audio-3.1-Jev-Tiny Spearman ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NISQA overall | 0.1110 | 0.1090 | 0.1405 | 0.1402 | 0.8164 | 0.8057 | 0.8113 | 0.7824 |
| NISQA noisiness | 0.1464 | 0.1468 | 0.1898 | 0.1856 | 0.6689 | 0.7253 | 0.7074 | 0.7581 |
| NISQA coloration | 0.0994 | 0.1035 | 0.1286 | 0.1324 | 0.7823 | 0.7684 | 0.7893 | 0.7413 |
| NISQA discontinuity | 0.1202 | 0.1040 | 0.1523 | 0.1333 | 0.8513 | 0.8617 | 0.8002 | 0.8328 |
| NISQA loudness | 0.1472 | 0.1443 | 0.1749 | 0.1731 | 0.7355 | 0.7153 | 0.6944 | 0.6963 |
| VoiceMOS/BVCC | 0.0969 | 0.0918 | 0.1222 | 0.1178 | 0.8673 | 0.8785 | 0.8616 | 0.8734 |
| SpeechOcean762 pronunciation accuracy | 0.2164 | 0.1572 | 0.2369 | 0.1810 | 0.4117 | 0.3291 | 0.4266 | 0.3499 |
| SpeechOcean762 fluency | 0.1612 | 0.0979 | 0.1866 | 0.1288 | 0.3906 | 0.4299 | 0.3747 | 0.4654 |
| SpeechOcean762 prosody | 0.1885 | 0.1212 | 0.2143 | 0.1445 | 0.3249 | 0.4025 | 0.3110 | 0.4196 |
| TMHINT-QI intelligibility | 0.1959 | 0.2340 | 0.2315 | 0.2813 | 0.6085 | 0.6415 | 0.6288 | 0.6767 |

## Qwen-Audio-3.1-Jev-Tiny Streaming

Qwen-Audio-3.1-Jev does not support this streaming interface. Qwen-Audio-3.1-Jev-Tiny emits a causal decision
every 160 ms. The interval describes the audio step, not measured wall-clock
inference latency. Rolling SNR uses ten levels over the preceding 1.28 seconds;
ordinal MAE is an error in levels, not dB.

| Benchmark | Metric | Qwen-Audio-3.1-Jev-Tiny |
| --- | --- | --- |
| AISHELL-4 VAD | Accuracy ↑ | 92.03% |
| AISHELL-4 VAD | F1 ↑ | 95.67% |
| AISHELL-4 VAD | Recall ↑ | 97.35% |
| AISHELL-4 VAD | ROC AUC ↑ | 89.88% |
| AISHELL-4 VAD | EER ↓ | 18.35% |
| Rolling SNR | Ordinal MAE ↓ | 0.6348 levels |
| Rolling SNR | Exact-level accuracy ↑ | 53.13% |
| Rolling SNR | Within one level ↑ | 88.79% |

For runnable requests, see [Task Demos](../examples/TASKS.md). For resident
sessions and numerical differences between inference paths, see
[Streaming Inference](streaming.md).
