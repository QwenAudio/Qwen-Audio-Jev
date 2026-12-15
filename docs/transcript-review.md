# Which parts of a transcript should I replay?

[中文指南](#中文指南) · [Example script](../examples/review_transcript.py) · [Score question](../examples/score.json)

You have a recording and a transcript. Before editing the whole thing, listen to the
passages with the lowest estimated speech quality. Jev-Tiny uses the timestamps to
find the audio. It never sees the words, speaker IDs or confidence from the recognizer.
A clear recording can still have the wrong words.

## Try three clips on CPU

Start at the root of this repository. With Python 3.10–3.12, check the example
without installing the SDK or downloading weights.

```bash
python examples/review_transcript.py --demo --validate-only
```

Look for `"total": 3` and `"ready": 3`. This checks the input and creates no report.
To listen, follow the [Linux CPU setup](environment.md#run-jev-tiny-on-cpu)
and point `JEV_CHECKPOINT` at a complete local **original Jev-Tiny** snapshot.
Model weights are a separate download. Once the environment and weights are
available, these commands work offline. Use a new output directory each time.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python examples/review_transcript.py \
  --demo --checkpoint "$JEV_CHECKPOINT" --previews 3 --output listening-demo
```

Open `listening-demo/review.html` in your browser. Start at low volume. Listen to
clip 2 first, then clip 1. All three use the same three seconds of
[LibriSpeech](../examples/AUDIO_ATTRIBUTION.md). The two noisy versions share
a seeded noise track at different levels. The demo's text labels describe
the edits. They were written for this example.

![Listening report showing the noisiest copy first, then the quieter mix and the original](assets/transcript-review.png)

In one offline CPU run, the louder noise mix scored **2.12**, the quieter mix
**3.77** and the original **4.50** out of five. These are model ratings for one
reading, with no listener votes or word error measurements.

## Use an existing transcript

Use a mono **16 kHz PCM16 WAV** and UTF-8 JSON for the same recording. Keep
the same time origin. For example, convert an existing single-track recording
without trimming it.

```bash
ffmpeg -n -i meeting.m4a -ac 1 -ar 16000 -c:a pcm_s16le meeting.wav
```

Choose one input format. Save the actual transcript as `meeting.json`.
You only need a JSON export from the recognizer. The review script loads no ASR model.

| Export | Minimal example for the same one-second clip |
| --- | --- |
| [Whisper JSON](https://github.com/openai/whisper/blob/main/whisper/utils.py) with `segments` in **seconds** | `{"segments":[{"start":0.25,"end":1.25,"text":"Hello"}]}` |
| [FunASR](https://github.com/modelscope/FunASR/blob/816a4df9ba5b933c65555abfcaf754beace532ad/funasr/utils/timestamp_tools.py) with `sentence_info` in **integer milliseconds** | `[{"sentence_info":[{"start":250,"end":1250,"text":"Hello","spk":0}]}]` |

A single FunASR object also works. Speaker IDs are optional. For streaming transcripts,
wait for [completed segments](https://www.funasr.com/en/blog/funasr-realtime-streaming-asr.html)
before exporting. A partial hypothesis can repeat audio from a later final result.

```bash
python examples/review_transcript.py --audio meeting.wav --transcript meeting.json --validate-only
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python examples/review_transcript.py \
  --audio meeting.wav --transcript meeting.json --checkpoint "$JEV_CHECKPOINT" \
  --previews 2 --output meeting-review
```

- Inspect `ready` before scoring. If it is zero, check the units and clip lengths.
  Only spans from 1 through 30 seconds enter this example's batch. Shorter or
  longer spans remain in the output as `empty`, `too_short` or `too_long`. Split
  long passages at pauses before retrying. Overlapping windows share audio.
- `review.html` sorts scored clips from lowest to highest. `--previews N` embeds
  the first N clips in that order (0–8, default 0). The audio is **inside the
  HTML file**. Both output files include the transcript. Keep them private.
- `review.json` keeps input order. `index` and `rank` start at one. Ties preserve
  input order. Read `quality` for the expected 1–5 rating. Keys `"0"` through
  `"4"` in `probabilities` correspond to ratings 1 through 5. Skipped rows have
  no rank, score or probabilities. The script uses one model worker and temporary
  WAVs for all eligible segments. Allow disk space for the sum of their durations.
- Each crop includes `start_frame` and excludes `end_frame`. Both are rounded up
  to sample boundaries. `start_ms` and `end_ms` describe the actual crop. A final
  partial millisecond in FunASR can end at the last sample boundary. For an
  out-of-range timestamp, verify the recording, time units and any edits first.
  Invalid input or a reused output directory exits with an error.

## 中文指南

已经有转写稿，想先听最需要复核的部分，可以按时间戳裁出每段录音，让原版 Jev-Tiny 在 CPU 上按听感打分。模型只听音频，转写文字和说话人编号只用于定位。音质高的片段也可能有错字。

**先试三段录音。** 在仓库根目录用 Python 3.10–3.12 运行下方第一行。看到 `"ready": 3` 表示输入通过检查。这一步只用标准库。要生成报告，请先按 [Linux CPU 指南](environment.md#run-jev-tiny-on-cpu) 安装依赖，另行准备原版 Jev-Tiny 权重，并将 `JEV_CHECKPOINT` 指向本地模型目录。准备好后可离线执行。

```bash
python examples/review_transcript.py --demo --validate-only
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python examples/review_transcript.py \
  --demo --checkpoint "$JEV_CHECKPOINT" --previews 3 --output listening-demo
```

用浏览器打开 `listening-demo/review.html`，调低音量，先听第 2 段，再听第 1 段。三段都取自[同一段公开朗读](../examples/AUDIO_ATTRIBUTION.md)的前 3 秒，文字说明标记了加噪方式。一次 CPU 实测中，重噪声版 2.12 分、轻噪声版 3.77 分、原音 4.50 分。这个例子只展示排序方法，没有测量听众打分或识别准确率。

**换成自己的录音。** 准备有权处理的单声道 16 kHz PCM16 文件 `meeting.wav` 和时间原点相同的 UTF-8 转写文件 `meeting.json`。可参考上面的 FFmpeg 命令转换格式，保留开头的静音。Whisper 的 `segments` 使用秒，FunASR 的 `sentence_info` 使用整数毫秒。两种 JSON 的最小示例见上表。FunASR 可以是单条对象或只含一个对象的列表，`spk` 可省略。流式结果请先[区分草稿和片段终稿](https://www.funasr.com/blog/funasr-realtime-streaming-asr.html)，避免重复导入。

```bash
python examples/review_transcript.py --audio meeting.wav --transcript meeting.json --validate-only
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python examples/review_transcript.py \
  --audio meeting.wav --transcript meeting.json --checkpoint "$JEV_CHECKPOINT" \
  --previews 2 --output meeting-review
```

- 先看 `ready`。本示例只给 1–30 秒的片段评分。空段、过短和过长的片段保留在报告中，分别标注 `empty`、`too_short` 和 `too_long`。时间越界会报错，请核对音频、单位和剪辑位置。长段可先按停顿切分。重叠段会各自保留重叠处的音频。
- 打开 `meeting-review/review.html`，按分数从低到高复听。`--previews 2` 会把最低分的两段音频直接嵌入 HTML，可选 0–8 段，默认 0 段。两个报告文件都含转写原文，请妥善保管。
- `review.json` 保留输入顺序，`index` 是原序号，`rank` 是复听顺序，均从 1 开始。同分按原顺序排列。`quality` 是 1–5 分的期望值，`probabilities` 的键 0–4 依次对应 1–5 分。跳过的片段没有分数和排名。
- `start_ms` 和 `end_ms` 对应实际裁剪边界，包含起点、不含终点。模型只加载一次，临时目录需容纳全部待评分片段。重复运行时使用新输出目录，已有文件不会被覆盖。
