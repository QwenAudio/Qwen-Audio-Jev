# Which parts of a recording should I replay?

[中文指南](#中文指南) · [Example script](../examples/review_transcript.py) · [Score question](../examples/score.json)

[Start with just a recording](#review-a-recording-without-subtitles) or use an
existing transcript. Jev-Tiny estimates speech quality for each time interval. It never sees the words, speaker IDs or confidence from the recognizer.
A clear recording can still have the wrong words.
[Turn SenseVoice word timings into subtitles](#from-sensevoice-to-subtitles).
[Export SRT and WebVTT without weights](#export-srt-and-webvtt-from-asr-json).
If a whole sentence is missing, [look for speech outside the caption times](speech-regions.md#check-for-missing-captions).

**[Listen in your browser](https://qwenaudio.github.io/qwen-audio-jev/speech-quality/?lang=en)**. Start at low volume.
Play A, B and C, then pick the least clear clip to reveal the saved scores.
The three buttons play clips 1, 2 and 3 in recording order. No upload or
installation is needed.

[Download the practice files](https://qwenaudio.github.io/qwen-audio-jev/speech-quality/speech-quality.zip) (247 KiB).
Extract the ZIP into a separate folder. Play `clips/demo.wav` and open
`clips/demo.srt` alongside `clips-review/quality.vtt` in a text editor.
Match each interval to its rating and suggested replay order.
The commands below create a fresh copy from the repository.

## Listen now with just Python

From the repository root with Python 3.10–3.12, create a new file.

```bash
python examples/review_transcript.py --replay-demo listen.html
```

Open `listen.html` in a browser with JavaScript enabled. Lower the volume and
choose **Clip 2**. Playback starts at 3 seconds. Choose **Clip 1** to compare
the original reading. The buttons are in listening order. The audio stays in
recording order and continues until you pause it.

This offline exercise pairs a bundled reading and two noisy copies with
[ratings saved from a CPU run](../examples/quality_demo.vtt). It requires no
SDK or weights and runs no model. Use a new filename each time.

## Review a recording without subtitles

**Try saved ratings first.** From this repository's root, start with Python
3.10–3.12 and FFmpeg with `ffprobe` (tested with 7.1.1). Choose unused names.
This makes a nine-second practice WAV and adds chapters to a separate Matroska
audio file. It uses [saved ratings](../examples/quality_demo.ffmeta) for this
recording only. No SDK, weights or speech recognition are needed.

```bash
python examples/review_transcript.py --demo-inputs chapter-clips
python examples/review_transcript.py --audio chapter-clips/demo.wav --window-seconds 3 --validate-only
ffmpeg -n -i chapter-clips/demo.wav -f ffmetadata -i examples/quality_demo.ffmeta \
  -map 0:a:0 -map_chapters 1 -c:a copy demo-chapters.mka
ffprobe -v error -show_chapters -of json demo-chapters.mka
```

Check for three ready windows and chapters starting at 0, 3 and 6 seconds.
Open `demo-chapters.mka` in a player that shows Matroska chapters. Start at low
volume. Choose **Clip 2 | 2.12/5 | Replay 1** to hear the louder noise mix first.
Compare it with Clip 1. Chapter order follows the recording. Replay 1 marks
the lowest rating. If titles are missing, check the probe output and keep
`-map_chapters 1`. Adding `-map_metadata -1` stripped the titles in our test.

**Score a WAV on CPU.** Complete the [CPU setup](environment.md#run-jev-tiny-on-cpu)
and set `JEV_CHECKPOINT` to the original local Tiny snapshot. Try the WAV
from the previous step. To use your own recording, replace **both** WAV paths
with the same mono 16 kHz PCM16 file. For a stereo call, first
[preview and save the intended channel](https://github.com/QwenAudio/Fun-ASR/blob/5dc88ed2c65ebc1cf665542d87b70c93ad063f94/docs/realtime_demo_en.md)
locally. Use fresh output names. Once installed, scoring works offline.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python examples/review_transcript.py \
  --audio chapter-clips/demo.wav --window-seconds 3 --checkpoint "$JEV_CHECKPOINT" \
  --quality-track --chapters --output windows
ffmpeg -n -i chapter-clips/demo.wav -f ffmetadata -i windows/quality.ffmeta \
  -map 0:a:0 -map_chapters 1 -c:a copy rated.mka
```

Open `windows/player.html` and select the input WAV if you prefer a browser.
FFmpeg is optional for this route. The second command copies the audio without
re-encoding. Keep the recording and any identifying metadata private.

- Use `--window-seconds N` instead of `--transcript`. Choose a whole number
  from 1 to 30. A window can cut through a word or contain silence. This mode
  does not detect speech, transcribe or identify speakers. Check the sound
  before editing. A low score alone is no reason to delete audio.
- Windows start at zero and cover each sample once. A tail shorter than a
  second borrows time from the preceding window to make a full second.
  For one-second windows it joins the preceding window instead. A recording
  under one second stays unscored. Check `ready` with `--validate-only`.
- `review.json` gives actual sample boundaries in recording order, with
  `format` set to `windows`, the requested `window_seconds` and empty text.
  Allow temporary disk space for the cropped audio, about 115 MB per hour
  plus file overhead. Longer recordings have more clips to score.
- `--chapters` also works with transcripts. It writes `quality.ffmeta` with
  only the scored intervals and numeric labels, using a time base of 1/16000.
  No scores means only a header. Overlapping eligible intervals stop chapter
  export before the model loads. For those, omit `--chapters` and use
  `--quality-track` to keep both cues.

## Export SRT and WebVTT from ASR JSON

Have a transcript but no subtitle file? You can turn it into a pair of
tracks locally. Use Python 3.10–3.12 in a checkout. No model, recording,
SDK or FFmpeg is needed for conversion. For just this step you can also
download [review_transcript.py](../examples/review_transcript.py) on its
own and drop `examples/` from the command.

```bash
python examples/review_transcript.py --transcript meeting.json --export-captions tracks
```

Open the [caption checker](https://qwenaudio.github.io/qwen-audio-jev/caption-gaps/)
or extract the [offline checker](https://qwenaudio.github.io/qwen-audio-jev/caption-gaps/jev-caption-checker.zip)
and open `index.html`. Choose your original audio or video and **one** of
`tracks/timing.srt` or `tracks/timing.vtt` (up to 1 MiB in the checker).
Leave the third field empty. Select **Check and listen** to hear uncovered
time, including pauses. [Add Tiny predictions](speech-regions.md#check-for-missing-captions)
to compare speech on a matching mono 16 kHz PCM16 WAV.

Both tracks use numbered labels such as `Cue 1`. They omit words, speaker
fields and filenames. Timing can still be sensitive. To put **the words**
in a subtitle editor or player, explicitly opt in with a new directory.

```bash
python examples/review_transcript.py --transcript meeting.json --export-captions subtitles --include-text
```

You get `subtitles/captions.srt` and `subtitles/captions.vtt`. Use plain text.
Whitespace runs become a single space. Remove styled tags, control characters
and literal timing arrows first. WebVTT escapes `&`, `<` and `>`.
Check the result in your player before sharing.

- Inputs use [Whisper segments or Transformers chunks in seconds, whisper.cpp offsets or FunASR sentence_info in milliseconds](#use-a-json-transcript).
  Use one recording per file. Plain SRT and WebVTT also work.
- Times stay on the original clock, rounded to the nearest millisecond with
  ties up. Earlier starts come first. Overlapping cues remain separate.
  `skipped` counts blanks and cues with no duration after rounding.
- A missing end or reversed interval stops the export. Without media the
  converter cannot check duration or synchronize an offset recording.
  Choose a fresh directory on every run.

### Try a missing line

In a Linux shell at the repository root, generate nine seconds of audio and
remove the middle label from a copy of the FunASR example. The labels describe
edits to the recording. No ASR model runs.

```bash
python examples/review_transcript.py --demo-inputs practice
python - <<'PY'
import json
from pathlib import Path
source = Path("practice/funasr.json")
data = json.loads(source.read_text(encoding="utf-8"))
del data["sentence_info"][1]
with source.with_name("missing.json").open("x", encoding="utf-8") as f:
    json.dump(data, f)
PY
python examples/review_transcript.py --transcript practice/missing.json --export-captions partial
python examples/review_transcript.py --transcript practice/funasr.json --export-captions complete
```

Check `practice/demo.wav` with `partial/timing.vtt`. Replay **3.000–6.000 s**.
Switch to `complete/timing.srt`. There should be no gaps at the default
480 ms minimum. A time match cannot tell you whether the words are correct.

## From SenseVoice to subtitles

Have a short [SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall)
recording? Save the raw result **before** removing its language and event tags.
If you already have JSON with `text`, `words` and `timestamp`, skip the ASR step.

In the SenseVoice CPU example, reuse the first model (without VAD) and its
`audio` path. Run this in the same Python session. The file contains speech
content, so keep it local.

```python
import json

result = model.generate(input=audio, language="auto", use_itn=True,
                        output_timestamp=True, cache={})[0]
with open("sensevoice.json", "x", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False)
```

From the Jev checkout, point `--transcript` at the file you saved. Python
3.10–3.12 alone can export both tracks. Use a new folder for each run.

```bash
python examples/review_transcript.py --transcript sensevoice.json --export-captions subs --include-text
```

Open `subs/captions.srt` or `subs/captions.vtt`. With the English sample,
one CPU run produced a single cue from 0.870 to 7.170 seconds starting with
“The tribal chieftain”. Omit `--include-text` for numbered timing tracks.

To find the least clear audio, convert the **same recording** to a 16 kHz
mono PCM16 WAV without trimming it. After [Tiny CPU setup](environment.md#run-jev-tiny-on-cpu),
set `JEV_CHECKPOINT` to the original Tiny snapshot. Replace `recording.mp3` with your file path.

```bash
ffmpeg -n -i recording.mp3 -ac 1 -ar 16000 -c:a pcm_s16le recording.wav
python examples/review_transcript.py --audio recording.wav --transcript sensevoice.json --validate-only
python examples/review_transcript.py --audio recording.wav --transcript sensevoice.json \
  --checkpoint "$JEV_CHECKPOINT" --quality-track --output replay
```

Open `replay/player.html` and choose `recording.wav`. The player lists the
lowest rated clip first. A rating measures perceived sound quality. Check the
transcribed words by ear. Clips shorter than one second stay in the subtitles
but do not get a score.

- Use one raw result or a list containing only that result. Each word needs
  one non-overlapping pair of integer milliseconds. A nonempty
  `sentence_info` takes precedence when available.
- A pause of 800 ms or more starts a new cue. A word that would take the cue
  past eight seconds starts another. Tokens are never cut, and trailing
  punctuation stays with the preceding words. These are approximate boundaries.
- Keep the original spelling and spaces. If alignment is incomplete or the
  text was edited, export again with `output_timestamp=True` or supply SRT.

## Compare six formats on one recording

From the repository root, run these commands with Python 3.10–3.12. Use a new
directory. The first command writes a nine-second WAV, its source credit,
four JSON files, SRT and WebVTT. All six transcripts label the same edits
to the audio. This needs no ASR model, SDK or weights.

```bash
python examples/review_transcript.py --demo-inputs clips
python examples/review_transcript.py --audio clips/demo.wav --transcript clips/transformers.json --validate-only
python examples/review_transcript.py --audio clips/demo.wav --transcript clips/whisper_cpp.json --validate-only
```

Both checks should print `"total": 3` and `"ready": 3`. Open the files side
by side. The second clip spans **3 to 6 seconds**. In `transformers.json`
its `timestamp` is `[3, 6]`. In `whisper_cpp.json` the offsets are
`{"from": 3000, "to": 6000}`. Both select samples 48,000 through 95,999.
Try `whisper.json`, `funasr.json`, `demo.srt` or `demo.vtt` in the same way.

To score a file after [CPU setup](environment.md#run-jev-tiny-on-cpu), use
the original Tiny weights and a new output directory. Open
`clips-review/player.html`, select `clips/demo.wav` and try **Clip 2**.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python examples/review_transcript.py \
  --audio clips/demo.wav --transcript clips/whisper_cpp.json \
  --checkpoint "$JEV_CHECKPOINT" --quality-track --output clips-review
```

## Score the same clips on CPU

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
the edits. They were written for this example. Add `--quality-track` to generate a player with freshly computed ratings.

![Listening report showing the noisiest copy first, then the quieter mix and the original](assets/transcript-review.png)

In one offline CPU run, the louder noise mix scored **2.12**, the quieter mix
**3.77** and the original **4.50** out of five. These are model ratings for one
reading, with no listener votes or word error measurements.

## Jump to a subtitle in the original recording

If you have [SRT or WebVTT subtitles](https://www.funasr.com/en/blog/generate-subtitles-srt-vtt-from-audio-video.html),
use them directly. Keep the same start time for the recording and captions.
Prepare the CPU installation and local weights above. For a video with a
single audio track starting at zero, use FFmpeg to make the analysis WAV.
Skip the first line if you already have the matching mono 16 kHz PCM16 WAV.

```bash
ffmpeg -n -i meeting.webm -map 0:a:0 -ac 1 -ar 16000 -c:a pcm_s16le meeting.wav
python examples/review_transcript.py --audio meeting.wav --transcript meeting.srt --validate-only
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python examples/review_transcript.py \
  --audio meeting.wav --transcript meeting.srt --checkpoint "$JEV_CHECKPOINT" \
  --quality-track --output subtitle-review
```

1. Look for `"format": "srt"` and a positive `ready` count before scoring.
   Substitute `meeting.vtt` in both commands for WebVTT. The extension selects
   the parser. The file must be UTF-8.
2. Open `subtitle-review/player.html` and choose the original video or WAV.
   Pick a clip to jump to it. Playback is local. Try the WAV if your browser
   cannot decode the video. If a shorter file is rejected or the timing drifts,
   check cuts, offsets and the audio track. Duration alone cannot identify a file.
3. For another player, load `quality.vtt` as a separate subtitle track.
   `Clip 2 | 2.12/5 | Replay 1` means the second input cue is first to review.
   The file uses playback order and millisecond timestamps. Skipped cues are
   absent. A header alone means nothing was scored.

![Player showing clip 2 first, at 3 seconds in a local waveform video](assets/subtitle-player.png)

The screenshot pairs scores from the original WAV with a video of its waveform.
To compare subtitle formats, keep the WAV fixed. In this exercise, scoring
the audio decoded from an Opus WebM instead changed clip 2 from 2.12 to
2.27 and clip 3 from 3.77 to 4.01. The order stayed the same. These numbers
describe this recording and encoding only.

Use numbered SRT (`00:00:03,000 --> 00:00:06,000`) or plain WebVTT
(`WEBVTT`, a blank line, then cues like `00:03.000 --> 00:06.000`).
WebVTT hours and cue identifiers are optional. Put text below each timing
line and separate cues with a blank line. Multiline captions are supported.
Export plain cues without positioning, metadata blocks, timestamp maps or
`-->` in the text. Caption tags are shown literally. Invalid intervals stop
the run before model loading.

`--quality-track` also works with the JSON formats below. With your files,
the player and VTT contain times, ratings, clip numbers and ranks only.
The HTML and JSON **reports** still contain the words. Only the demo player
bundles its recording. Keep outputs private.

## Use a JSON transcript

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
| [Transformers ASR](https://github.com/huggingface/transformers/blob/aad13b87ed59f2afcfaebc985f403301887a35fc/src/transformers/models/whisper/tokenization_whisper.py#L1129-L1150) with `chunks` in **seconds** | `{"chunks":[{"timestamp":[0.25,1.25],"text":"Hello"}]}` |
| [whisper.cpp](https://github.com/ggml-org/whisper.cpp/blob/96ec4d9823e9d0211944172da35f9f29134af990/examples/cli/cli.cpp#L699-L752) with `transcription` offsets in **integer milliseconds** | `{"transcription":[{"offsets":{"from":250,"to":1250},"text":"Hello"}]}` |

- **FunASR CLI**. Keep the complete JSON file. Its `segments` use integer
  milliseconds. The script recognizes the `file`, `model`, `language`,
  `audio_duration_s` and `processing_s` fields together with each segment’s
  `timestamp`. Bare `segments` use Whisper seconds. If the export has no
  segments, run FunASR with `-f srt` and use the SRT file directly.
- **Transformers**. For a Whisper ASR pipeline, request `return_timestamps=True`
  and save the result for **one** recording with `json.dump`. Each chunk
  becomes one clip. Word timestamps often produce clips under a second.
  A missing boundary such as `[3.0, null]` stops the run before inference.
  Check the indicated chunk and export complete segments. The script never
  guesses an end from the next chunk or the length of the file.
- **whisper.cpp**. Use `whisper-cli --output-json` or `--output-json-full`
  when transcribing. Both use the segment's `offsets`. Display timestamps
  and nested token times are ignored. A segment's optional `speaker` appears
  as `spk` in the report. A turn marker alone does not identify a speaker.

In a CPU check with the same three cuts, the Transformers 5.3.0 Whisper
postprocessor and the whisper.cpp v1.9.6 JSON writer produced inputs that
yielded identical Jev-Tiny ratings. The test supplied fixed tokens and
segment boundaries. Different recognizers can choose different boundaries.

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
  partial millisecond in a millisecond-based export can end at the last sample boundary. For an
  out-of-range timestamp, verify the recording, time units and any edits first.
  Invalid input or a reused output directory exits with an error.

## 中文指南

[从 SenseVoice 逐词时间戳生成字幕](#从-sensevoice-导出字幕并复听)。

[只有录音也可以按秒复听](#没有字幕时按秒复听)。已经有转写稿时，可按时间戳裁出每段录音，让原版 Jev-Tiny 在 CPU 上按听感打分。模型只听音频，转写文字和说话人编号只用于定位。音质高的片段也可能有错字。
[将转写 JSON 导出为 SRT 和 WebVTT](#将转写结果导出为字幕)。如果漏了整句话，可以[找出有人声却没有字幕的区间](speech-regions.md#检查字幕有没有漏句)。

**[直接在浏览器试听](https://qwenaudio.github.io/qwen-audio-jev/speech-quality/?lang=zh)。** 先调低音量。听完 A、B、C 三段，选出听得最费力的一段，再看保存的评分。三个按钮按时间顺序对应第 1、2、3 段。无需安装或上传录音。

[下载练习文件](https://qwenaudio.github.io/qwen-audio-jev/speech-quality/speech-quality.zip)（247 KiB），解压到单独的目录。播放 `clips/demo.wav`，用文本编辑器并排打开 `clips/demo.srt` 和 `clips-review/quality.vtt`，对照每段的起止时间、音质分和复听顺序。下方命令可以在仓库中重新生成示例。

### 将转写结果导出为字幕

已经有 Whisper、Transformers、whisper.cpp 或 FunASR 的[带时间戳 JSON](#use-a-json-transcript)时，可以用 Python 3.10–3.12 在仓库根目录直接转换，无需录音、权重、SDK 或 FFmpeg。单独下载[转换脚本](../examples/review_transcript.py)时，去掉命令中的 `examples/` 即可。将输入文件名换成自己的，每次都用新的输出目录。

```bash
python examples/review_transcript.py --transcript meeting.json --export-captions tracks
```

打开[中文检查器](https://qwenaudio.github.io/qwen-audio-jev/caption-gaps/?lang=zh)，或解压[离线版](https://qwenaudio.github.io/qwen-audio-jev/caption-gaps/jev-caption-checker.zip)后打开 `index.html`，点击“中文”。选择原始音视频和 `tracks/timing.srt` 或 `tracks/timing.vtt` 中的一个，第三项留空，点“检查并复听”。浏览器接受最多 1 MiB 的字幕，无字幕区间可能包括静音。使用同一份单声道 16 kHz PCM16 WAV 时，还能[加入 Tiny 人声预测](speech-regions.md#检查字幕有没有漏句)进行对照。

默认字幕只有时间和 `Cue 1` 等编号，省略原文、说话人字段和文件名。时间也可能涉及隐私。如需把**原文**带进剪辑软件或播放器，请显式开启文字导出。

```bash
python examples/review_transcript.py --transcript meeting.json --export-captions subtitles --include-text
```

输出为 `subtitles/captions.srt` 和 `subtitles/captions.vtt`。连续空白合成一个空格。请先去掉样式标签、控制字符和时间箭头。WebVTT 会转义 `&`、`<` 和 `>`。

- 每个文件对应一条录音。Whisper 的 `segments` 和 Transformers 的 `chunks` 用秒，whisper.cpp 的 `offsets` 和 FunASR 的 `sentence_info` 用毫秒。也可输入普通 SRT 或 WebVTT。
- 起止时间四舍五入到毫秒，按开始时间排列，保留重叠。空白文字和取整后时长为零的条目计入 `skipped`。缺少终点或时间倒序时停止转换。转换时不读取媒体，请自己核对总时长和起点。
- 用[九秒练习](#try-a-missing-line)里的命令生成示例。将 `practice/demo.wav` 与 `partial/timing.vtt` 一起打开，复听 **3.000–6.000 秒**。换成 `complete/timing.srt` 后，默认应显示零处。时间对齐时仍需核对文字。

### 从 SenseVoice 导出字幕并复听

使用 [SenseVoiceSmall](https://modelscope.cn/models/iic/SenseVoiceSmall) 模型页第一个短录音示例。在同一个 Python 会话里沿用不带 VAD 的 `model` 和原音频路径 `audio`，运行[上方 Python 代码](#from-sensevoice-to-subtitles)。已有含 `text`、`words` 和 `timestamp` 的原始结果时，可直接保存为 `sensevoice.json`。请勿先清洗标签或改写正文。

在 Jev 仓库根目录运行，按需修改文件路径。只需 Python 3.10–3.12，输出目录须为新目录。

```bash
python examples/review_transcript.py --transcript sensevoice.json --export-captions subs --include-text
```

会生成 `subs/captions.srt` 和 `subs/captions.vtt`。用模型附带的普通话录音实测，字幕从 0.690 秒到 5.610 秒。省略 `--include-text` 则只导出编号与时间。

输入可为单条对象或仅含该对象的列表。每个词对应一对不重叠的整数毫秒时间戳。停顿达到 800 毫秒，或加上下一个词将超过 8 秒时，另起一条字幕。保留完整词和句尾标点。有非空 `sentence_info` 时优先使用原有分句。

需要按清晰度安排复听时，按[上方示例](#from-sensevoice-to-subtitles)把同一段原音频转成 16 kHz 单声道 PCM16 WAV，验证时间后用原版 Tiny 评分。打开 `replay/player.html`，选取 WAV，从列表第一条开始听。短于一秒的片段保留字幕，跳过评分。转写是否正确仍需听原音判断。

### 没有字幕时按秒复听

**先用保存的评分试一次。** 在仓库根目录准备 Python 3.10–3.12 和带 `ffprobe` 的 FFmpeg（实测 7.1.1）。选用尚不存在的目录和文件名。下面的命令会生成九秒练习录音，并将[保存的评分](../examples/quality_demo.ffmeta)写入另一个带章节的 Matroska 音频文件。评分只对应这份样音。无需 SDK、权重或语音识别服务。

```bash
python examples/review_transcript.py --demo-inputs chapter-clips
python examples/review_transcript.py --audio chapter-clips/demo.wav --window-seconds 3 --validate-only
ffmpeg -n -i chapter-clips/demo.wav -f ffmetadata -i examples/quality_demo.ffmeta \
  -map 0:a:0 -map_chapters 1 -c:a copy demo-chapters.mka
ffprobe -v error -show_chapters -of json demo-chapters.mka
```

确认 `ready` 为 3，三个章节分别从第 0、3、6 秒开始。用支持 Matroska 章节的播放器打开 `demo-chapters.mka`，调低音量。选 **Clip 2 | 2.12/5 | Replay 1** 听噪声较大的片段，再选 Clip 1 听原声。章节按录音时间排列，Replay 1 表示建议最先复听。看不到标题时先检查 `ffprobe` 的输出，保留 `-map_chapters 1`。实测额外加上 `-map_metadata -1` 会清除章节标题。

**再用 CPU 给录音打分。** 按 [CPU 安装步骤](environment.md#run-jev-tiny-on-cpu)准备环境，把 `JEV_CHECKPOINT` 设为本地原版 Tiny 权重目录。先用上一步生成的 WAV。换自己的录音时，将下方两处 WAV 路径都换成同一个 16 kHz 单声道 PCM16 文件。双声道通话可以先在本机[试听并保存指定声道](https://github.com/QwenAudio/Fun-ASR/blob/5dc88ed2c65ebc1cf665542d87b70c93ad063f94/docs/realtime_demo.md)。每次换新输出名。环境和权重准备好后可离线运行。

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python examples/review_transcript.py \
  --audio chapter-clips/demo.wav --window-seconds 3 --checkpoint "$JEV_CHECKPOINT" \
  --quality-track --chapters --output windows
ffmpeg -n -i chapter-clips/demo.wav -f ffmetadata -i windows/quality.ffmeta \
  -map 0:a:0 -map_chapters 1 -c:a copy rated.mka
```

只想在浏览器中复听，执行第一条命令后打开 `windows/player.html`，选择输入的 WAV 即可，无需 FFmpeg。第二条命令会复制音频，不重新编码。生成的文件含原声，也可能保留原录音的元数据，请妥善保管。

- 用 `--window-seconds N` 代替 `--transcript`，N 取 1 到 30 的整数。按时间切分可能切到半个字或整段静音，不做语音检测、转写或说话人识别。请听过再决定如何剪辑，避免仅凭低分删掉声音。
- 从第一个采样点开始，每个采样点只出现一次。末尾不足一秒时，从前一段借足一秒所缺的长度。若指定每段一秒，则将尾音并入前一段。整份录音不足一秒时不打分。先用 `--validate-only` 检查 `ready`。
- `review.json` 按原顺序记录实际采样边界，`format` 为 `windows`，`window_seconds` 为请求的秒数，文字为空。每小时录音需约 115 MB 临时音频空间，另需预留文件和运行记录的空间。片段越多，评分时间越长。
- 有字幕时也可用 `--chapters`。生成的 `quality.ffmeta` 以 1/16000 秒为单位，只写已评分区间、编号、评分和复听顺序。没有评分时只有文件头。可评分区间互相重叠时会在加载模型前报错，去掉 `--chapters`，改用 `--quality-track` 可保留重叠的字幕。

### 用字幕或转写稿复听

**只用 Python 试听。** 在仓库根目录用 Python 3.10–3.12 执行下面的命令，生成新文件。用启用了 JavaScript 的浏览器打开 `listen.html`，调低音量，点 **Clip 2** 从第 3 秒开始听，再点 **Clip 1** 对比原音。按钮按复听顺序排列，播放会沿原时间线继续，直到手动暂停。示例使用公开朗读和[已保存的 CPU 评分](../examples/quality_demo.vtt)，无需安装 SDK 或下载权重，不运行模型。

```bash
python examples/review_transcript.py --replay-demo listen.html
```

**在 CPU 上给三段录音评分。** 在仓库根目录用 Python 3.10–3.12 运行下方第一行。看到 `"ready": 3` 表示输入通过检查。这一步只用标准库。要生成报告，请先按 [Linux CPU 指南](environment.md#run-jev-tiny-on-cpu) 安装依赖，另行准备原版 Jev-Tiny 权重，并将 `JEV_CHECKPOINT` 指向本地模型目录。准备好后可离线执行。

```bash
python examples/review_transcript.py --demo --validate-only
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python examples/review_transcript.py \
  --demo --checkpoint "$JEV_CHECKPOINT" --previews 3 --output listening-demo
```

用浏览器打开 `listening-demo/review.html`，调低音量，先听第 2 段，再听第 1 段。三段都取自[同一段公开朗读](../examples/AUDIO_ATTRIBUTION.md)的前 3 秒，文字说明标记了加噪方式。一次 CPU 实测中，重噪声版 2.12 分、轻噪声版 3.77 分、原音 4.50 分。这个例子只展示排序方法，没有测量听众打分或识别准确率。

**用同一段录音对照六种格式。** 在仓库根目录下指定一个新目录 `clips`。下面三条命令只用 Python 标准库，生成九秒 WAV、音频来源说明和六份时间相同的示例文件。文字标注的是录音的处理方式，没有运行语音识别。

```bash
python examples/review_transcript.py --demo-inputs clips
python examples/review_transcript.py --audio clips/demo.wav --transcript clips/transformers.json --validate-only
python examples/review_transcript.py --audio clips/demo.wav --transcript clips/whisper_cpp.json --validate-only
```

两次检查都应显示 `"total": 3` 和 `"ready": 3`。查看第二段，Transformers 的时间是 `[3, 6]` 秒，whisper.cpp 的偏移是 `{"from": 3000, "to": 6000}` 毫秒。两者都选中从 48,000 开始、到 96,000 之前的采样点。还可以把文件名换成 `whisper.json`、`funasr.json`、`demo.srt` 或 `demo.vtt`。

按上面的 CPU 指南准备好模型后，可以直接给示例文件评分。打开 `clips-review/player.html`，选择 `clips/demo.wav`，点 **Clip 2** 复听。

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python examples/review_transcript.py \
  --audio clips/demo.wav --transcript clips/whisper_cpp.json \
  --checkpoint "$JEV_CHECKPOINT" --quality-track --output clips-review
```

**已有 SRT 或 WebVTT 字幕。** 可以直接加载[官网字幕教程](https://www.funasr.com/blog/generate-subtitles-srt-vtt-from-audio-video.html)中的两种格式。以下假设 `meeting.webm` 只有一条从零开始的音轨，`meeting.srt` 与视频起点一致。先完成上面的 CPU 安装和权重准备。已有匹配的单声道 16 kHz PCM16 WAV 可跳过 FFmpeg 转换。

```bash
ffmpeg -n -i meeting.webm -map 0:a:0 -ac 1 -ar 16000 -c:a pcm_s16le meeting.wav
python examples/review_transcript.py --audio meeting.wav --transcript meeting.srt --validate-only
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python examples/review_transcript.py \
  --audio meeting.wav --transcript meeting.srt --checkpoint "$JEV_CHECKPOINT" \
  --quality-track --output subtitle-review
```

1. 检查 `format` 为 `srt` 且 `ready` 大于零，再运行评分。用 VTT 时将两处 `meeting.srt` 换成 `meeting.vtt`。脚本按扩展名选格式，文件编码用 UTF-8。
2. 打开 `subtitle-review/player.html`，选择本机原视频或 WAV，点片段即可跳转。若浏览器不支持视频编码，可选评分时用的 WAV。提示文件过短或播放错位时，先核对剪辑、时间原点和音轨。时长相同也可能选错文件。
3. 也可把 `quality.vtt` 作为单独的字幕轨载入支持 WebVTT 的播放器。`Clip 2 | 2.12/5 | Replay 1` 表示输入的第二段得分 2.12，建议先听。字幕按播放时间排列，精确到毫秒。跳过的片段不写入，只有文件头表示没有片段获得评分。

使用带数字编号的普通 SRT 或以 `WEBVTT` 和空行开头的 VTT。两种时间格式见上方英文示例。时间行下方可有多行文字，每段之间留空行。请先去掉定位参数、元数据块、时间映射及正文中的 `-->`。字幕标签按原文显示。时间越界会在模型加载前报错。

`--quality-track` 同样适用于下方四种 JSON。处理自己的文件时，播放器和 VTT 只保存时间、序号、分数和复听顺序，不嵌入音视频、原文或说话人编号。两个复听报告仍包含原文，注意保密。内置示例的播放器自带试听音频。

比较字幕格式时，保持评分用的 WAV 不变。上图将原 WAV 的评分叠加到波形视频上。这次另从使用 Opus 编码的 WebM 解码再评分，第 2 段从 2.12 变为 2.27，第 3 段从 3.77 变为 4.01，复听顺序一致。结果只适用于这段录音和本次编码设置。

**已有 JSON 转写稿。** 准备有权处理的单声道 16 kHz PCM16 文件 `meeting.wav` 和时间原点相同的 UTF-8 转写文件 `meeting.json`。可参考上面的 FFmpeg 命令转换格式，保留开头的静音。每份文件只保存一条录音的结果，格式见[上方对照表](#use-a-json-transcript)。

- Whisper 原版的 `segments` 使用秒。FunASR 的 `sentence_info` 使用整数毫秒，可以是单条对象或只含一个对象的列表，`spk` 可省略。
- 使用 FunASR 命令行时请保留完整 JSON。脚本根据顶层的 `file`、`model`、`language`、`audio_duration_s`、`processing_s` 和每段的 `timestamp` 字段识别这种格式，按整数毫秒读取起止时间。只保留 `segments` 会按 Whisper 的秒处理。没有分段时，请用 `-f srt` 重新导出，直接使用 SRT 文件。
- 使用 Transformers 的 Whisper 语音识别流水线时，传入 `return_timestamps=True`，用 `json.dump` 保存单条结果。每个 `chunks` 条目按秒取一段。逐词时间戳往往导致片段不足一秒。遇到 `[3.0, null]` 等不完整时间，程序会在评分前指出出错的条目。请核对后重新导出，不要用录音总时长代替缺失的终点。
- 使用 whisper.cpp 的 `whisper-cli` 时可选 `--output-json` 或 `--output-json-full`。取 `transcription` 每段的 `offsets.from` 和 `offsets.to`，单位为整数毫秒，忽略显示用时间和词元时间。可选的 `speaker` 会保存在报告的 `spk` 字段里。说话人切换标记本身无法确定说话人编号。

在一次 CPU 实测中，固定相同的三段时间，分别用 Transformers 5.3.0 的 Whisper 后处理和 whisper.cpp v1.9.6 的 JSON 导出代码生成输入，Jev-Tiny 三段分数逐一相同。测试使用预设词元和时间，实际识别时分句可能不同。

流式结果请先[区分草稿和片段终稿](https://www.funasr.com/blog/funasr-realtime-streaming-asr.html)，避免重复导入。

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
