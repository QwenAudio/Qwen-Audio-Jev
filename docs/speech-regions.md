# Listen to speech regions before transcribing with Whisper

[中文指南](#中文指南) · [Find missing captions](#check-for-missing-captions) · [faster-whisper](#transcribe-just-the-gaps-with-faster-whisper) · [Streaming model guide](streaming.md)

Which part of a recording contains speech? Try a short reading with a long
pause. Play the whole WAV once, then use the two buttons to hear only the
selected regions. The original clock stays intact. A subtitle for the second
reading should still appear at the right time in the original file.

![Two selected regions separated by a pause on a 9.51 second timeline](assets/speech-regions.png)

## Try it without weights

From a Qwen-Audio-Jev checkout, use Python 3.10–3.12 and a browser with WAV
playback. Commands use a Linux shell. Choose a fresh output directory each time.

```bash
PYTHONPATH=src python3 examples/speech_regions.py --demo --output listen
```

Open `listen/listen.html` alongside `listen/demo.wav`. The bars show saved
Jev-Tiny CPU probabilities for human speech in 160 ms steps. Green regions
include context. The script needs no package installation, model download
or upload. It uses [these predictions](../examples/speech_regions_demo.json)
and the [bundled recording](../examples/audios/noul-reference.wav).

- The example selects **0.80–4.80 s** and **6.08–9.51 s**. Try listening to
  the unselected gap too. A speech detector can miss quiet words or select noise.
- To change the selection without rerunning Tiny, try
  `PYTHONPATH=src python3 examples/speech_regions.py --demo --threshold 0.8 --pad-ms 0 --output tight`.
  Listen for clipped beginnings. Thresholds depend on the input and runtime.
- To import the labels into Audacity, open the original WAV and import
  `labels.txt` as a label track. The three tab-separated fields are start
  seconds, end seconds and label. The file contains no transcript.

## Find speech in your own WAV

Use a short recording you can process locally. Follow the [Tiny CPU setup](environment.md#run-jev-tiny-on-cpu)
through setting `JEV_CHECKPOINT` to an original Tiny snapshot. This step needs
the inference dependencies and weights. Start in the repository root with
the environment active. For a first run use the demo WAV you just made.
Replace the path with a **mono 16 kHz PCM16 WAV** for your own recording.

```bash
audio=listen/demo.wav
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m qwen_audio_jev \
  --gpus 0 --checkpoint "$JEV_CHECKPOINT" --task noul --question-id vad \
  --question 'Is human speech active now?' --audio "$audio" \
  --streaming --pad-final-chunk --output vad.json &&
python examples/speech_regions.py --audio "$audio" --results vad.json --output review
```

Use the **same WAV** at every step. The exporter checks sample count and
step metadata but cannot identify a different recording of equal length or
verify how you phrased the question. Use one file result with question ID
`vad`. A batch JSONL, an SNR result or a partial packet sequence will fail.
For context limits see [streaming](streaming.md). Invalid input or an existing
output directory exits nonzero. Fix the cause and choose new output names.

Open `review/listen.html` and select the original WAV locally. The custom
listener contains probabilities and timing. It leaves out your audio and file
path. Keep the results private. The browser is for listening, not precise
editing. Use the sample indices for exact cuts.

## Check for missing captions

**[Check your media in a browser](https://qwenaudio.github.io/qwen-audio-jev/caption-gaps/)**.
Choose local audio or video and a plain SRT or WebVTT. Leave the predictions
empty to replay every uncovered interval of at least 480 ms, including pauses.
If you have ASR JSON, [export a timing track](transcript-review.md#export-srt-and-webvtt-from-asr-json).
Open the [offline ZIP](https://qwenaudio.github.io/qwen-audio-jev/caption-gaps/jev-caption-checker.zip)
after extraction and try `noise/meeting.wav`, `noise/omitted.srt` and
`noise/vad.json`. Tiny flags **3.000–3.680 s**. Select **Review all gaps,
including pauses** to hear the full **3.000–6.000 s**. This keeps the saved
speech probabilities unchanged.

The [practice SRT](../examples/speech_regions_partial.srt) labels the first
reading only. Which part of the audio needs another listen? From the repository
root on Linux, use Python 3.10–3.12 with two new output directories. The demo
uses saved probabilities and needs no model, installation or upload.

```bash
PYTHONPATH=src python3 examples/speech_regions.py --demo \
  --captions examples/speech_regions_partial.srt --output missing
```

Open `missing/listen.html` with `demo.wav` beside it. Play the whole recording,
then press the one replay button. The amber strip marks **6.240–9.510 s**.
Playback starts at **6.080 s** so you hear the lead-in too. The detector can
miss quiet speech and may select noise. Listen before changing a subtitle.

Give the second reading a label in a new copy. The labels describe the
exercise and contain no transcription.

```bash
( set -C
  { cat examples/speech_regions_partial.srt
    printf '\n2\n00:00:06,000 --> 00:00:09,510\n[Second reading]\n'
  } > missing/both.srt
) &&
PYTHONPATH=src python3 examples/speech_regions.py --demo \
  --captions missing/both.srt --output covered
```

Expect `{"regions": 0, "whisper_clip_timestamps": null}`. The labels now
cover both readings. Even an incorrect caption can cover speech in time.
Check wording separately.

### Use your own captions

First [generate vad.json from the same WAV](#find-speech-in-your-own-wav).
Keep the original time axis. With `audio` still set, replace `captions.srt`
with your own [plain SRT, WebVTT or timed JSON](transcript-review.md#compare-six-formats-on-one-recording)
from Whisper, whisper.cpp, Transformers or FunASR. Then run

```bash
PYTHONPATH=src python3 examples/speech_regions.py --audio "$audio" --results vad.json \
  --captions captions.srt --min-gap-ms 480 --pad-ms 160 --output gaps
```

- The checker subtracts the union of all nonblank, positive-duration cues
  from consecutive speech steps before adding context. Overlaps count once.
  Empty cue lists cover nothing. Each continuous remainder must reach
  `--min-gap-ms` (a positive integer, default 480). Lower it to check short replies.
- `gaps/gaps.vtt` marks those candidates on a separate track rounded to
  milliseconds. `caption_check.gaps` in `gaps/regions.json` gives their exact
  sample ranges. The outputs omit cue text, speaker IDs and source paths.
- Replay, `regions`, Audacity labels and Whisper ranges now target only those
  candidates **with context**. Adjacent windows can merge and include words
  you already captioned. Use `--pad-ms 0` to omit context. For the Whisper
  example below read `gaps/regions.json` in place of `review/regions.json`.
  Skip transcription on `null`. Leave out `--captions` and `--min-gap-ms` to
  export all selected speech again.

## Pass the intervals to Whisper

`review/regions.json` lists half-open `[start_sample, end_sample)` regions in
the original 16 kHz WAV. By default each step scoring at least 0.5 gets
160 ms of context on both sides. The exporter clips at the real audio edges,
then merges touching or overlapping regions. Set `--threshold` in [0, 1] and
`--pad-ms` in nonnegative whole milliseconds.

Read `whisper_clip_timestamps` for the comma-separated seconds expected by
[openai-whisper 20250625](https://github.com/openai/whisper/blob/v20250625/whisper/transcribe.py).
Starts round down and ends up to 10 ms. The last end is capped at the last
complete frame. Rounding can join intervals. A final fragment shorter than
a frame may have a label but no usable Whisper range.

**Skip transcription on JSON null.** An empty string or list makes this
version of Whisper process the entire file. With a separate local Whisper
installation, FFmpeg on PATH and a trusted local Whisper checkpoint, run
the following from the same directory. Point `WHISPER_FILE` to a Whisper
model file, separate from Jev. Keep `audio` set to the WAV used above.

```bash
export WHISPER_FILE="/absolute/path/to/whisper-model.pt"
python - "$audio" review/regions.json <<'PY'
import json, os, sys
from pathlib import Path

clips = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))["whisper_clip_timestamps"]
if not clips:
    print("No speech ranges to transcribe")
    raise SystemExit(0)

import whisper
checkpoint = Path(os.environ["WHISPER_FILE"]).resolve(strict=True)
model = whisper.load_model(str(checkpoint), device="cpu")
result = model.transcribe(sys.argv[1], clip_timestamps=clips,
                          condition_on_previous_text=False, fp16=False)
for segment in result["segments"]:
    print(segment["start"], segment["end"], segment["text"])
PY
```

For the demo, the value is `0.80,4.80,6.08,9.51`. Whisper still reads
the file to extract features. This option selects decoding windows. It
cannot guarantee word boundaries or make the omitted audio confidential.
[Already have a transcript? Review low-quality segments instead.](transcript-review.md)

## Transcribe just the gaps with faster-whisper

An SRT covers the first reading but misses the second. Listen to the
[gap exercise](#check-for-missing-captions) first. Open `missing/listen.html`
and choose **Download clip times in seconds (JSON)**. The file contains
`[{"start":6.08,"end":9.51}]`, including 160 ms of context before the gap.
This step works without ASR weights. The value is also in
`missing/regions.json` under `faster_whisper_clip_timestamps`.

For local CPU transcription, use Python 3.12 in a separate environment.
Set `FW_MODEL` to a trusted, already downloaded CTranslate2 Whisper directory
containing `model.bin`, `config.json`, `tokenizer.json` and any other files
shipped with the model. Keep the tokenizer local. Choose a model that
supports the language you pass. Run from the repository root. The reference run used faster-whisper 1.2.1.

```bash
python3.12 -m venv .venv-transcribe
. .venv-transcribe/bin/activate
python -m pip install faster-whisper
export FW_MODEL=/absolute/path/to/local/faster-whisper-model
PYTHONPATH=src python examples/speech_regions.py --demo \
  --captions examples/speech_regions_partial.srt \
  --faster-whisper-model "$FW_MODEL" --language en --output retry
python examples/review_transcript.py --transcript retry/transcript.json \
  --export-captions retry-subtitles --include-text
```

Check `retry-subtitles/captions.srt` or `captions.vtt` against the **original**
WAV. A second-reading cue starts at 6.080 s. These are clip times.
Review the words and boundaries before adding anything to an existing track.
The original SRT stays untouched. Omit `--include-text` to export numbered
placeholders instead. Keep `transcript.json` private even if you omit the text
from the subtitles.

For your own WAV, [generate the matching Jev predictions](#find-speech-in-your-own-wav)
in the Tiny environment first. In the transcription environment replace `--demo`
with `--audio "$audio" --results vad.json`, set the language and replace the SRT.
Omit `--captions` for all selected speech. Use a new output directory for each run.

- [BatchedInferencePipeline in 1.2.1](https://github.com/SYSTRAN/faster-whisper/blob/65882eee9f5cdbeeb2d877f1131d48cf241b327d/faster_whisper/transcribe.py#L425-L451)
  takes dictionaries in **seconds**. The comma-separated timestamps in the
  previous section are for a different interface. **Skip the call on null or
  an empty list.** Otherwise the pipeline can decode the entire recording.
  The script skips model loading and writes an empty segment list in this case.
- The script uses INT8 on CPU with up to eight clips per call. It keeps the
  entire waveform in memory. It skips regions shorter than 10 ms and divides
  continuous regions longer than 30 s evenly to avoid truncation. A cut can
  split a word. Recheck the join and any overlap with existing captions.
- Only the selected audio goes through the batch feature extractor. The
  standalone listener does not run ASR. To share timing without generating
  text, omit both `--faster-whisper-model` and `--language`.

## 中文指南

想在转写前检查哪里有人声，可以先听完整录音，再分别听两段候选区间。
中间的停顿仍保留在原录音里，第二段的时间不会提前。

**免权重试听。** 在仓库根目录使用 Python 3.10–3.12。下面是 Linux 命令。
每次运行请用新的输出目录。

```bash
PYTHONPATH=src python3 examples/speech_regions.py --demo --output listen
```

打开 `listen/listen.html`，保留同目录的 `demo.wav`，点右上角“中文”。
约 9.51 秒的录音由同一段朗读重复两遍组成。竖条是原版 Tiny 在 CPU 上
每 160 毫秒给出的语音概率。默认保留概率大于等于 0.5 的片段，前后各加
160 毫秒，合并接触或重叠的区间。绿色区域是 **0.80–4.80 秒** 和
**6.08–9.51 秒**。试着加上 `--threshold 0.8 --pad-ms 0`，改用新目录，
比较句首有没有被截断。低声说话可能漏检，噪声也可能被选中。

**换成自己的录音。** 按 [CPU 安装指南](environment.md#run-jev-tiny-on-cpu)
安装依赖并设置本地原版 Tiny 权重目录 `JEV_CHECKPOINT`。执行
[上面的两条命令](#find-speech-in-your-own-wav)，把 `audio` 换成有权使用的
短录音，格式为单声道 16 kHz PCM16 WAV。结果文件必须是这条录音的完整
语音活动预测，问题 ID 为 `vad`。不能用批量 JSONL 或信噪比结果替代。
输入有误或输出已存在会返回非零退出码，请核对格式、录音和输出路径。

打开 `review/listen.html`，在本地选择同一录音。报告保留了概率和时间，
不复制个人录音。仅凭时长无法识别错选的同长度文件。精确剪辑时用
`regions.json` 的起止采样点，包含起点、不包含终点。也可将 `labels.txt`
作为标签轨导入 Audacity，三列分别为起始秒、结束秒和标签。

**接入 Whisper。** [上方代码](#pass-the-intervals-to-whisper)需要另行安装
openai-whisper、FFmpeg，并准备可信的本地 Whisper 权重文件。
`whisper_clip_timestamps` 是以秒为单位的起止对，按 10 毫秒对齐，末尾只取
完整帧。值为 `null` 时直接跳过转写。给所测版本传空字符串或空列表会转写
整条录音。Whisper 仍会读取全文件提取特征。不要把选择区间当作音频脱敏。

### 检查字幕有没有漏句

**[用自己的音频或视频检查](https://qwenaudio.github.io/qwen-audio-jev/caption-gaps/?lang=zh)**。选择本机媒体和普通 SRT 或 WebVTT，第三项留空，默认复听至少 480 毫秒的无字幕区间，包含停顿。有转写 JSON 时，先[导出时间轨](transcript-review.md#将转写结果导出为字幕)。也可以解压[离线版](https://qwenaudio.github.io/qwen-audio-jev/caption-gaps/jev-caption-checker.zip)，打开 `index.html` 后切换到中文，使用 `noise` 目录下的 `meeting.wav`、`omitted.srt` 和 `vad.json`。Tiny 只标出 **3.000–3.680 秒**。勾选“复听所有无字幕区间，含停顿”可听到完整的 **3.000–6.000 秒**，预测值保持不变。

[练习字幕](../examples/speech_regions_partial.srt)只标了第一遍朗读。用 Python 3.10–3.12
在仓库根目录运行，无需安装依赖或下载权重。请选用尚不存在的输出目录。

```bash
PYTHONPATH=src python3 examples/speech_regions.py --demo \
  --captions examples/speech_regions_partial.srt --output missing
```

打开 `missing/listen.html`，保留同目录的 `demo.wav`。切换到中文后先听完整录音，
再点唯一的区间按钮。底部黄色条标出 **6.240–9.510 秒**，复听从 **6.080 秒**
开始，多留了 160 毫秒。用[上面的第二条命令](#check-for-missing-captions)在新文件里
补上第二遍的标签，再检查一次。此时区间数为 0，Whisper 时间戳为 `null`，应跳过转写。
这两条标签只标时间。低声说话可能漏检，噪声也可能被选中，字幕文字仍需人工核对。

检查自己的录音时，按[上文](#find-speech-in-your-own-wav)准备同一 WAV 的 `vad.json`，
在[检查命令](#use-your-own-captions)中把 `captions.srt` 换成同一时间轴的普通 SRT、
WebVTT 或带时间的 Whisper、whisper.cpp、Transformers、FunASR JSON。

- 先从连续人声里扣除有文字且时长大于零的字幕区间。重叠部分只扣一次，空列表不覆盖任何时间。
  `--min-gap-ms` 是剩余人声的最短连续时长，取正整数毫秒，默认 480。检查简短应答时可以调低。
- `gaps/gaps.vtt` 是独立的复听提示轨，四舍五入到毫秒。`gaps/regions.json` 中的
  `caption_check.gaps` 保留精确采样点。输出不写入字幕文字、说话人编号或原文件路径。
- 按钮、`regions`、Audacity 标签和 Whisper 区间都包含前后文，相邻区间可能合并。
  如果要去掉前后文，指定 `--pad-ms 0`。去掉 `--captions` 和 `--min-gap-ms` 可恢复导出全部人声。
  原字幕保持不变。

### 用 faster-whisper 补转漏掉的片段

先试[上面的漏句练习](#检查字幕有没有漏句)。打开 `missing/listen.html`，
切到中文，点击“下载以秒为单位的区间（JSON）”。文件只有
`[{"start":6.08,"end":9.51}]`，包含句首前 160 毫秒。下载区间无需识别模型。

按[英文示例](#transcribe-just-the-gaps-with-faster-whisper)创建独立的 Python 3.12 环境。
将 `FW_MODEL` 指向可信的本地 CTranslate2 Whisper 模型目录，需包含
`model.bin`、`config.json`、`tokenizer.json` 等原配文件。示例用英语模型支持的
`en`，中文录音请用支持中文的多语模型和 `--language zh`。该命令在 CPU 上运行。

- 查看 `retry/transcript.json`。如有文字，第二遍的字幕从原录音的 6.080 秒开始。
  `retry-subtitles/captions.srt` 和 `captions.vtt` 是独立的候选字幕，时间对应每段
  音频，精度未到词级。先复听，再手动合入原字幕。去掉 `--include-text` 可将导出的
  字幕改为编号。转写 JSON 仍含原文，请妥善保管。
- 用自己的录音时，先在 Tiny 环境生成 `vad.json`，回到识别环境后将 `--demo` 换成
  `--audio "$audio" --results vad.json`，替换字幕路径和输出目录。去掉 `--captions`
  会转写选中的全部人声。只想导出时间时，同时去掉模型和语言参数。
- 自行调用 1.2.1 批量接口时，读取 `regions.json` 的 `faster_whisper_clip_timestamps`，
  使用以秒为单位的对象列表。遇到 `null` 或空列表请直接跳过，否则可能转写整段。
  脚本会跳过不足 10 毫秒的区间，超过 30 秒的区间会均分，每次最多送入八段。
  整段波形仍会读入内存。切分处可能切到词中间，请复听确认。

## Verification and audio credit

The example was checked on Linux with Python 3.12, Transformers 5.3.0 and
the original Tiny model. CPU and L20Z produced the same regions on this
recording with the defaults. Whisper's feature extraction and seek loop
were checked with fixed decoder tokens. No ASR accuracy was measured.

[LibriSpeech](https://www.openslr.org/12/) test-clean 6930-75918-0000 by
Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The example adds half a second of leading silence and two seconds of
silence between repetitions. [Source details](../examples/tasks/speaker_verification/audio_sources.json).
