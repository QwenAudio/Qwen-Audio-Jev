# Listen to speech regions before transcribing with Whisper

[中文指南](#中文指南) · [Streaming model guide](streaming.md)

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
report contains probabilities and timing. It leaves out your audio and file
path. Keep the results private. The browser is for listening, not precise
editing. Use the sample indices for exact cuts.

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
