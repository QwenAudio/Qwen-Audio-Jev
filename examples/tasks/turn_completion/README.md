# Clip-level conversational turn completion

Five labelled records demonstrate the data format and task calls. Run commands
from the repository root. Use the publisher split. Completion at the end of a clip is separate from streaming speech activity.

## Audio setup

All five examples use public-source audio with per-file attribution and terms
in [audio_sources.json](audio_sources.json).

| Sample | Audio | Target preview |
| --- | --- | --- |
| 1 | [audio_0](../../audios/tasks/f6bcaeb0ba76bc35d427c459.wav) | `1.0` |
| 2 | [audio_0](../../audios/tasks/1954ae4c3f2bab111ac99030.wav) | `1.0` |
| 3 | [audio_0](../../audios/tasks/825d60da328ce53116825efa.wav) | `0.0` |
| 4 | [audio_0](../../audios/tasks/813ba18035a576f00a056c7e.wav) | `0.0` |
| 5 | [audio_0](../../audios/tasks/2eefebf3d839810a1d9f0847.wav) | `1.0` |

The complete inputs and targets are in [samples.jsonl](samples.jsonl).
[demo.json](demo.json) contains the first standalone inference request. Each
record includes public dataset identity, source ID, attribution and terms.

## Same pause, different decisions

Should a voice assistant reply or keep listening? Play samples **1** and **4** above.
[Compare the clips](compare_pauses.py) before and after adding exactly 512 ms of
silence to each. On one Tiny CPU run, sample 1 still looked complete (0.998)
and sample 4 still looked unfinished (0.186).

**同样多等 512 毫秒，应该接话还是继续听？** 先听上表的样例 **1** 和 **4**。
脚本给每条录音末尾都补上 512 毫秒静音，再让 Tiny 判断说话人是否说完。
一次 CPU 实测中，样例 1 的完成概率为 0.998，样例 4 为 0.186。

[Try it without installing anything](https://funaudiollm-qwen-audio-jev.hf.space/?demo=turn-completion). **Load A** uses sample 4 and **Load B** uses sample 1, both with the extra silence. Select **Check turn** to see the probability. The Space also accepts 0.1–30 seconds of your own audio. Choosing a file or recording sends audio to Hugging Face. For private clips, [run on CPU](#try-your-own-wav-on-cpu).

[免安装试用](https://funaudiollm-qwen-audio-jev.hf.space/?demo=turn-completion)。**Load A** 是样例 4，**Load B** 是样例 1，两段都补了静音。点击 **Check turn** 查看说完的概率。也可以换成 0.1–30 秒的录音。选择文件或录音就会把音频上传至 Hugging Face。私密录音请用[本机 CPU](#try-your-own-wav-on-cpu)。

After [CPU setup](../../../README.md#try-tiny-on-cpu), run from the repository root.
完成 [CPU 环境准备](../../../README.zh-CN.md#在-cpu-上试用-tiny) 后，在仓库根目录运行。

```bash
python examples/tasks/turn_completion/compare_pauses.py --validate-only
python examples/tasks/turn_completion/compare_pauses.py --checkpoint checkpoints/jev-tiny
```

```text
sample  label  original  +512 ms  action
     1      1  0.997322  0.997534  finish
     2      1  0.996636  0.997624  finish
     3      0  0.000009  0.000004  wait
     4      0  0.018087  0.185794  wait
     5      1  0.999947  0.999893  finish
```

The label describes the original clip (1 = finished, 0 = unfinished). The two
scores are `answers.turn_completion.noul`. The example chooses `finish` when the
second score is at least 0.5. Tune the threshold on your own conversations.
These five Smart Turn training clips illustrate the decision. They do not
measure accuracy or latency in a live assistant.

`label` 是原录音的标注，1 表示已说完，0 表示还没说完。两列分数都取自
`answers.turn_completion.noul`。示例中，补静音后的分数达到 0.5 就接话，低于
0.5 则继续听。请用自己的对话校准阈值。这五条 Smart Turn 训练样例只用于演示，
无法评估实时助手的准确率或延迟。

**Which speaker would you interrupt? / 哪位说话人会被打断？**

Run the same five pairs again with a lower threshold. Before running, use the
`+512 ms` column above to predict which action will change.

把阈值调低，再跑一遍同样的五组录音。先看上表的 `+512 ms` 一列，猜猜哪一行会改变决定。

```bash
python examples/tasks/turn_completion/compare_pauses.py --checkpoint checkpoints/jev-tiny --threshold 0.15
```

Only sample **4** (A) switches from `wait` to `finish` in this run. Its score
of 0.186 now clears the threshold even though the speaker has more to say.
Sample **1** (B) clears both thresholds. Try the
[Skydive walkthrough](https://www.funasr.com/en/blog/skydive-realtime-voice.html)
to see which parts of a voice app can update while it still listens.

这次只有样例 **4**（A）从 `wait` 变成了 `finish`。分数 0.186 已经超过新阈值，
但说话人还没说完。样例 **1**（B）在两种设置下都能接话。
在 [Skydive 交互解读](https://www.funasr.com/blog/skydive-realtime-voice.html)
里试试，用户还在讲话时，界面可以先更新哪些内容？

**Input format / 输入格式**
`samples.jsonl` includes labels. The script reads each `request` with
`load_examples` and sends only the requests to `infer_batch`. The CLI expects
one request per file with `--input` (see [demo.json](demo.json)) or one request per line with `--batch`.

`samples.jsonl` 带有标注，脚本只把每条记录中的 `request` 交给模型。
命令行单条请求可用 `demo.json`，批量推理的 `--batch` 文件则每行只放一个请求。

## Score a pause in memory

After [CPU setup](../../../README.md#try-tiny-on-cpu), load the model once.
At each speech boundary, pass the turn so far as mono 16 kHz signed PCM16
in little-endian order. Omit the WAV header. The example reads the frames
of sample 4 and appends 512 ms of silence. A live caller can supply the
same bytes directly from its audio buffer.

完成 [CPU 环境准备](../../../README.zh-CN.md#在-cpu-上试用-tiny) 后只需加载一次模型。
检测到停顿时，传入本轮到目前为止的单声道 16 kHz 有符号小端 PCM16 音频。
下面读取样例 4 的音频帧并追加 512 毫秒静音。实时应用可以直接传入缓冲区里的字节，
无需写文件。请去掉 WAV 文件头，保留录音原长，避免在开头补静音。

```python
import wave

from qwen_audio_jev.turn_completion import load_tiny, score_pcm

score = load_tiny("checkpoints/jev-tiny")
with wave.open("examples/audios/tasks/813ba18035a576f00a056c7e.wav", "rb") as clip:
    pcm = clip.readframes(clip.getnframes())
probability = score_pcm(score, pcm + bytes(8192 * 2))
print(f"{probability:.3f}")  # 0.186
```

Avoid padding the start of a short recording. Leading silence can change
the decision. For this example, padding to eight seconds raised the completion
probability from 0.186 to 0.641.

同一条样例如果在开头补静音至八秒，实测完成概率从 0.186 升到 0.641，
会改变使用 0.5 阈值时的判断。

## n8n

[Listen to A and B](https://qwenaudio.github.io/qwen-audio-jev/turn-completion/?lang=en)
and guess which speaker has finished. Both recordings end with the same added
512 ms of silence. The [workflow](n8n-turn.json) needs no API key or local model.

1. Open the JSON file on GitHub and choose **Download raw file**.
2. In a new n8n workflow, choose **Import from File** and select the JSON.
   Review **Public clips** and the two HTTP Request nodes before running.
3. Choose **Execute workflow**. Open **Reply** and **Keep listening** to see
   the original clip, the probability of a finished turn and the decision.
   Both branches stop there. Neither sends a message.

| Clip | Example `p_finished` | Output at a 0.5 threshold |
| --- | ---: | --- |
| [A](https://qwenaudio.github.io/qwen-audio-jev/turn-completion/a.wav) | 0.186 | Keep listening |
| [B](https://qwenaudio.github.io/qwen-audio-jev/turn-completion/b.wav) | 0.998 | Reply |

**Queue Jev-Tiny** submits two public WAV links to the
[Hugging Face Space](https://funaudiollm-qwen-audio-jev.hf.space/?demo=turn-completion).
**Collect results** reads the event stream for each request. **Read turn**
skips heartbeats and checks the final score against the action. If the Space
is asleep or busy, open it and retry once it is ready. An incomplete response
stops the run. This queued example is for recorded clips. For a live call,
use [LiveKit](#livekit-agents) or [Pipecat](#pipecat-turn-detection).

Keep private or signed URLs out of **Public clips**. Use the
[local CPU example](#try-your-own-wav-on-cpu) for private audio.
The Tiny weights use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

**在 n8n 里判断该不该接话**

[先听两段录音](https://qwenaudio.github.io/qwen-audio-jev/turn-completion/?lang=zh)。
两段末尾都补了 512 毫秒静音。打开[工作流文件](n8n-turn.json)，点击
**Download raw file**。新建 n8n 工作流，用 **Import from File** 导入 JSON。
检查 **Public clips** 和两个 HTTP 请求节点，点击 **Execute workflow**。
打开 **Keep listening** 和 **Reply** 查看两条分支的录音编号和完成概率。
这次实测 A 为 0.186，继续听，B 为 0.998，可以接话。两个分支都不会发消息。

示例只向 Hugging Face 发送两条公开 WAV 链接，无需密钥或本机模型。
请勿填入私密或带签名的链接。私密音频可用[本机 CPU](#try-your-own-wav-on-cpu)。
若服务正在休眠，先打开演示页，待启动后重试。排队结果不完整时工作流会停止。
实时通话请用下方的 LiveKit 或 Pipecat。Tiny 权重采用 CC BY-NC-SA 4.0 许可，限非商业用途。

## LiveKit Agents

A pause can mean “let me think” or “your turn”. Use [JevTurnDetector](../../../src/qwen_audio_jev/livekit.py)
to choose how long a LiveKit voice agent waits before committing a turn. The
detector uses audio only. Keep your existing STT, LLM and TTS services.

从当前仓库完成 [Tiny CPU 环境与权重准备](../../../README.md#try-tiny-on-cpu) 后，在仓库根目录运行。
先用两段录音看模型如何影响等待时间。回放无需房间、密钥或在线服务。

After [setting up Tiny on CPU](../../../README.md#try-tiny-on-cpu), run the
[offline replay](livekit_turn.py) from the current checkout. No room or API key is needed.

```bash
python -m pip install '.[hf]' livekit-agents livekit-plugins-silero
python examples/tasks/turn_completion/livekit_turn.py --checkpoint checkpoints/jev-tiny
```

```text
4  +200 ms  0.124128  wait
1  +200 ms  0.997845  reply
```

These are example CPU scores with LiveKit Agents 1.9.7. The replay sends 20 ms
frames, adds 200 ms of silence and waits for inference. Try `--audio my.wav`
with a 16 kHz mono PCM16 WAV up to 7.8 seconds long. In a live session, voice
activity detection (VAD) determines the boundary, so the scores can change.

回放固定补 200 毫秒静音，逐帧送入音频并等到评分完成。加上 `--audio my.wav`
可换成自己的录音，要求 16 kHz 单声道 PCM16 WAV，不超过 7.8 秒。真实会话由 VAD
确定停顿位置，分数会有变化。上面的 `reply` 表示采用较短等待时间。

### LiveKit session with SenseVoice

When someone pauses, their words may already be clear while their sentence is
still unfinished. [Run a local AgentSession](livekit_session.py) twice with the
same recording. First stop in the middle, then play the full sentence. Silero
detects a pause, [SenseVoiceSmall](https://github.com/QwenAudio/SenseVoice)
transcribes what it heard, and Jev estimates whether the speaker has finished.
The example stops at the first completed turn. It uses no room, microphone,
language model service or speech synthesis.

同一句话，先在中间停住，再完整播放。Silero 找到停顿，SenseVoiceSmall 转写已经
说出的内容，Jev 判断说话人是否说完。每次回放只取第一个完成的话轮，无需加入房间、
使用麦克风或连接对话和语音合成服务。

After the [Tiny CPU setup](../../../README.md#try-tiny-on-cpu), run these
commands in the Jev repository. The speech plugin is a **preview** from
[LiveKit Agents PR #6176](https://github.com/livekit/agents/pull/6176).
The link selects the tested source snapshot in the contributor's fork.
The first run may download SenseVoiceSmall from ModelScope.

先按上面的 Tiny CPU 指南准备环境和权重，再从 Jev 仓库根目录运行。语音识别插件
来自尚待合入的贡献分支，安装命令指定了本次测试的提交并校验文件。首次运行可能需要
从 ModelScope 下载 SenseVoiceSmall。

```bash
python -m pip install ".[hf]" livekit-plugins-silero "livekit-plugins-funasr @ https://codeload.github.com/zhifu-gao/agents/zip/c21c5c7727280d9f57c2ae95e725515d383cdf55#sha256=9a964cf2974af004ea88357ac2daf95e08864e1f19eb2586cba7882a097a888f&subdirectory=livekit-plugins/livekit-plugins-funasr"
python examples/tasks/turn_completion/livekit_session.py --checkpoint checkpoints/jev-tiny
```

[Play the bundled recording](../../audios/noul-comparison.wav). On a Linux CPU
with LiveKit Agents 1.9.8 the two replays produced the following results.

| Audio / 录音 | SenseVoice | Jev | Wait setting / 等待设置 |
| --- | --- | ---: | ---: |
| First 1.7 s / 前 1.7 秒 | Goliath makes a note. | 0.001 | 1.45 s |
| All 3.025 s / 完整录音 | Goliath makes another discovery. | 0.995 | 0.45 s |

Notice the period on **both** transcripts. At a threshold of 0.5, Jev still
gave the first clip more time. It listens to the audio, independently of the
punctuation. The delays are settings. VAD boundaries, predictions and actual
timings can vary. If Jev times out, the session uses its normal VAD timing.

[听原录音](../../audios/noul-comparison.wav)。表中是一次 CPU 实测。两次转写都加了
句号，但第一段还没说完。Jev 直接听音频，分数低于 0.5 时多等一秒。表中最后
一列是等待参数，实际停顿位置、评分和响应时间会有变化。若评分超时，会话沿用
正常的语音活动检测计时。

In another replay the same prefix became “Goliath makes a.” with the same
Jev score. On a separate Mandarin recording, even the unfinished clip scored
0.871 and got the shorter wait. Use this example to check the wiring, then
test the threshold on pauses from your own setting.

另一次回放中，同一段开头被转写成了“Goliath makes a.”，Jev 评分相同。
换一段普通话录音，没说完的片段也得到了 0.871 分，触发了较短的等待。
跑通示例后，请用自己场景中的停顿检验阈值是否合适。

Add `--audio my.wav` for a single utterance (16 kHz mono PCM16, up to 7.8 s).
If the input contains several pauses, the session can commit before the file
ends. The demo prints the transcript to your terminal. Use non-sensitive audio.

加上 `--audio my.wav` 可试一句自己的话（16 kHz 单声道 PCM16，最长 7.8 秒）。
多次停顿可能让会话提前提交。终端会显示转写结果，请用不含敏感信息的录音。

### Add the detector to an AgentSession

Load Tiny once at worker startup, before accepting audio. In a Python agent
with `stt`, `llm` and `tts` already configured, use [LiveKit turn handling](https://docs.livekit.io/agents/logic/turns/)
with local VAD. Use one detector per worker and call `detector.close()` after
closing all sessions. This setup assumes the agent controls turn detection.

在 Python 进程启动时加载并预热模型，保留已有的转写、语言模型和语音合成服务。
在由 Agent 控制接话时机的会话里使用本地 VAD。所有会话关闭后调用 `detector.close()`。

```python
from livekit.agents import AgentSession, TurnHandlingOptions
from livekit.plugins import silero
from qwen_audio_jev.livekit import JevTurnDetector

detector = JevTurnDetector.from_pretrained("checkpoints/jev-tiny")
session = AgentSession(
    stt=stt, llm=llm, tts=tts,
    vad=silero.VAD.load(min_silence_duration=0.38),
    turn_handling=TurnHandlingOptions(
        turn_detection=detector,
        endpointing={"min_delay": 0.45, "max_delay": 1.45},
        interruption={"mode": "vad"},
        preemptive_generation={"enabled": False},
    ),
)
```

Below the default threshold of 0.5, the agent allows a longer pause (1.45 s
here). Otherwise it uses the shorter delay (0.45 s). These are endpointing
settings, not guaranteed response times. If inference fails or exceeds the
default one-second timeout, LiveKit uses its VAD timing. Each stream keeps up
to eight seconds of mono audio and resamples to 16 kHz. The built-in CPU scorer reads PCM in memory.
A custom callback that takes a file path still receives a temporary WAV,
which is deleted when scoring ends.

低于默认阈值 0.5 时，会话允许更长的停顿（示例中为 1.45 秒），否则采用较短的
等待时间（0.45 秒）。实际响应时间还受推理和转写耗时影响。评分失败或超过默认
的 1 秒时限时，LiveKit 按 VAD 处理。每路最多保留最近 8 秒单声道音频，重采样到
16 kHz。内置 CPU 评分器直接读取内存中的 PCM。自定义文件路径回调仍会收到
临时 WAV 文件，评分结束后自动删除。

## Pipecat turn detection

[Watch the 34-second Pipecat replay](https://qwenaudio.github.io/qwen-audio-jev/turn-completion/?lang=en#pipecat) · [观看 34 秒 Pipecat 回放](https://qwenaudio.github.io/qwen-audio-jev/turn-completion/?lang=zh#pipecat)

With Python 3.11 or 3.12 and the [Tiny CPU setup](../../../README.md#try-tiny-on-cpu),
[replay samples 4 and 1](pipecat_turn.py) through Pipecat's turn stop strategy.
Both get 20 ms audio frames and the same scripted voice activity (VAD) boundaries.
The model loads once. No microphone, transcription service or API key is needed.

用 Python 3.11 或 3.12 完成 [Tiny CPU 配置](../../../README.zh-CN.md#在-cpu-上试用-tiny)，
再把样例 4 和 1 交给 Pipecat 的接话策略。脚本每帧送入 20 毫秒音频，预设语音
起止事件，模型只加载一次。无需麦克风、转写服务或 API 密钥。

```bash
python -m pip install '.[hf]' pipecat-ai
python examples/tasks/turn_completion/pipecat_turn.py --checkpoint checkpoints/jev-tiny
```

```text
4  +200 ms  0.124128  wait
1  +200 ms  0.997845  on_user_turn_stopped
```

Pipecat 1.19.0 defaults to 200 ms of VAD silence. Only sample 1 reached the
0.5 threshold and triggered the callback. This replay measures neither VAD
accuracy nor live latency. Add `--audio my-turn.wav` to try 16 kHz mono PCM16
up to 7.8 s, leaving room for the pause in the 8 s window. The built-in
scorer reads PCM directly in memory, without a temporary WAV or FFmpeg.

实测用 Pipecat 1.19.0，按其默认设置补 200 毫秒静音。只有样例 1 达到 0.5 阈值，
触发结束回调。回放无法衡量 VAD 准确率或实时延迟。加上 `--audio my-turn.wav`
可换用自己的 16 kHz 单声道 PCM16 录音，最长 7.8 秒，给 8 秒窗口留出静音。
内置评分器直接读取内存中的 PCM，无需写入临时 WAV 或启动 FFmpeg。

### Use Jev in a Pipecat Pipeline

After installing from this checkout, your bot can import the
[adapter](../../../src/qwen_audio_jev/pipecat.py) from any directory. To add
it to a separate bot environment with PyTorch already installed, use Git
and the command below. Set the checkpoint path relative to the bot's working
directory or use an absolute path. Create one analyzer per session.

从源码安装后，可在任意目录导入[接话模块](../../../src/qwen_audio_jev/pipecat.py)。
如果机器人的独立环境已有 PyTorch 和 Git，可用以下命令直接安装。请使用相对
机器人工作目录的权重路径或绝对路径，每个会话单独创建一个分析器。

```bash
python -m pip install 'qwen-audio-jev[hf] @ git+https://github.com/QwenAudio/Qwen-Audio-Jev.git' pipecat-ai
```

In a bot with `transport`, `stt`, `llm` and `tts` already configured, pass
16 kHz mono PCM16 through the STT processor to the user aggregator. Keep
`audio_passthrough=True` on Pipecat STT services. The aggregator uses Silero
VAD by default. Jev scores each pause and the stop strategy waits for text
before passing a completed turn to the LLM. After `wait`, a silence timeout
or session end can still flush pending text. The replay above disables
transcript waiting because it runs without STT.

在已配置 `transport`、`stt`、`llm` 和 `tts` 的机器人中，保留 Pipecat 转写服务的
`audio_passthrough=True`，让用户聚合器收到 16 kHz 单声道 PCM16 音频。默认由
Silero VAD 检测停顿，Jev 判断是否说完。策略等到有转写文本后才把已完成的发言
交给语言模型。`wait` 后若静音超时或会话结束，框架仍可能送出已有的转写。
上面的纯音频回放没有转写服务，因此关闭了转写等待。

```python
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair, LLMUserAggregatorParams,
)
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from qwen_audio_jev.pipecat import JevTurnAnalyzer, load_tiny

analyzer = JevTurnAnalyzer(load_tiny("checkpoints/jev-tiny"))
stop = TurnAnalyzerUserTurnStopStrategy(turn_analyzer=analyzer)
user_params = LLMUserAggregatorParams(user_turn_strategies=UserTurnStrategies(stop=[stop]))
pair = LLMContextAggregatorPair(LLMContext(), user_params=user_params)
pipeline = Pipeline([
    transport.input(), stt, pair.user(), llm, tts, transport.output(), pair.assistant(),
])
```

### Integration changelog / 接入记录

- **Current** · Tested with Pipecat 1.19.0. The SDK now includes the optional
  `qwen_audio_jev.pipecat` adapter and a Pipeline example.
  可选模块已随 SDK 打包，新增 Pipeline 用法，已用 Pipecat 1.19.0 验证。
- [#172](https://github.com/QwenAudio/Qwen-Audio-Jev/pull/172)
  ([`196f75eb`](https://github.com/QwenAudio/Qwen-Audio-Jev/commit/196f75eb5bee068e1ffa469a755454462d53bf3a))
  · Initial local turn analyzer and replay. 首次提供本机接话判断与回放。

## Try your own WAV on CPU

After [CPU setup](../../../README.md#try-tiny-on-cpu), try sample 4. Replace
`my-turn.wav` with a short clip ending where you want the assistant to decide.
Neither command adds silence.

完成 [CPU 环境准备](../../../README.zh-CN.md#在-cpu-上试用-tiny) 后，先试样例 4，
再把 `my-turn.wav` 换成自己的短录音。请将录音截到希望助手做判断的位置。
两条命令都不额外补静音。

```bash
python examples/task_demo.py --task turn_completion --gpus 0 --checkpoint checkpoints/jev-tiny --sample 4
python examples/task_demo.py --task turn_completion --gpus 0 --checkpoint checkpoints/jev-tiny --audio "my-turn.wav"
```

Read `answers.turn_completion.noul`. On the original sample 4, Tiny returned
0.018 in the run above. A higher value means the speaker sounds more likely
to have finished.

查看 `answers.turn_completion.noul`。上面实测的样例 4 原音得分为 0.018。
数值越高，表示说话人越可能已经说完。

## Run a demo

Preview and validate without weights. The last command uses one GPU.

前两条命令无需权重，最后一条使用一张 GPU。

```bash
python examples/task_demo.py --task turn_completion --sample 1 --print-request
python examples/task_demo.py --task turn_completion --sample 1 --validate-only
python examples/task_demo.py --task turn_completion --sample 1 --checkpoint "$JEV_CHECKPOINT"
```

Select any of the five samples with `--sample 1` through `--sample 5`. Use
`--question` and `--criteria` to change the prompt.

## Evaluate

Follow the [SmartTurn-v3.2 recipe](../../../benchmark/turn_completion/SmartTurn-v3.2/README.md)
for source acquisition, conversion, inference and metrics. Tutorial records are
not a complete benchmark, and historical report numbers are separate from new runs.

## Prepare data and fine-tune

Read the [data format guide](../../../finetune/README.md). Choice targets are
exact candidate keys, Noul targets are probabilities in 0–1, and Score targets
are continuous native levels in 0..K−1. Streaming targets/masks align to 160 ms steps.

Training uses [one visible GPU](../../../docs/environment.md#select-one-gpu). Validation runs without a GPU.

```bash
python finetune/train.py --data examples/tasks/turn_completion/samples.jsonl --validate-only
python finetune/train.py \
  --data examples/tasks/turn_completion/samples.jsonl \
  --checkpoint "$JEV_CHECKPOINT" --output runs/turn_completion-sft --trainable heads
```

The explicit evaluation-example flag is only for a throwaway format smoke test.
Use your own disjoint training data for real adaptation and untouched test data
for evaluation. Five tutorial records cannot establish training quality.
