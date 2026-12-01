# Calling Examples

Run from the repository root. The Python patterns use the
[Hugging Face environment](../docs/huggingface.md#dependencies) and `JevModel`.
Set `JEV_CHECKPOINT` to a complete HF checkpoint. The WAV files used below are
bundled in [audios/](audios/), with credits in [audio attribution](AUDIO_ATTRIBUTION.md).

Copy one pattern, choose `language = "en"` or `"zh"`, then replace the audio,
question and criteria as needed. Each selected prompt uses one language for
its question and candidate text. Noul retains the fixed protocol keys `true`
and `false`; their descriptions follow the question's language.

## Choice

Supply a question and a list of candidate answers. The selected candidate and
its probabilities are returned in the same names used in `criteria`.

```python
from qwen_audio_jev import JevModel

language = "zh"
prompts = {
    "en": {
        "question": "Which sound is most prominent in audio_0?",
        "criteria": ["Rain", "Road traffic", "Music", "Human speech"],
    },
    "zh": {
        "question": "audio_0 中最突出的声音是什么？",
        "criteria": ["下雨声", "道路交通声", "音乐", "说话声"],
    },
}

result = JevModel().predict(
    task="choice",
    question_id="sound",
    audio=["examples/audios/noul-reference.wav"],
    streaming=False,
    **prompts[language],
)
answer = result["answers"]["sound"]
print(answer["choice"])
print(answer["probabilities"])
```

The bundled input is a speech recording. For a different classification task,
replace the question and the entire candidate list together. Chinese questions
use Chinese candidate names, rather than English IDs with Chinese descriptions.
Keep any application-ID mapping outside the request.

## Noul

Describe a proposition and its true/false outcomes. This example uses two
recordings for speaker verification; single-recording questions use one audio path.

```python
from qwen_audio_jev import JevModel

language = "zh"
prompts = {
    "en": {
        "question": "Are audio_0 and audio_1 spoken by the same person?",
        "criteria": {"true": "Same speaker.", "false": "Different speakers."},
    },
    "zh": {
        "question": "audio_0 和 audio_1 是否由同一个人说话？",
        "criteria": {"true": "同一个说话人。", "false": "不同说话人。"},
    },
}

result = JevModel().predict(
    task="noul",
    question_id="same_speaker",
    audio=["examples/audios/noul-reference.wav", "examples/audios/noul-comparison.wav"],
    audio_roles=["reference", "comparison"],
    streaming=False,
    **prompts[language],
)
print(result["answers"]["same_speaker"]["noul"])
```

`noul` is the probability that the `true` outcome holds. The same calling form
works for synthetic speech, turn completion, sarcasm, speech presence and
overlap by replacing the proposition, outcome descriptions and audio inputs.

## Score

Provide level descriptions ordered from lowest to highest. Set `score_values`
explicitly to obtain a rating on the intended numerical scale.

```python
from qwen_audio_jev import JevModel

language = "zh"
prompts = {
    "en": {
        "question": "Rate the overall speech quality of audio_0 from 1 to 5.",
        "criteria": ["Very poor", "Poor", "Fair", "Good", "Excellent"],
    },
    "zh": {
        "question": "请对 audio_0 的整体语音质量进行 1 至 5 分评分。",
        "criteria": ["很差", "较差", "一般", "较好", "很好"],
    },
}

result = JevModel().predict(
    task="score",
    question_id="quality",
    audio=["examples/audios/score.wav"],
    score_values=[1, 2, 3, 4, 5],
    streaming=False,
    **prompts[language],
)
answer = result["answers"]["quality"]
print(answer["mapped_score"])
```

Here `mapped_score` is on the 1–5 scale; the native `score` is an expected level
index in 0–4. When changing the rating scale, update the question, ordered
criteria and `score_values` together. Pronunciation-related tasks retain their
reference utterance verbatim; see the [task tutorials](TASKS.md) for those inputs.

## Streaming

For these patterns, set `JEV_CHECKPOINT` to a matching streaming-trained Tiny
checkpoint with its tokenizer. Inputs are mono 16 kHz audio. Each decision
corresponds to 160 ms; `pad_final_chunk=True` permits a partial final chunk.

### Noul: current speech activity

```python
from qwen_audio_jev import JevModel

language = "zh"
prompts = {
    "en": {
        "question": "Is human speech active now?",
        "criteria": {"true": "Human speech is active now.", "false": "No human speech is active now."},
    },
    "zh": {
        "question": "当前是否有人类语音活动？",
        "criteria": {"true": "当前有人类语音活动。", "false": "当前没有人类语音活动。"},
    },
}

result = JevModel(variant="tiny").predict(
    task="noul",
    question_id="vad",
    audio=["examples/audios/noul-reference.wav"],
    streaming=True,
    pad_final_chunk=True,
    **prompts[language],
)
for step in result["steps"]:
    probability = step["response"]["answers"]["vad"]["noul"]
    print(step["time_seconds"], probability)
```

### Score: rolling signal-to-noise ratio

```python
from qwen_audio_jev import JevModel

language = "zh"
prompts = {
    "en": {
        "question": (
            "Score speech SNR over the past 1.28 seconds in ten levels 0 to 9.\n"
            "SNR boundaries in dB, from 0 to 9: -10, -5, 0, 5, 10, 15, 20, 25, 30."
        ),
        "criteria": [f"SNR level {i}." for i in range(10)],
    },
    "zh": {
        "question": (
            "请将过去 1.28 秒的语音信噪比划分为 0 至 9 共十个等级。\n"
            "各等级的分界值（分贝）为：-10、-5、0、5、10、15、20、25、30。"
        ),
        "criteria": [f"信噪比等级 {i}" for i in range(10)],
    },
}

result = JevModel(variant="tiny").predict(
    task="score",
    question_id="rolling_snr",
    audio=["examples/audios/tasks/9b82f5374786b74f7378e8d5.wav"],
    streaming=True,
    pad_final_chunk=True,
    **prompts[language],
)
for step in result["steps"]:
    if step["time_seconds"] < 1.28:
        continue
    answer = step["response"]["answers"]["rolling_snr"]
    print(step["time_seconds"], answer["score"], step["score_level"])
```

The SNR input is a bundled generated speech/noise mixture. `score` is the
expected level index; `score_level` is the highest-probability level. These
are level outputs, rather than a direct dB estimate. The example skips the
initial 1.28-second warmup. Use the labelled task's masks when evaluating
rolling windows. For incoming waveform packets, see the
[resident streaming session](../docs/streaming.md#receive-waveform-chunks-with-a-resident-model).
File-based streaming calls do not simulate audio-arrival latency.

## Command-line calls

The commands below default to Hugging Face. In the
[FunASR vLLM environment](../docs/vllm.md#installation), add `--backend vllm`
to use the same request fields with that backend.

The bundled JSON requests introduce the same interfaces:

```bash
qwen-audio-jev --input examples/choice.json
qwen-audio-jev --input examples/noul.json
qwen-audio-jev --input examples/score.json

# Use the streaming-trained Tiny checkpoint for these calls.
qwen-audio-jev --variant tiny --input examples/streaming_vad.json
qwen-audio-jev --variant tiny --input examples/streaming_snr.json
```

Pass the question and criteria directly to try the corresponding Chinese patterns:

```bash
# Choice
qwen-audio-jev --task choice --question-id sound \
  --question 'audio_0 中最突出的声音是什么？' \
  --criteria '["下雨声","道路交通声","音乐","说话声"]' \
  --audio examples/audios/noul-reference.wav

# Noul
qwen-audio-jev --task noul --question-id same_speaker \
  --question 'audio_0 和 audio_1 是否由同一个人说话？' \
  --criteria '{"true":"同一个说话人。","false":"不同说话人。"}' \
  --audio examples/audios/noul-reference.wav examples/audios/noul-comparison.wav \
  --audio-roles reference comparison

# Score
qwen-audio-jev --task score --question-id quality \
  --question '请对 audio_0 的整体语音质量进行 1 至 5 分评分。' \
  --criteria '["很差","较差","一般","较好","很好"]' \
  --score-values '[1,2,3,4,5]' --audio examples/audios/score.wav

# Streaming Noul
qwen-audio-jev --variant tiny --streaming --pad-final-chunk --task noul --question-id vad \
  --question '当前是否有人类语音活动？' \
  --criteria '{"true":"当前有人类语音活动。","false":"当前没有人类语音活动。"}' \
  --audio examples/audios/noul-reference.wav

# Streaming Score
qwen-audio-jev --variant tiny --streaming --pad-final-chunk --task score --question-id rolling_snr \
  --question '请将过去 1.28 秒的语音信噪比划分为 0 至 9 共十个等级。各等级的分界值（分贝）为：-10、-5、0、5、10、15、20、25、30。' \
  --criteria '["信噪比等级 0","信噪比等级 1","信噪比等级 2","信噪比等级 3","信噪比等级 4","信噪比等级 5","信噪比等级 6","信噪比等级 7","信噪比等级 8","信噪比等级 9"]' \
  --audio examples/audios/tasks/9b82f5374786b74f7378e8d5.wav
```

Add `--validate-only` to check request structure and local files without model
execution. For example:

```bash
qwen-audio-jev --input examples/noul.json --validate-only
```

## More task examples

The [31 task tutorials](TASKS.md) provide audio, complete requests and five
labelled records per task. Select a task and sample:

```bash
python examples/task_demo.py --task language --sample 1 --checkpoint "$JEV_CHECKPOINT"
```

Use the helper's existing `--question` and `--criteria` options to supply either
prompt language. For example, these calls use the same audio and candidate order:

```bash
python examples/task_demo.py --task language --sample 1 \
  --question 'Which language is spoken in audio_0?' \
  --criteria '["English","Mandarin Chinese","Japanese"]' \
  --checkpoint "$JEV_CHECKPOINT"
python examples/task_demo.py --task language --sample 1 \
  --question 'audio_0 中说的是哪种语言？' \
  --criteria '["英语","普通话","日语"]' \
  --checkpoint "$JEV_CHECKPOINT"
```

The task directories retain their original complete requests and labelled
records. Keep any application-ID mapping outside the model request when
changing candidate names. The examples above show how to call the interfaces;
recognition accuracy for newly supplied questions or recordings must be measured
separately.
