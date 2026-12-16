# Input and Output

## One Question per Request

Choice, Noul, and Score share the same request format:

```json
{
  "task": "choice",
  "question_id": "instrument_family",
  "question": "Which instrument family is present in audio_0?",
  "criteria": {
    "bass": "Bass instrument",
    "guitar": "Guitar",
    "keyboard": "Keyboard instrument"
  },
  "audio": ["audios/choice.wav"],
  "audio_roles": ["input"]
}
```

Save the request as JSON in `examples/` to use the bundled audio and pass it
to `--input`. Relative audio paths in
JSON or JSONL are resolved against the directory containing that file.
Relative paths passed directly to `--audio` are resolved against the current
working directory. Use `question_id` to look up the response and put the
question text in `question`.

| Field | Meaning |
| --- | --- |
| `task` | `choice`, `noul`, or `score`. Also accepts the alias `type`. |
| `question` | The natural-language question. Also accepts the alias `instructions`. |
| `criteria` | Candidates, true/false descriptions, or ordered levels, depending on the task. |
| `score_values` | Optional for Score. A numeric value for each level. Providing it adds `mapped_score` to the response. |
| `audio` | One or two local audio file paths. |
| `audio_roles` | Optional. The role of each attachment: `input`, `reference`, or `comparison`. |
| `question_id` | Defaults to `q1`. The model reads this key in the system prompt’s `questions` object and returns the answer under the same key in `answers`. Changing it can change the probabilities. |
| `streaming` | Optional boolean, default false. Qwen-Audio-3.1-Jev-Tiny emits one decision every 160 ms. |
| `pad_final_chunk` | Optional boolean, default false. Explicitly zero-pad a final partial streaming chunk. |

Attachments are named `audio_0` and `audio_1` in input order. The roles
`reference` and `comparison` describe how to interpret the attachments and
preserve their input order. Each request accepts one question and up to two
attachments.

The response's `model` field identifies the loaded HF variant as
`qwen-audio-3.1-jev` or `qwen-audio-3.1-jev-tiny`. Batch output uses the same
identifiers in `response.model`.

## Actual Model Prompt

Both non-streaming variants place the task JSON in the System message and
contiguous audio spans in the User message. Audio descriptors contain only
`id` and `role`; questions and criteria are serialized as compact JSON.

```text
<|im_start|>system
You are an audio decision model. Base each answer on the supplied audio.

{compact task request JSON}<|im_end|>
<|im_start|>user
<|audio_start|>[audio_0 embeddings]<|audio_end|><decide>
```

For two attachments, concatenate their audio spans directly before `<decide>`.
No newline separates modalities or the query token. Standard chat role boundaries
retain their newlines. Decision heads read the hidden state of `<decide>` itself;
the model receives no User end marker, Assistant prefix, think template, or
placeholder answer. Sequence lengths and positions use the actual audio token count.

Use the tokenizer from the same aligned checkpoint. `<decide>` must be one
existing trained token; inference never adds a random embedding. See
[Streaming](streaming.md) for the Qwen-Audio-3.1-Jev-Tiny chunk interface.

## Choice

`criteria` accepts 2–64 distinct candidates in presentation order. For a list
such as `["dog", "rain"]`, the SDK uses each name as its own description,
producing `{"dog": "dog", "rain": "rain"}`. To omit the descriptions, pass
`{"dog": null, "rain": null}`. The descriptions are part of the model prompt
and can change the top answer. Keep both the order and the descriptions when
replaying a request. The [ESC-50 example](benchmarks.md#esc-50-with-50-candidate-labels)
includes the full inputs for two candidate orders. For two TTS recordings, the [pairwise voice preference example](pairwise-voice-preference.md) varies the audio and candidate orders independently and maps each probability back to the same recording.

When an encoder sorts object keys (for example, Go's `encoding/json`), use
an array of records in the SDK request to preserve each candidate's position
and description. This form is available in [SDK 0.5.0](dependencies.md#install-from-a-wheel)
and later. Save this request in `examples/` to replay the included recording.

```json
{
  "task": "choice",
  "question_id": "audio_content",
  "question": "What type of sound is primarily heard in audio_0?",
  "audio": ["audios/tasks/9b2fc975dcc5c77ddeb2bad6.wav"],
  "criteria": [
    {"name": "speech", "description": "Clear human speech"},
    {"name": "music", "description": "Musical instrument or singing"},
    {"name": "noise", "description": "Background or environmental noise"}
  ]
}
```

Use a distinct `name` and an explicit `description` (text or `null`) in
every record. The SDK builds the model's named criteria object in array
order. The SDK rejects repeated candidate names in this array. Starting with
[SDK 0.6.1](dependencies.md#install-from-a-wheel), the CLI also rejects
[duplicate JSON keys](https://github.com/QwenAudio/Qwen-Audio-Jev/pull/105).
The 0.6.0 CLI kept the last value for each repeated key.
When calling a service that expects the native `questions` object
directly, preserve the order of its named criteria in the serialized JSON.

Illustrative response:

```json
{
  "model": "qwen-audio-3.1-jev",
  "answers": {
    "audio_content": {
      "type": "choice",
      "choice": "music",
      "probabilities": {"speech": 0.15, "music": 0.8, "noise": 0.05}
    }
  }
}
```

`choice` is the highest-probability candidate. `probabilities` gives the
distribution over the candidates supplied in the request.

## Noul

`criteria` can be `[0, 1]` or an object with explicit descriptions of the
true and false outcomes:

```json
{"true": "Same speaker", "false": "Different speakers"}
```

Illustrative response:

```json
{"model":"qwen-audio-3.1-jev-tiny","answers":{"speaker_verification":{"type":"noul","noul":0.82}}}
```

`noul` is the probability that the proposition is true. For a binary result,
apply a threshold in your application, such as `p >= 0.5`. Choose the
threshold based on the relative costs of false positives and false negatives.

## Score

`criteria` contains 2–10 distinct level descriptions ordered from lowest to highest.

The raw output is `score = sum(i * p_i)`, where `i` is the zero-based level
index. The result ranges from 0 to K−1 for K levels. To also report the
score on the original scale, supply a numeric `score_values` entry for each level:

```json
{
  "task": "score",
  "question_id": "quality",
  "question": "Rate the perceived speech quality of audio_0.",
  "criteria": ["Very poor (1)", "Poor (2)", "Fair (3)", "Good (4)", "Excellent (5)"],
  "score_values": [1, 2, 3, 4, 5],
  "audio": ["audios/score.wav"]
}
```

`score_values` must contain exactly K finite numbers in strictly increasing
order. Use `--score-values '[1,2,3,4,5]'` on the CLI or
`score_values=[1, 2, 3, 4, 5]` with Python's `predict()`. Each JSONL row
can specify its own mapping.

The response retains `score` and adds `mapped_score = sum(p_i * value_i)`
and `score_mapping`. In the 1–5 MOS example, indices `0,1,2,3,4` map to
values `1,2,3,4,5`, so `mapped_score = score + 1` apart from floating-point
rounding.

**Set `score_values` explicitly to request a scale mapping.** Numbers in the
question or level descriptions are treated as text. The mapping affects the
response only. The model inputs and probabilities are the same either way.

Illustrative response:

```json
{
  "model": "qwen-audio-3.1-jev",
  "answers": {
    "quality": {
      "type": "score",
      "score": 2.3,
      "mapped_score": 3.3,
      "score_mapping": {
        "values": {"0":1,"1":2,"2":3,"3":4,"4":5},
        "formula": "mapped_score = sum(probabilities[i] * values[i])"
      },
      "legend": {"0":"Very poor (1)","1":"Poor (2)","2":"Fair (3)","3":"Good (4)","4":"Excellent (5)"},
      "probabilities": {"0":0.05,"1":0.10,"2":0.45,"3":0.30,"4":0.10}
    }
  }
}
```

Read `mapped_score` for the 1–5 MOS value in this example. The raw `score`
is the expected level index.

## JSONL Batch Output

Each nonempty input line is one request. Each output record contains the
original line number, question ID, and response. All requests in a batch use
the same checkpoint, runtime, GPU, and sequence length.

The CLI validates all input lines before inference. The default Hugging Face
backend loads one model and processor, processes requests sequentially, and writes each completed response. If a later request fails, the output retains earlier completed records.
With `--backend vllm`, one FunASR engine processes the requests in batches.
The CLI opens the output after batch inference returns and writes the responses
in input order. Choose a new output path for each run. See the
[batch commands for both backends](../examples/README.md#batch-requests).
