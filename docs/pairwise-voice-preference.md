# Check recording order in pairwise voice preferences

When comparing two TTS voices with Choice, swapping the recordings changes which voice occupies the first audio slot. Reversing the two entries in `criteria` changes which option the model reads first. Test both changes independently. For a voice-naturalness comparison, use two renditions of the same text.

| Trial | Recording in slots 0, 1 | Candidate keys in prompt order | Probability of physical recording A |
| --- | --- | --- | --- |
| 1 | A, B | `audio_0`, `audio_1` | `P(audio_0)` |
| 2 | A, B | `audio_1`, `audio_0` | `P(audio_0)` |
| 3 | B, A | `audio_0`, `audio_1` | `P(audio_1)` |
| 4 | B, A | `audio_1`, `audio_0` | `P(audio_1)` |

The example uses the same question, question ID, `input` roles and candidate descriptions for all four trials. In each request, `audio_0` always describes the first recording and `audio_1` the second.

## Run your pairs

Create a UTF-8 JSONL file with one unique ID per pair. List recording A first and B second. Paths are relative to this file.

```json
{"id":"sentence-01","audio":["voice-a/01.wav","voice-b/01.wav"]}
{"id":"sentence-02","audio":["voice-a/02.wav","voice-b/02.wav"]}
```

From the repository root, run the [pairwise example](../examples/pairwise_voice_preference.py) with a local checkpoint. Each pair adds four decisions to one resident model session. Use a separate manifest per language or voice combination for group-specific summaries.

Use [one visible GPU](environment.md#select-one-gpu) and keep the allocation from your scheduler.

```sh
python examples/pairwise_voice_preference.py \
  --checkpoint "$JEV_CHECKPOINT" --pairs pairs.jsonl > preferences.json
```

The default question is “Which recording has the more natural-sounding speaking voice?” Set `--question` to use your listening criterion. With the original Tiny checkpoint on CPU, use `--gpus 0`. [Environment setup](environment.md)

## Read the results

- `summary.second_slot_wins` counts trials where the second recording has strictly higher probability. Divide by `summary.trials` for the second-slot selection rate. The raw `choice` field can name a candidate on an exact tie. The audit counts equal probabilities separately.
- To see whether **candidate order** changes that rate, use `summary.second_slot_by_criteria_order`. In cell `01` the prompt lists `audio_0` first; in `10` it lists `audio_1` first. Each cell includes **both recording orders**. Divide its `second_slot_wins` by its own `trials`; exact ties are included in that denominator and reported in `slot_ties`. For example, the French full-checkpoint rows below give 6/16 and 16/16. The pooled 22/32 hides the difference.
- `audio_swap_flips` counts changes of **physical winner** when the recordings swap and candidate order stays fixed. `criteria_swap_flips` does the same when only candidate order changes. Each factor has two matched comparisons per pair. Comparisons containing an exact tie are counted separately in `audio_swap_tied` and `criteria_swap_tied`.
- Each pair includes the four raw probability vectors and `mean_p_a`, the average probability assigned to recording A after mapping each trial back to the underlying file. `unanimous` marks a strict four-way agreement. To examine uncertain preferences, retain the four probabilities and send disagreements for listening.

Averaging all four orders gives each configuration equal weight. To measure whether this improves a TTS ranking, compare it with independent listener preferences on held-out pairs. [Community report](https://github.com/QwenAudio/Qwen-Audio-Jev/issues/72)

Already have a `preferences.json` from an older run of this example? Recompute the breakdown from its saved trials using the current checkout. From the repository root, this prints only the two cells; it does not load a checkpoint or rerun inference.

```sh
PYTHONPATH=src python - <<'PY'
import json
from pathlib import Path
from examples.pairwise_voice_preference import summarize

pairs = json.loads(Path("preferences.json").read_text(encoding="utf-8"))["pairs"]
print(json.dumps(summarize(pairs)["second_slot_by_criteria_order"], indent=2))
PY
```

## Compare with listener votes on Taiwan Mandarin TTS

The zh-TW TTS Arena collected 74 ballots on 71 same-text pairs from 25 sentences. Listeners chose the recording they found more natural, pleasant to hear and correctly pronounced, or selected “平手 / 分不出” (tie / cannot distinguish) on eight ballots. Each endpoint combines a synthesis system and an input condition. The dataset keeps the original WAVs and counts votes for the same physical recording even when the Arena presented it second. [Listen to the pairs and inspect the votes](https://huggingface.co/datasets/FunAudioLLM/Jev-TTS-Listener-Preference-zh-TW) · [Original Arena ballots](https://huggingface.co/datasets/JacobLinCool/zh-tw-tts-arena-votes/tree/bf3c55d532ba402b78fd6836916d04ed8e3b5291)

From the repository root, the following commands rebuild the inputs, run Tiny on CPU with the study question, and compare the four-order predictions with the individual ballots. For the original full checkpoint, set `JEV_CHECKPOINT` to its local directory and change `--gpus 0` to `--gpus 1`. The agreement denominator is the 66 ballots that chose a recording. Listener ties are reported separately, and 68 pairs received just one ballot.

```sh
hf download FunAudioLLM/Jev-TTS-Listener-Preference-zh-TW \
  evaluation/prepare.py evaluation/score_votes.py evaluation/protocol.json --repo-type dataset --local-dir arena-study
python arena-study/evaluation/prepare.py --output arena-study/inputs
python examples/pairwise_voice_preference.py --checkpoint "$JEV_CHECKPOINT" --gpus 0 \
  --pairs arena-study/inputs/pairs.jsonl --question '哪一段語音比較自然、好聽、發音正確？' > arena-study/tiny.json
python arena-study/evaluation/score_votes.py arena-study/inputs/gold.csv arena-study/tiny.json
```

## English and French TTS example

We ran the original full Jev checkpoint in BF16 on one NVIDIA L20Z and Tiny in FP32 on an Apple M4 CPU. Both checkpoints received exactly the same 32 WAVs and English question. Each language contributed eight sentences rendered by the same two voices, making 16 pairs and 64 decisions per checkpoint. Each count below has 16 trials or matched comparisons in its denominator. [Full checkpoint](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev/tree/92bd91d082284235276c410ce4f2199d6a7198be) · [Tiny checkpoint](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/tree/63057b786f90c0faf5a98ffaa285e05c9bb76a5d)

| Checkpoint | Audio locale | Second slot wins with keys 0,1 | Second slot wins with keys 1,0 | Physical winner flips on audio swap | Physical winner flips on candidate swap |
| --- | --- | ---: | ---: | ---: | ---: |
| Full | en-US | 9/16 | 16/16 | 11/16 | 7/16 |
| Full | fr-FR | 6/16 | 16/16 | 12/16 | 9/16 |
| Tiny | en-US | 12/16 | 12/16 | 8/16 | 0/16 |
| Tiny | fr-FR | 15/16 | 13/16 | 12/16 | 2/16 |

The full model assigned exactly 0.5 to each slot on one French trial with keys 0,1. It returned the first candidate in that tie. This table counts strict wins and flips. For the French full-model row, one of the 16 matched comparisons in each swap column involved the tie.

With the full model, recording order and candidate order both changed which voice won. All 16 pairs had at least one disagreement or tie across the four configurations. These counts describe two voice pairs and this wording. The corpus contains no listener rankings, so it cannot establish which voice sounds better or how the results carry over to another corpus.

The [input recipe](../benchmark/voice_preference/piper_order/README.md) regenerates the fixed WAVs and a ready-to-run manifest. In the [128 trial rows](../benchmark/voice_preference/piper_order/trials.csv), `p0` and `p1` are the probabilities of the first and second audio slots, `p_a` follows physical recording A, and `choice` is the label returned by the model. The CSV spells the two candidate orders as `01` and `10`.
