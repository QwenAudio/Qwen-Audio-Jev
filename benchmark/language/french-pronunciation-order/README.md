# Does reversing two French variety labels change a Choice decision?

Eight people recorded the French words *pâte* and *arbre* for Lingua Libre. For each word, the French Wiktionary lists two recordings from localities in Québec and two from localities in metropolitan France. Each person contributed one recording to this sample. The reference is the **place attached to the pronunciation in the dictionary**. The sources do not establish where a speaker grew up or how they identify their accent. [*pâte* entry](https://fr.wiktionary.org/w/index.php?oldid=39887655) · [*arbre* entry](https://fr.wiktionary.org/w/index.php?oldid=40066320)

Each recording was played twice with the question “Which variety of spoken French do you hear in audio_0?” and question ID `french_variety`. Only the order of the two Choice candidates changed. The descriptions were “French as spoken in Québec, Canada.” (`fr_CA`) and “French as spoken in metropolitan France.” (`fr_FR`). The prompt and audio filenames omit the word, author and location.

| Checkpoint | Matches with fr_CA first | Matches with fr_FR first | Choices changed | Matches after averaging |
| --- | ---: | ---: | ---: | ---: |
| Full Jev, GPU BF16 | 5/8 | 6/8 | 1/8 | 5/8 |
| Jev-Tiny, CPU FP32 | 4/8 | 4/8 | 2/8 | 4/8 |

The last column averages the two probabilities **by candidate name** and selects the larger mean. Neither run had a tied mean. Tiny's total stayed at 4/8 when the order changed, although two individual choices flipped. This eight-recording convenience sample of isolated words cannot establish accuracy on natural sentences, identify a speaker’s background, or determine which accents either model encountered in training.

## Reproduce

From the SDK repository root, use the [native SDK installation guide](../../../docs/dependencies.md). Download and verify the eight original WAVs into a new child directory. Repeating the command verifies an existing complete copy. The script leaves a conflicting file untouched.

```bash
CASE=benchmark/language/french-pronunciation-order
RUN=runs/french-pronunciation-order
mkdir -p "$RUN"
python "$CASE/case.py" prepare "$RUN/input"
```

Run the 16 requests with the original Tiny checkpoint. The recorded Tiny run used SDK 0.4.2, CPU FP32 and two threads.

```bash
TINY=$(python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny", revision="63057b786f90c0faf5a98ffaa285e05c9bb76a5d"))')
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 qwen-audio-jev --backend hf --gpus 0 \
  --checkpoint "$TINY" --batch "$RUN/input/requests.jsonl" --output "$RUN/tiny.jsonl"
python "$CASE/case.py" score "$RUN/tiny.jsonl"
```

The full run used an NVIDIA L20Z, BF16, the same SDK and the same 16 requests. To reproduce it on a GPU host with enough GPU and system memory, run the following commands.

```bash
FULL=$(python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("FunAudioLLM/Qwen-Audio-3.1-Jev", revision="92bd91d082284235276c410ce4f2199d6a7198be"))')
qwen-audio-jev --backend hf --gpus 1 --seq-length 2048 --checkpoint "$FULL" \
  --batch "$RUN/input/requests.jsonl" --output "$RUN/full.jsonl"
python "$CASE/case.py" score "$RUN/full.jsonl"
```

To check the published counts without downloading audio or models, run `python "$CASE/case.py" score "$CASE/tiny.jsonl"` or substitute `full.jsonl`. Both files contain the original probabilities from every pass. The summary includes the same counts for each word.

## Recordings and attribution

All eight recordings are licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Each person listed below both spoke and recorded the word. The guide downloads the original files unchanged. The [source manifest](case.json) includes the individual Commons description revisions, audio URLs, byte counts and SHA-256 hashes in batch order. Each recording corresponds to two consecutive result lines.

| Word | Label in Wiktionary | Speaker and recorder |
| --- | --- | --- |
| *pâte* | France (Paris) | [GrandCelinien](https://commons.wikimedia.org/w/index.php?oldid=760824430) |
| *arbre* | Canada (Sainte-Marie) | [Webfil](https://commons.wikimedia.org/w/index.php?oldid=1004998475) |
| *pâte* | Normandie (France) | [Roptat](https://commons.wikimedia.org/w/index.php?oldid=760825857) |
| *arbre* | Canada (Laurentides) | [Benoit Rochon](https://commons.wikimedia.org/w/index.php?oldid=751424927) |
| *pâte* | Canada (Shawinigan) | [DenisdeShawi](https://commons.wikimedia.org/w/index.php?oldid=1109668908) |
| *pâte* | Canada (Chicoutimi) | [Simon Villeneuve](https://commons.wikimedia.org/w/index.php?oldid=1251241479) |
| *arbre* | France (Vosges) | [LoquaxFR](https://commons.wikimedia.org/w/index.php?oldid=1287458971) |
| *arbre* | France (Lyon) | [WikiLucas00](https://commons.wikimedia.org/w/index.php?oldid=751425567) |
