# Overall perceived speech quality / NISQA

Use human MOS. For five levels, native target=MOS−1 and mapped output=MOS.

## Reproduce the LIVETALK call-quality ranking on CPU

Can a low Jev score help a reviewer find the calls that listeners rated worst? This run covers all 232 German speech clips in NISQA_TEST_LIVETALK. Eight talkers appear across 58 conditions, with four recordings per condition. The material includes mobile and VoIP calls and 32 anchor recordings. The same 24 listeners gave each clip an overall quality rating from 1 to 5. The data preparer checks all 5,568 individual ratings against the publisher's per-file mean opinion scores (MOS). [Corpus, license and attribution](https://github.com/gabrielmittag/NISQA/wiki/NISQA-Corpus#nisqa_test_livetalk) · [Original dataset](https://zenodo.org/records/4728081) · [Mittag et al., Interspeech 2021](https://www.isca-archive.org/interspeech_2021/mittag21_interspeech.html)

The original Jev-Tiny ran once per recording in FP32 on an Apple M4 with four CPU inference threads. It used the bundled overall-quality question and the original 48 kHz WAVs. The mapped output is the probability-weighted mean of levels 1 to 5. All results below use the raw predictions. [Scoring question and five levels](../../../examples/tasks/quality/demo.json)

| Measurement | Result |
| --- | ---: |
| Mean absolute error on the 1–5 scale | 1.747 MOS |
| Root mean squared error | 1.915 MOS |
| Spearman rank correlation, 232 individual recordings | 0.328 |
| Spearman rank correlation, 58 means of four recordings | 0.552 |
| Listener bottom tenth found in the model's bottom tenth | 19 / 26 (73.1%) |

A review budget of 10% selects the lowest 24 scores before ties. Including every tie at the boundary gave 26 listener-selected recordings (MOS ≤ 1.4167) and 24 model-selected recordings (score ≤ 3.2013). On the 1–5 scale, Tiny scored 186 clips at least 4, compared with 29 by the listeners. Rank 1 is the lowest quality. The CSV gives the human MOS, model score, ranks and five model probabilities for every recording, sorted in review order. [Per-recording results](livetalk-tiny-cpu.csv)

The recording `c02_f3.wav` illustrates a missed call. Seventeen listeners scored it 1, five scored it 2 and two scored it 3, for a mean of 1.375. Tiny gave it 4.874. It ranked 22 of 232 by listener score and 127 of 232 by model score. The publisher lists it as a fullband P.50 MNRU 25 dB anchor. A four-thread replay of the SDK's 16 kHz copy returned 4.874, consistent with Sulat's five-example observation. The measured rankings apply to these German clips and conditions. [Sulat's independent report](https://news.sulat.com/2026/12/03/qwen-audio-jev/) · [SDK example and audio attribution](../../../examples/tasks/quality/README.md)

Listen to the original noise anchor and compare a different clip from the same talker, recorded under the mobile-phone condition. The Space displays its own CPU result alongside the listener mean. [Listen to the noise anchor](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev?demo=quality-mnru) · [Listen to the mobile-phone clip](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev?demo=quality-mobile)

### Run the evaluation

From the SDK checkout, install the Tiny CPU dependencies and set `JEV_CHECKPOINT` to the original Tiny snapshot. [CPU setup](../../../docs/environment.md#run-jev-tiny-on-cpu) · [Tested model revision](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/tree/63057b786f90c0faf5a98ffaa285e05c9bb76a5d)

The default preparation reads the LIVETALK files from the publisher’s archive using HTTP ranges and checks the extracted files' SHA-256 inventory. If the full ZIP is already on disk, pass `--archive /path/to/NISQA_Corpus.zip` to use it offline. Gabriel Mittag, Babak Naderi, Assmaa Chehadi and Sebastian Möller provide LIVETALK for research under CC BY 4.0. The downloaded split contains their license and listening-test CSV.

```bash
python benchmark/prepare_livetalk.py --output data/livetalk

export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
run_dir=$(mktemp -d)
python benchmark/run.py --gpus 0 --data data/livetalk/test.jsonl \
  --checkpoint "$JEV_CHECKPOINT" --output "$run_dir/predictions.jsonl"
python -m benchmark.rank_livetalk --data data/livetalk/test.jsonl \
  --predictions "$run_dir/predictions.jsonl" --csv "$run_dir/call-ranking.csv"
```

The run receipt records the device, dtype, checkpoint identity and manifest digest. The published list uses test manifest SHA-256 `046762c03d193d6e19a4a3b91ec27ab612c6df7a6d8fc7b880c74ca1d8a4000c`. The SDK's general Score evaluator reports normalized errors on 0–1. Multiplying them by four gives the 1–5 error scale. Its rank correlation uses the native 0–4 score. With finite-precision probabilities, two near-identical predictions exchange ranks 214 and 215 on the mapped scale. Spearman is 0.328294 for native scores and 0.328240 for mapped MOS.

## Prepare another NISQA split

Source and publisher terms: [NISQA](https://github.com/gabrielmittag/NISQA). Follow the publisher's
download instructions, preserve its annotations and split membership, and place
local files under `data/quality/`. No organization-specific storage or account is required.

Prepare a CSV with `id,audio_0,target` and optional `audio_1,question,criteria`.
Use the publisher label field for target; Score targets must be converted to
native levels. Audio paths resolve against the CSV directory. Then convert it:

```bash
python benchmark/prepare.py --task quality --csv data/quality/labels.csv \
  --split test --output data/quality/eval.jsonl
```

For streaming, write aligned target/mask arrays directly in labelled JSONL;
scalar CSV cannot represent frame-aligned supervision. See the
[data schema and examples](../../../finetune/README.md).


## Infer and evaluate

Inference defaults to [one visible GPU](../../../docs/environment.md#select-one-gpu). For Tiny on CPU, add `--gpus 0` to `benchmark/run.py`.

```bash
python benchmark/run.py --data data/quality/eval.jsonl --validate-only
python benchmark/run.py --data data/quality/eval.jsonl \
  --checkpoint "$JEV_CHECKPOINT" --output runs/quality/predictions.jsonl
python benchmark/evaluate.py --data data/quality/eval.jsonl \
  --predictions runs/quality/predictions.jsonl --output runs/quality/metrics.json
```

Predictions must match example IDs exactly. Metrics are fractions, not
percentages. Score errors are normalized by K−1. The runner stores dataset and
checkpoint provenance with each completed run; see [the workflow](../../README.md).

Other reported NISQA results use their stated evaluation protocol. [Model benchmark tables](../../../docs/benchmarks.md)

See [the task tutorial](../../../examples/tasks/quality/README.md) for five data
format examples and fine-tuning commands. Keep test data out of real training.
