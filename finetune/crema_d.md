# Train Jev-Tiny on what listeners heard in CREMA-D

How many listeners would describe a recording as happy? CREMA-D publishes the emotion an actor was asked to portray and the votes from people who heard the recording. For [the tutorial's “joy” clip](../examples/audios/tasks/91d63d7a792a37b2ff8ac626.wav), four of eight audio-only listeners chose neutral, two fear, one anger and one disgust. None chose happy. The Choice example asks about the acting instruction. Here the Noul target for happy is `0/8 = 0.0`. [Five examples with listener votes](../examples/tasks/emotion/README.md#what-did-listeners-hear) · [Publisher's vote table](https://github.com/CheyneyComputerScience/CREMA-D/blob/1658cd342dff90010aa843eaeebd53610a08b1dc/processedResults/tabulatedVotes.csv)

On this WAV the original Tiny model selected `joy` for the tutorial Choice question. For the separate listener question below, original Tiny returned **0.9794** and the tuned Noul head returned **0.0723** on CPU. The observed fraction was **0/8**. The browser comparison lets you play the clip or upload your own recording. [Try the listener-vote comparison](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev?demo=listener-joy) · [Download the head and CPU scoring script](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-CREMA-D-Listener-Joy) · [Original Tiny weights](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/tree/63057b786f90c0faf5a98ffaa285e05c9bb76a5d)

## Prepare audio and targets

Start in the Jev repository with Git LFS installed. Choose new directories for the corpus and the generated manifests. The audio stays in the corpus directory.

```bash
export JEV_SOURCE="$PWD"
export CREMA="$PWD/runs/CREMA-D"
export DATA="$PWD/runs/crema-joy"
mkdir -p "$PWD/runs"
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/CheyneyComputerScience/CREMA-D.git "$CREMA"
GIT_LFS_SKIP_SMUDGE=1 git -C "$CREMA" checkout --detach 1658cd342dff90010aa843eaeebd53610a08b1dc
git -C "$CREMA" lfs pull --include="AudioWAV/*" --exclude=""
python finetune/prepare_crema_d.py --corpus "$CREMA" --output "$DATA" --emotion joy
```

Choose one of `anger`, `disgust`, `fear`, `joy`, `neutral` or `sadness`. Each row asks whether an audio-only listener would choose that emotion. For `joy`, the question is “Would a listener hearing only audio_0 describe the delivery as happy?” The question ID stays `listener_vote`. The target equals the number of votes for the requested emotion divided by the number of audio-only responses to that clip. A clip with one happy vote out of nine has target `1/9`. All six counts are preserved under `provenance.voice_votes`.

| Split | Actors | Clips |
| --- | ---: | ---: |
| Training | 72 | 5,886 |
| Validation | 9 | 732 |
| Test | 9 | 738 |
| Tutorial actor 1001 | 1 | 82 |

The recipe reserves actor 1001 for `demo.jsonl` and assigns the other actors by a fixed hash of their IDs. Every actor appears in exactly one split. The recorded split is in `splits.json`. Listeners rated MP3 presentations; the recipe uses the corresponding WAVs. The publisher flags four recordings with missing, silent or mismatched presentation audio. The recipe excludes their IDs from all manifests and lists them in `splits.json`. The remaining 7,438 clips include 644 with tied top votes. [Publisher's audio exceptions](https://github.com/CheyneyComputerScience/CREMA-D/blob/1658cd342dff90010aa843eaeebd53610a08b1dc/README.md#audio-files) For joy, 1,893 recordings have targets strictly between zero and one. Face-only and audiovisual votes are separate judgments in CREMA-D.

## Validate and train with FunASR

Prepare the [FunASR training checkout and Tiny checkpoint](https://github.com/modelscope/FunASR/blob/02926a2e583ceecc75a049c6f75085b64be87da9/examples/qwen_audio_jev/finetune/README.md). Set `RECIPE` to its `examples/qwen_audio_jev/finetune` directory and `JEV_CHECKPOINT` to the local original Tiny checkpoint. The first command only needs the source checkouts and audio.

```bash
python "$RECIPE/train.py" --jev-source "$JEV_SOURCE" --train "$DATA/train.jsonl" \
  --validation "$DATA/validation.jsonl" --validate-only
python "$RECIPE/train.py" --jev-source "$JEV_SOURCE" --train "$DATA/train.jsonl" \
  --validation "$DATA/validation.jsonl" --checkpoint "$JEV_CHECKPOINT" \
  --trainable heads --epochs 1 --output "$JEV_SOURCE/runs/crema-joy-fit"
```

## Score against listener vote fractions

Export the best validation epoch as `decision-head.json` and `noul.safetensors`. With SDK 0.3.0 or later, the two runs below use the same original Tiny checkpoint. Score the held-out actors by recording ID. Use fresh output paths. [Full HF export and base requirements](README.md#export-your-funasr-checkpoint)

```bash
python "$RECIPE/export.py" --run "$JEV_SOURCE/runs/crema-joy-fit" --weights model.pt.best \
  --jev-source "$JEV_SOURCE" --decision-head --output "$JEV_SOURCE/runs/crema-joy-head"
export PYTHONPATH="$JEV_SOURCE/src${PYTHONPATH:+:$PYTHONPATH}"
for version in original tuned; do
  head=()
  if [ "$version" = tuned ]; then
    head=(--decision-head "$JEV_SOURCE/runs/crema-joy-head/decision-head.json")
  fi
  python benchmark/run.py --gpus 1 --seq-length 2048 --checkpoint "$JEV_CHECKPOINT" "${head[@]}" \
    --data "$DATA/test.jsonl" --output "$DATA/$version.predictions.jsonl"
  python benchmark/evaluate.py --data "$DATA/test.jsonl" \
    --predictions "$DATA/$version.predictions.jsonl" --noul-vote-baseline "$DATA/train.jsonl" \
    --output "$DATA/$version.metrics.json"
done
```

The output fields `vote_fraction_mse` and `training_mean_baseline_mse` are errors on the same test clips. `training_target_mean` is the probability assigned by the constant predictor. Squared differences are averaged equally over clips. Lower is better. Each recorded fraction is based on 4–12 responses, and the same actor can contribute multiple test clips. [FunASR export and evaluation](https://github.com/modelscope/FunASR/blob/02926a2e583ceecc75a049c6f75085b64be87da9/examples/qwen_audio_jev/finetune/README.md)

## Results on held-out actors

A head-only FunASR run used 256 training recordings and 64 validation recordings from the actor splits above. The first of three epochs had the lowest validation loss. The table gives clip-equal MSE against the observed happy-vote fraction; lower is better.

| Evaluation set | Clips | Original Tiny | Constant training mean | Fine-tuned Noul head |
| --- | ---: | ---: | ---: | ---: |
| Nine held-out actors | 128 | 0.42363 | 0.02650 | 0.01578 |
| Separate tutorial actor (1001) | 8 | 0.41762 | 0.03960 | 0.04253 |

The test subset contains 1,156 individual votes. The fitted head had the lowest error on the nine-actor test. The constant baseline had the lowest error on the eight-clip demo. These are separate subsets of acted English speech. [Predictions, selection and reproduction files](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-CREMA-D-Listener-Votes)

## 中文说明

CREMA-D 的演员指令和盲听投票可以回答两个不同的问题。样例 4 要求演员表达“喜悦”，8 名只听声音的听众却没有一人选“喜悦”。上面的 `--emotion joy` 会把这一条的监督值写为 0，把每段录音的六类票数都保留在清单里。原始听测使用 MP3，配方取对应的 WAV，并排除发布者标出的 4 条有问题的呈现录音。训练、验证和测试按演员分开，仓库示例使用的演员单独保留。每段录音权重相同，分数反映这批听众的判断。

CREMA-D was created by Houwei Cao, David G. Cooper, Michael K. Keutmann, Ruben C. Gur, Ani Nenkova and Ragini Verma. The database is released under ODbL 1.0 and its individual contents under DbCL 1.0. [Dataset and terms](https://github.com/CheyneyComputerScience/CREMA-D/tree/1658cd342dff90010aa843eaeebd53610a08b1dc) · [Study](https://doi.org/10.1109/TAFFC.2014.2336244)
