# Train Jev-Tiny on what listeners heard in CREMA-D

How many listeners would describe a recording as happy? CREMA-D publishes the emotion an actor was asked to portray and the votes from people who heard the recording. For [the tutorial's “joy” clip](../examples/audios/tasks/91d63d7a792a37b2ff8ac626.wav), four of eight audio-only listeners chose neutral, two fear, one anger and one disgust. None chose happy. The Choice example asks about the acting instruction. Here the Noul target for happy is `0/8 = 0.0`. [Five examples with listener votes](../examples/tasks/emotion/README.md#what-did-listeners-hear) · [Publisher's vote table](https://github.com/CheyneyComputerScience/CREMA-D/blob/1658cd342dff90010aa843eaeebd53610a08b1dc/processedResults/tabulatedVotes.csv)

On this WAV the original Tiny model selected `joy` for the tutorial Choice question. With the listener question below, the same checkpoint returned **0.9794** for happy. Its high probability and the observed 0/8 happy responses show why the listening target needs separate evaluation. [Original Tiny weights](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/tree/63057b786f90c0faf5a98ffaa285e05c9bb76a5d)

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
| Training | 72 | 5,890 |
| Validation | 9 | 732 |
| Test | 9 | 738 |
| Tutorial actor 1001 | 1 | 82 |

The recipe reserves actor 1001 for `demo.jsonl` and assigns the other actors by a fixed hash of their IDs. Every actor appears in exactly one split. The recorded split is in `splits.json`. All 7,442 audio-only rows are included, including the 644 recordings with a tie for first place. For joy, 1,893 recordings have targets strictly between zero and one. Face-only and audiovisual votes are separate judgments in CREMA-D.

## Validate and train with FunASR

Prepare the [FunASR training checkout and Tiny checkpoint](https://github.com/modelscope/FunASR/blob/d7379ad0beb1cbfb848a084b04a27337ac3a943c/examples/qwen_audio_jev/finetune/README.md). Set `RECIPE` to its `examples/qwen_audio_jev/finetune` directory and `JEV_CHECKPOINT` to the local original Tiny checkpoint. The first command only needs the source checkouts and audio.

```bash
python "$RECIPE/train.py" --jev-source "$JEV_SOURCE" --train "$DATA/train.jsonl" \
  --validation "$DATA/validation.jsonl" --validate-only
python "$RECIPE/train.py" --jev-source "$JEV_SOURCE" --train "$DATA/train.jsonl" \
  --validation "$DATA/validation.jsonl" --checkpoint "$JEV_CHECKPOINT" \
  --trainable heads --epochs 1 --output "$JEV_SOURCE/runs/crema-joy-fit"
```

Compare both checkpoints on `test.jsonl` with the identical question. Report the mean squared difference between the model probability and the observed vote fraction alongside a baseline that always predicts the **training** mean. This averages equally over clips. Each recorded fraction is based on 4–12 responses, and the same actor can contribute multiple test clips. [FunASR export and evaluation](https://github.com/modelscope/FunASR/blob/d7379ad0beb1cbfb848a084b04a27337ac3a943c/examples/qwen_audio_jev/finetune/README.md)

## 中文说明

CREMA-D 的演员指令和盲听投票可以回答两个不同的问题。样例 4 要求演员表达“喜悦”，8 名只听声音的听众却没有一人选“喜悦”。上面的 `--emotion joy` 会把这一条的监督值写为 0，把每段录音的六类票数都保留在清单里。训练、验证和测试按演员分开，仓库示例使用的演员单独保留。每段录音权重相同，分数反映这批听众的判断。

CREMA-D was created by Houwei Cao, David G. Cooper, Michael K. Keutmann, Ruben C. Gur, Ani Nenkova and Ragini Verma. The database is released under ODbL 1.0 and its individual contents under DbCL 1.0. [Dataset and terms](https://github.com/CheyneyComputerScience/CREMA-D/tree/1658cd342dff90010aa843eaeebd53610a08b1dc) · [Study](https://doi.org/10.1109/TAFFC.2014.2336244)
