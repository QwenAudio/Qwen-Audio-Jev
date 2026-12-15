# Does your validation set contain recordings the model has already heard?

[中文指南](#中文指南) · [JSONL format](README.md#one-example-per-jsonl-line) · [Checker](../benchmark/check_splits.py)

Two five-second clips of the same chainsaw can have different filenames, IDs and
audio samples. If one is in training and the other in validation, the model can
hear the same machine and room in both. Keep clips from a source together when
you want to measure performance on new recordings.

## Try the split without a model

[Open in Colab](https://colab.research.google.com/github/QwenAudio/Qwen-Audio-Jev/blob/main/finetune/speaker_splits.ipynb) · [View the notebook](speaker_splits.ipynb)

Run all cells on CPU to make 16 half-second tones. Each simulated session
stands in for one speaker and has a low and a high note. At seed 42, all
four validation clips come from sessions also in training when you shuffle
clips. Holding out entire sessions brings this count to zero. Download the
ZIP and keep the directory structure when you unpack it. The manifests in
`split/` refer to recordings in `calls/audio/`.

The first run downloads about 85 MB of pinned source archives. A Linux or
macOS Jupyter kernel with Python 3.10+ can reuse the cache offline. No
weights or personal recordings are needed. PyArrow is optional for the
second import path. For your own data, use [FunASR's speaker import guide](https://github.com/modelscope/FunASR/blob/816a4df9ba5b933c65555abfcaf754beace532ad/examples/qwen_audio_jev/finetune/task-guide.md#hold-out-speakers-from-one-training-pool).

### What happens with real speakers?

![Of 140 validation recordings, 54 share a speaker with training after shuffling and zero do after grouping.](../docs/assets/speaker-groups-en.png)

We used only the [Speech Commands training subset](speech_commands.md#prepare-the-data).
Excluding 64 generated silence examples left 704 clips from 538 speakers.
With the same seed and validation size, grouping kept 436 speakers in
training and 102 in validation. The official evaluation sets were untouched.
This comparison measures overlap only.

<details>
<summary>Reproduce the counts on CPU with the prepared training subset · 用训练子集复算</summary>

Run from the Jev repository root with `WORK` set as in the Speech Commands
recipe. Use the default subset in its original order and Python 3.12. The
script reads the original training manifest and removes its temporary copies
on exit. Expect `Shuffled 54 of 140` and `Grouped 0 of 140`.

在 Jev 仓库根目录运行，沿用 Speech Commands 教程中的 `WORK`。请使用默认子集、原始行序和 Python 3.12。仅从原训练集读取数据，退出时清理临时副本。

```bash
python - "$WORK/subset/train.jsonl" <<'PY'
import json, random, subprocess, sys, tempfile
from pathlib import Path

source = Path(sys.argv[1]).resolve()
rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
assert len(rows) == 768 and all(r["split"] == "train" for r in rows)
rows = [r for r in rows if r["target"] != "silence"]
for row in rows:
    row["request"]["audio"] = [str(source.parent / row["request"]["audio"][0])]

def shared(clips, held_out):
    speakers = {r["provenance"]["speaker_id"] for r in clips}
    return sum(r["provenance"]["speaker_id"] in speakers for r in held_out)

shuffled = rows.copy()
random.Random(42).shuffle(shuffled)
held_out = shuffled[-140:]
print("Shuffled", shared(shuffled[:-140], held_out), "of", len(held_out))

with tempfile.TemporaryDirectory() as temp:
    pool, out = Path(temp) / "pool.jsonl", Path(temp) / "split"
    pool.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    subprocess.run([sys.executable, "benchmark/split_train.py", "--train", pool,
                    "--out-dir", out, "--group-key", "speaker_id",
                    "--validation-size", "140", "--seed", "42"], check=True)
    def read(name):
        return [json.loads(line) for line in (out / name).read_text(encoding="utf-8").splitlines()]
    held_out = read("validation.jsonl")
    print("Grouped", shared(read("train.jsonl"), held_out), "of", len(held_out))
PY
```

</details>

## Run before training

Run from this Jev checkout with Python 3.10+ on CPU. The command reads local
manifests and audio, writes JSON to stdout and needs no installation, weights,
network or GPU. Use the same labelled files you plan to give FunASR. In Bash,
replace `DATA` with their directory. Audio paths resolve relative to each JSONL.

```bash
DATA=/path/to/your/manifests
python benchmark/check_splits.py --train "$DATA/train.jsonl" --validation "$DATA/validation.jsonl"
```

For the [ESC-10 notebook](esc10.ipynb), set `DATA` to its prepared `data_dir`.
Check all three splits and the original Freesound recording ID.

```bash
python benchmark/check_splits.py --train "$DATA/train.jsonl" --validation "$DATA/validation.jsonl" \
  --test "$DATA/test.jsonl" --group-key freesound_id
```

Each file must contain its stated `split`. Omit `--test` if you have no labelled
test set. For a new-speaker evaluation use `--group-key speaker_id` if every
row has `provenance.speaker_id`. For [CREMA-D](crema_d.md) use `actor`.
The field must contain a string, an integer or a nonempty list of these IDs.
Use a consistent namespace. Values are trimmed and case sensitive. Integer
`42` matches the string `"42"`. For paired requests list both speakers.
Missing group IDs fail the check. Without the option there is no group check.

| Exit | Output | Next step |
| --- | --- | --- |
| 0 | `NO_OVERLAP_DETECTED` | Review how the groups were assigned, then [check the training inputs](README.md#check-the-recordings-before-a-funasr-run) on your chosen model. |
| 1 | `OVERLAP` | Inspect `comparisons`, rebuild your own splits by source and rerun. Keep published test folds intact. |
| 2 | Error on stderr | Check the labels, split, local files and requested group field. |

Each comparison counts distinct shared `ids`, `audio` and, if requested,
`groups`. `affected_records` counts each record once per pair even if several
checks match. `examples` shows up to five pairs per check in manifest order.
`slot: 0` refers to `audio_0`. The report includes record IDs, which may be
sensitive. Review them before sharing.

## What an overlap looks like

In the default [ESC-10 folds](https://github.com/karolpiczak/ESC-50/tree/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6),
the notebook's 240 training, 80 validation and 80 test clips represented
188, 59 and 57 source recordings. No pair shared an ID, audio fingerprint or
source. For a counterexample, we shuffled **only the 240 training rows** with
`random.Random(42).shuffle(rows)` in Python 3.12, took the first 192 as training
and the last 48 as validation, and set the split labels on those copies.

| Shared clip IDs | Shared audio | Shared sources | Affected training rows | Affected validation rows |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 8 | 14 of 192 | 11 of 48 |

For example, `1-172649-F-40` and `1-172649-D-40` came from the same source.
Renaming either clip would leave this overlap in place. This experiment measured
overlap only. It involved no training or accuracy comparison.

To reproduce the counterexample with the notebook's default folds, run this
from the Jev repository root with `DATA` still set. The temporary manifests
are removed on exit. The expected result is `OVERLAP`.

```bash
python - "$DATA" <<'PY'
import json, random, subprocess, sys, tempfile
from pathlib import Path

data = Path(sys.argv[1]).resolve()
rows = [json.loads(line) for line in (data / "train.jsonl").read_text().splitlines()]
assert len(rows) == 240
random.Random(42).shuffle(rows)
with tempfile.TemporaryDirectory() as tmp:
    command = [sys.executable, "benchmark/check_splits.py", "--group-key", "freesound_id"]
    for name, subset in [("train", rows[:192]), ("validation", rows[192:])]:
        path = Path(tmp) / (name + ".jsonl")
        with path.open("w", encoding="utf-8") as out:
            for row in subset:
                row["request"]["audio"] = [str(data / row["request"]["audio"][0])]
                out.write(json.dumps(dict(row, split=name)) + "\n")
        command.extend(["--" + name, str(path)])
    result = subprocess.run(command)
    assert result.returncode == 1
PY
```

The checker compares every audio slot across splits, including swapped roles.
For PCM WAV supported by Python's `wave` module, it hashes the samples and
compares rate, channels and sample width, ignoring container metadata. Other
files use SHA-256 of the encoded bytes. `fingerprints` counts distinct resolved
paths by method. Reuse within a split is allowed. Re-encoding, cropping and
different utterances by one speaker can evade audio matching. Supply reliable
group IDs for those cases. Deliberately shared reference audio also appears in
the report. Review the evaluation protocol before changing data.

## Hold out whole recordings

If you have one labelled training pool, use [split_train.py](../benchmark/split_train.py)
to create two manifests for FunASR. Start with just the rows eligible for
training. Every row must have `split=train` and a reliable group ID. Keep any
published validation and test folds separate.

Try this on **only the 240 training clips** from the ESC-10 example above.
Set `DATA` to the prepared directory and choose an output directory that
doesn't exist yet. Run both commands from this checkout.

```bash
OUT="$DATA/holdout-42"
python benchmark/split_train.py --train "$DATA/train.jsonl" --out-dir "$OUT" \
  --group-key freesound_id --validation-size 48 --seed 42 --stratify-choice
python benchmark/check_splits.py --train "$OUT/train.jsonl" --validation "$OUT/validation.jsonl" \
  --group-key freesound_id
```

| Method on the training pool | Train / validation rows | Shared sources | Validation classes |
| --- | ---: | ---: | ---: |
| Shuffle individual clips as above | 192 / 48 | 8 | 10 of 10 |
| Keep sources together, seed 42 | 192 / 48 | 0 | 9 of 10 |
| Keep sources together and stratify, seed 42 | 192 / 48 | 0 | 10 of 10 |

In the last row, the two sets have 148 and 40 distinct recordings. Each
class has four or five validation clips. The checker should report
`NO_OVERLAP_DETECTED`. For a published benchmark, use its original folds.

For your own data, change the group field and requested row count.
The script links rows sharing **any** group ID or audio fingerprint, even
through intermediate rows. A shared reference can connect the entire pool,
in which case the script stops. It ranks groups by seed and smallest record
ID, so reordering the input keeps the same membership.

- Omit `--stratify-choice` for speakers with several labels, streaming or
  other tasks. Check label coverage yourself in that case.
- Use the flag for one offline Choice task with identical ordered criteria.
  Each connected group must have one label. Each class needs two independent
  groups and space in both sets. The script allocates proportional targets
  and keeps each class on both sides.
- `--validation-size` is a target. Within each allocation the script first
  tries groups in rank order. If needed, it searches for a combination
  that fits the quota, or the largest total below it. When every group is
  too large it takes the smallest group. Review the printed counts and
  any size warning before training.

The script writes normalized Jev requests in input order, updating audio paths
relative to the new manifests where possible. Keep the original audio files.
After checking the result, pass `--train "$OUT/train.jsonl"` and
`--validation "$OUT/validation.jsonl"` to the [FunASR recipe](README.md#choose-a-training-entry-point).

## 中文指南

[在 Colab 运行](https://colab.research.google.com/github/QwenAudio/Qwen-Audio-Jev/blob/main/finetune/speaker_splits.ipynb) · [查看双语笔记本](speaker_splits.ipynb)

不用准备录音。在 CPU 上依次运行所有单元，生成 16 段半秒的纯音。8 个模拟场次分别代表 8 位说话人，每个场次各有一个低音和一个高音。种子为 42 时，逐条打乱后 4 条验证录音都来自训练集里出现过的场次。按场次分组后，这个数字降到 0。下载 ZIP 后保留目录结构，`split/` 中的清单会引用 `calls/audio/` 中的录音。

首次运行需要下载约 85 MB 的固定版本源码。使用 Linux 或 macOS 上的 Python 3.10+ Jupyter 内核时，保留缓存即可离线重跑。无需权重。安装 PyArrow 后还可以比较两种导入方式。换成自己的录音时，参照 [FunASR 说话人导入步骤](https://github.com/modelscope/FunASR/blob/816a4df9ba5b933c65555abfcaf754beace532ad/examples/qwen_audio_jev/finetune/task-guide_zh.md#从一份训练清单按说话人留出验证集)。

![140 条验证录音中，逐条打乱后有 54 条来自训练集里的说话人，按说话人分组后为 0 条。](../docs/assets/speaker-groups-zh.png)

上图使用 [Speech Commands 训练子集](speech_commands_zh.md)的真实录音。去掉 64 条合成静音后，剩下 538 位说话人的 704 条语音。按说话人分组后，训练集和验证集分别有 436 人和 102 人。这里只比较数据划分，未改动原始验证集或测试集。可在[英文部分](#what-happens-with-real-speakers)展开复算代码。

同一条录音切出的两段声音，文件名、样本 ID 和音频内容都可能不同。要衡量模型对新录音的表现，划分数据时应把同一来源的片段放进同一个集合。

在当前 Jev 仓库根目录用 Python 3.10 或更高版本运行[上面的两条命令](#run-before-training)。只读本地文件，无需安装模型依赖、联网或使用 GPU。把 `DATA` 换成 FunASR 微调清单所在目录。每份清单的 `split` 必须与参数相符，录音路径相对于该清单解析。

第一条命令检查训练和验证清单的 ID 与音频。第二条命令适用于 [ESC-10 教程](esc10.ipynb) 生成的 `data_dir`，同时检查测试集和原始录音编号。没有带标签的测试集时省略 `--test`。要评估新说话人，可用 `--group-key speaker_id` 检查每行的 `provenance.speaker_id`，双人样本可用列表记录两人的编号。编号可以是非空字符串或整数，比较时去除首尾空白，区分大小写。选择分组字段后，每行都必须提供有效编号。

ESC-10 默认划分中的 400 段音频来自 304 条原录音，三个集合之间没有检测到重复。仅取训练集的 240 段录音，按上面的方式随机重分，ID 和音频仍然各不相同，但有 **8 条原录音**跨越两个集合，影响 **48 条验证样本中的 11 条**。这次对照只统计重叠情况。

退出码 0 表示所选项目未检出重叠。退出码 1 时，查看 `comparisons` 中的 `affected_records` 和 `examples`，每类最多列出五对样本，`slot` 从 0 开始。根据来源重新划分自己的数据，保留官方测试集。退出码 2 时按标准错误提示修复输入。报告包含样本 ID，分享前请检查是否敏感。

程序检查跨集合的所有音频位置，包括双音频请求中互换的角色。对 Python 能读取的 PCM WAV 比较采样率、声道数、采样宽度和样本哈希，其他文件比较完整文件哈希。重新编码、裁剪或同一人说的不同句子可能漏检，需要结合可靠的来源编号。刻意复用的参考音频也会列出，请按评测协议判断。继续训练前，仍需用 [FunASR 输入检查](https://github.com/modelscope/FunASR/blob/431f15b5dc6235fdd5bdd8e547b28dfc041656ab/examples/qwen_audio_jev/finetune/README_zh.md)确认模型能处理这些录音。

### 从训练数据里留出验证集

只有一份训练清单时，先确认每行都是 `split=train`，并且包含可靠的来源编号。运行[分组示例](#hold-out-whole-recordings)中的两条命令，分别生成和检查清单。把 `DATA` 换成数据目录，`OUT` 指向尚不存在的目录。脚本按原顺序输出标准化记录，尽量使用相对于新清单的音频路径。原音频需要保留。确认结果后，将 `$OUT/train.jsonl` 和 `$OUT/validation.jsonl` 分别传给 FunASR 的 `--train` 和 `--validation`。

同一来源或音频指纹相同的样本会分在一起，间接相连也算。若所有记录共用一段参考音频，就无法拆分。脚本根据种子和组内最小样本 ID 确定顺序，优先选取放得下的完整组。凑不齐配额时会搜索其他组合，尽量填满。若一个组也放不下，会选最小的一组。`--validation-size` 是期望条数，训练前请核对实际数量和警告。

示例只取 ESC-10 原训练集的 240 段音频。种子为 42 时，只按来源分组会漏掉直升机这一类。加上 `--stratify-choice` 后，192 条训练样本和 48 条验证样本没有共享来源，验证集每类有 4 或 5 条。正式评测请沿用原始划分。

分层参数适用于选项及顺序完全相同的离线 Choice 任务。每组只能有一种标签，每类至少有两个独立组，训练集和验证集也都要有空间容纳所有类别。脚本按类别比例分配目标条数。若按说话人分组且同一人包含多个标签，或使用流式及其他任务，去掉该参数，再自行检查两侧的标签分布。
