# Does your validation set contain recordings the model has already heard?

[中文指南](#中文指南) · [JSONL format](README.md#one-example-per-jsonl-line) · [Checker](../benchmark/check_splits.py)

Two five-second clips of the same chainsaw can have different filenames, IDs and
audio samples. If one is in training and the other in validation, the model can
hear the same machine and room in both. Keep clips from a source together when
you want to measure performance on new recordings.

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

## 中文指南

同一条录音切出的两段声音，文件名、样本 ID 和音频内容都可能不同。要衡量模型对新录音的表现，划分数据时应把同一来源的片段放进同一个集合。

在当前 Jev 仓库根目录用 Python 3.10 或更高版本运行[上面的两条命令](#run-before-training)。只读本地文件，无需安装模型依赖、联网或使用 GPU。把 `DATA` 换成 FunASR 微调清单所在目录。每份清单的 `split` 必须与参数相符，录音路径相对于该清单解析。

第一条命令检查训练和验证清单的 ID 与音频。第二条命令适用于 [ESC-10 教程](esc10.ipynb) 生成的 `data_dir`，同时检查测试集和原始录音编号。没有带标签的测试集时省略 `--test`。要评估新说话人，可用 `--group-key speaker_id` 检查每行的 `provenance.speaker_id`，双人样本可用列表记录两人的编号。编号可以是非空字符串或整数，比较时去除首尾空白，区分大小写。选择分组字段后，每行都必须提供有效编号。

ESC-10 默认划分中的 400 段音频来自 304 条原录音，三个集合之间没有检测到重复。仅取训练集的 240 段录音，按上面的方式随机重分，ID 和音频仍然各不相同，但有 **8 条原录音**跨越两个集合，影响 **48 条验证样本中的 11 条**。这次对照只统计重叠情况。

退出码 0 表示所选项目未检出重叠。退出码 1 时，查看 `comparisons` 中的 `affected_records` 和 `examples`，每类最多列出五对样本，`slot` 从 0 开始。根据来源重新划分自己的数据，保留官方测试集。退出码 2 时按标准错误提示修复输入。报告包含样本 ID，分享前请检查是否敏感。

程序检查跨集合的所有音频位置，包括双音频请求中互换的角色。对 Python 能读取的 PCM WAV 比较采样率、声道数、采样宽度和样本哈希，其他文件比较完整文件哈希。重新编码、裁剪或同一人说的不同句子可能漏检，需要结合可靠的来源编号。刻意复用的参考音频也会列出，请按评测协议判断。继续训练前，仍需用 [FunASR 输入检查](https://github.com/modelscope/FunASR/blob/431f15b5dc6235fdd5bdd8e547b28dfc041656ab/examples/qwen_audio_jev/finetune/README_zh.md)确认模型能处理这些录音。
