# 在本地对比 Jev-Tiny 原版和微调头

[English](README.md#compare-a-portable-zip-on-cpu)

从 [CPU 微调教程](../../finetune/speech_commands_cpu.ipynb)导出的 ZIP，或在 [Space](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev?demo=portable-head) 使用的微调头，都可以交给 [compare.py](compare.py)。脚本在 CPU 上先后运行两次模型，对比同一段录音。音频和微调头都留在本机。

## 先用一段公开录音核对结果

在仓库根目录操作。建议使用 Python 3.12 独立环境，先安装匹配的 PyTorch 和 TorchAudio CPU 版本，再运行 `python -m pip install -e '.[hf]'` 或[安装已发布的 SDK 0.6.0](../../docs/dependencies.md#install-from-a-wheel)。使用安装包时也要保留仓库中的示例脚本。如果系统已安装 FFmpeg，在同一个终端执行 `ffmpeg -version` 确认它能启动。

首次下载需要联网。前两条命令会下载约 1.73 GiB 的 Tiny 原始权重、约 16 KiB 的评分头压缩包和一段公开的电话录音。已有完整缓存时跳过下载，把命令里的路径改成本地目录。不同版本的权重请分目录存放。

```bash
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny --revision 63057b786f90c0faf5a98ffaa285e05c9bb76a5d --local-dir jev-tiny
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-NISQA-Live nisqa-live-score.zip example.wav --revision 44048dff53a161e25160577a0824bc8c2974e3dd --local-dir nisqa-head
python examples/decision_heads/compare.py --validate-only nisqa-head/nisqa-live-score.zip nisqa-head/example.wav
python examples/decision_heads/compare.py --checkpoint jev-tiny nisqa-head/nisqa-live-score.zip nisqa-head/example.wav
```

后两条命令可以离线运行。看到 `VALIDATED` 表示压缩包结构、声明的基座、微调头摘要、请求和音频路径通过检查。最后一条命令还会解码录音、校验实际模型和张量，并打印两份回答。运行记录包含本地文件路径，可用环境变量 `JEV_WORK_DIR` 指定保存位置。

| 这段录音的字段 | 原版 `original` | 微调后 `adapted` |
| --- | ---: | ---: |
| `mapped_score`，按 1–5 分计算的期望值 | 4.874 | 3.287 |
| `score`，按 0–4 档位编号计算的期望值 | 3.874 | 2.287 |

这是公开样本 `c02_f3.wav` 的一次 CPU 结果，24 位听者的平均分为 1.375。要和听者比较，请读取 `mapped_score`。两份回答都包含五档概率。其他任务可能采用不同分制。完整评测、录音来源和许可见[模型卡](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-NISQA-Live)。

## 平均误差降了，哪些录音反而变差？

沿用上面的原版 Tiny 和微调头 ZIP。仓库已经包含[五条质量评分样本](../tasks/quality/samples.jsonl)及其录音。在仓库根目录离线执行以下两条命令。

```bash
python examples/decision_heads/compare.py --validate-only --data examples/tasks/quality/samples.jsonl nisqa-head/nisqa-live-score.zip
python examples/decision_heads/compare.py --checkpoint jev-tiny --data examples/tasks/quality/samples.jsonl nisqa-head/nisqa-live-score.zip
```

第一条命令返回 `VALIDATED`，记录数为 5，数据划分为 `demo`。第二条命令在 CPU 上分别加载一次微调版和原版。这次运行的平均绝对误差 `mae_levels` 从 **1.004** 降到 **0.920**，但有 3 条录音的误差变大。按 `items` 里的 ID 对照每条结果，可以看到两种情况。

| ID | 听者均分 | 原版 | 微调后 | 绝对误差 |
| --- | ---: | ---: | ---: | --- |
| quality-4 | 4.667 | 4.672 | 3.836 | 增大 |
| quality-5 | 1.375 | 4.874 | 3.287 | 减小 |

表格按 1–5 分展示，本例中听者均分为 `target + 1`，预测值读取 `mapped_score`。脚本用 0–4 档位上的 `target` 和 `score` 计算误差。第 5 条的改善幅度足以抵消其他几条的小幅退步。五条演示样本只说明计算方法，判断模型效果需要独立测试集。

换成自己的 ZIP 时，给 `--data` 传入小规模的[带标签 JSONL 文件](../../finetune/README.md#one-example-per-jsonl-line)。同一份文件只放 `validation`、`test` 或 `demo` 中的一种离线样本。每行 ID 唯一，录音相对路径以 JSONL 所在目录为准。脚本检查数据划分、问题及其 ID、候选顺序、分制和音频角色。遇到不一致时，先核对提示的那条记录。录音和说话人是否与训练集重叠，需要另行核实。

| 任务 | 汇总指标 | 每条结果何时标为 `improved` |
| --- | --- | --- |
| Choice | 准确率，越高越好 | 由答错变为答对 |
| Noul | 均方误差，越低越好 | 概率更接近 0–1 范围内的标签 |
| Score | 档位平均绝对误差，越低越好 | 档位期望值更接近标签 |

`unchanged` 表示误差相同，概率仍可能不同。报告包含 ID、标签和预测，处理敏感录音时请妥善保管。

## 换成自己的录音

单段输入只需替换末尾的 WAV 路径。双段任务按 `request.audio_roles` 中的顺序提供文件。以下命令假设你的模板依次指定参考音和对比音。

```bash
python examples/decision_heads/compare.py --checkpoint jev-tiny pair.zip reference.wav comparison.wav
```

返回的 `request` 保留训练问题和候选顺序，`sha256` 标识压缩包内的微调头权重。分类任务读取 `choice`，判断题读取 `noul`，数值表示问题中命题成立的概率。

- ZIP 的根目录只放 `request.json`（最多 8 KiB）、`decision-head.json`（最多 2 KiB）和描述文件指定的 safetensors 文件。请求模板中省略音频路径。压缩前后均不超过 200 KiB。只使用可信的压缩包。
- 如果把 ZIP 传给 SDK 的 `--decision-head`，可能出现编码错误。该参数读取 JSON 描述文件。使用 ZIP 时请运行上面的脚本。
- 摘要或基座不匹配时，换回导出时的完整权重。解码出错时，检查提示中的运行日志及 FFmpeg 能否正常启动。
