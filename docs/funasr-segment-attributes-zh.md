# 给 FunASR 的说话人片段加上情感和普通话／粤语判断

已有 FunASR 转写结果时，只需要用于转写的原始 PCM WAV 和 `sentence_info`。下面的命令保留每段的毫秒起止时间、匿名说话人编号 `spk` 和转写文本。原版 Jev-Tiny 在 CPU 上加载一次，对每段音频分别运行两个 Choice 问题，返回六项情感概率与两项汉语变体概率。两个问题都只听音频。可以先[试听普通话和粤语](../examples/TASKS.zh-CN.md#试听普通话和粤语)。

## 已经有带说话人的转写

从 Jev 仓库根目录运行，按 [CPU 环境指南](environment.md#run-jev-tiny-on-cpu) 安装 SDK 和 FFmpeg，将 `JEV_CHECKPOINT` 指向原版 Tiny 的本地模型目录。

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python examples/annotate_funasr_segments.py \
  --audio conversation.wav --transcript funasr.json \
  --checkpoint "$JEV_CHECKPOINT" --output segments.json
```

`funasr.json` 可以是 `AutoModel.generate()` 返回的单条记录列表，也可以是其中的一个对象。下面是单条记录的格式。

```json
[{"sentence_info":[{"start":1670,"end":7550,"spk":0,"text":"这 并 不 是 告 别"}]}]
```

`segments.json` 的 `segments` 与输入逐段对应。读取 `emotion.choice`、`variety.choice` 获得首选项，或读取各自的 `probabilities` 查看全部候选。输出文件名须尚未使用。一个转写 JSON 对应一段录音，配对时请使用相同时间原点的原文件。把多个文件一起送入 FunASR 时，请分别保存每个结果。

## 从两段公开录音复现

以下示例把两段 FLEURS 朗读按“普通话、1 秒静音、粤语”的顺序拼接为 18.640 秒单声道音频。两段录音由 Google 与 FLEURS 作者以 CC BY 4.0 发布，来自 `cmn_hans_cn` 和 `yue_hant_hk` 测试划分各自的 row-1。[逐文件出处](../examples/tasks/dialect/audio_sources.json) · [FLEURS 数据卡](https://huggingface.co/datasets/google/fleurs/tree/168de341b3db6859a9bac1c50a2ef5e3b47647e0)

```bash
ffmpeg -loglevel error -i examples/audios/tasks/601158e75e991eeff3dface8.wav \
  -f lavfi -i anullsrc=r=16000:cl=mono -i examples/audios/tasks/f22b542a5a2faa404e2e6ee2.wav \
  -filter_complex '[1:a]atrim=end_sample=16000[s];[0:a][s][2:a]concat=n=3:v=0:a=1' \
  -c:a pcm_s16le conversation.wav
```

在单独的 Python 3.12 环境中准备 FunASR。已有可用的 FunASR 环境时，直接使用该环境的 Python，保留相互兼容的 PyTorch 和 TorchAudio。与 Jev 分开运行，使每个进程加载自己版本的音频前端。首次获取四个上游模型需要约 2.3 GB。

```bash
python3.12 -m venv .venv-funasr
.venv-funasr/bin/python -m pip install torch torchaudio \
  funasr modelscope 'scikit-learn>=1.3' umap-learn
.venv-funasr/bin/python -m pip check
```

以下 Python 代码用 Paraformer 转写、FSMN-VAD 切语音、CAM++ 做匿名说话人聚类，并加载标点模型。将代码保存为 `transcribe.py`，运行 `.venv-funasr/bin/python transcribe.py`。

```python
import json
from pathlib import Path
from funasr import AutoModel
from modelscope import snapshot_download

models = {
    "model": ("iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
              "0141367fdc9b6ba58b0442ef34bceb56a6c1789c"),
    "vad_model": ("iic/speech_fsmn_vad_zh-cn-16k-common-pytorch",
                  "f9a8b8274674755d925277e27063869038d41515"),
    "spk_model": ("iic/speech_campplus_sv_zh-cn_16k-common",
                  "a045b2afcaa9c3049c98a9215a2bc274407ab237"),
    "punc_model": ("iic/punc_ct-transformer_cn-en-common-vocab471067-large",
                   "45ab6961ad58a973ce7785401b4e93a0aab907a3"),
}
files = ["configuration.json", "config.yaml", "model.pt", "campplus_cn_common.bin",
         "am.mvn", "seg_dict", "tokens.json", "jieba.c.dict"]
paths = {key: snapshot_download(repo, revision=rev, allow_patterns=files)
         for key, (repo, rev) in models.items()}
model = AutoModel(**paths, device="cpu", ncpu=4, spk_mode="vad_segment", disable_update=True)
result = model.generate(input="conversation.wav", batch_size_s=60,
                        return_raw_text=True, return_spk_res=True)
Path("funasr.json").write_text(json.dumps(result, ensure_ascii=False,
                                         default=lambda array: array.tolist()), encoding="utf-8")
```

切回 Jev 环境，运行第一节的命令。以下是在四线程 CPU 上用原版 Tiny（FP32）得到的结果。独立用 FFmpeg 按同一时间裁剪后再次调用仓库的标准评测入口，四个答案的全部 16 项概率相同。[Tiny 权重版本](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/tree/63057b786f90c0faf5a98ffaa285e05c9bb76a5d)

| FunASR 时间段（毫秒） | spk | 语料标注 | 普通话 | 粤语 | 情感前两项 |
| --- | ---: | --- | ---: | ---: | --- |
| [1670, 7550) | 0 | 普通话 | 0.819047 | 0.180953 | neutral 0.646577，sadness 0.345007 |
| [11590, 18620) | 0 | 粤语 | 0.000000197 | 0.999999762 | neutral 0.999728，sadness 0.000086 |

两段分别完整落在普通话源录音的 0–10.380 秒与粤语源录音的 11.380–18.640 秒内。上游为两段都分配了 `spk=0`。说话人编号只是该录音内的聚类结果。语种标签无法验证说话人身份。这两条朗读只有语种参考，没有情感标注。六种情感是对说话方式的模型判断。两种汉语候选始终会选出一项，遇到其他方言或混合语音时也可能给出很高的概率。

## 时间边界与短片段

- 起止时间是相对原 WAV 开头的整数毫秒，覆盖 `[start, end)`。脚本在原采样率下按帧裁剪。相邻片段共享边界，重叠段会各自保留相同的混合音频。每个结果仍对应上游给出的那一段。
- 空段输出 `status: empty`。换算为 16 kHz 后最多只有 200 个采样点的段输出 `status: too_short`。两种状态都保留时间和发言人，省略预测。原生 Tiny 的 400 点 STFT 需要两侧各填充 200 点。在 16 kHz 实测 12 毫秒无法提取特征，13 毫秒可以计算。这样短的录音可能缺少判断语言或情感所需的语音。
- 缺少 `spk`、倒序／越界时间或多条录音记录都会报错。需要知道谁在说话时，请由应用维护录音内的说话人映射。此示例沿用 FunASR 分段，对重叠说话和转写错误不会进行修正。
