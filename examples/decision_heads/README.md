# Run a fine-tuned decision head on a shared Tiny checkpoint

Have a portable head ZIP from the [CPU training notebook](../../finetune/speech_commands_cpu.ipynb)
or the [Space](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev?demo=portable-head)?
[Compare one recording](#compare-a-portable-zip-on-cpu) · [Find regressions across recordings](#check-a-labelled-split) · [中文步骤](README.zh-CN.md)

The native HF backend can load a trained Choice, Noul or Score layer into memory. The two published heads below use the same original Tiny checkpoint. Once the base is cached, switching between them requires only the selected head file. The other two layers keep their original weights.

| Head | Additional download | Decision |
| --- | ---: | --- |
| [Speech Commands](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-Speech-Commands/tree/7b7285991854b070ac6561db5921958d94612a91/adapters) | 131,344 bytes | Choice over ten words, silence and unknown |
| [CREMA-D listener joy](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-CREMA-D-Listener-Joy/tree/2a140376dec6b3a372c85e71d5d3d84e062030c4) | 2,234 bytes | Noul estimate of the fraction of audio-only listeners selecting happy |

With the installed SDK, [run either head on its public example without a checkout](installed.md).

Run these commands from the SDK checkout with FFmpeg on your path. Install this checkout to get the native loader and CLI. If you already have the pinned base, set `JEV_CHECKPOINT` to its directory and skip the base download.

```bash
python -m pip install -e '.[hf]'
export JEV_CHECKPOINT="$(python -c 'from huggingface_hub import snapshot_download
print(snapshot_download("FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny",
                       revision="63057b786f90c0faf5a98ffaa285e05c9bb76a5d"))')"

hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-Speech-Commands \
  adapters/choice.safetensors --revision 7b7285991854b070ac6561db5921958d94612a91 \
  --local-dir runs/heads/speech
cp examples/decision_heads/speech-commands.json runs/heads/speech/adapters/
qwen-audio-jev --gpus 0 --decision-head runs/heads/speech/adapters/speech-commands.json \
  --input examples/tasks/speech_command/demo.json

hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-CREMA-D-Listener-Joy \
  noul-head.safetensors --revision 2a140376dec6b3a372c85e71d5d3d84e062030c4 \
  --local-dir runs/heads/joy
cp examples/decision_heads/crema-joy.json runs/heads/joy/
qwen-audio-jev --gpus 0 --decision-head runs/heads/joy/crema-joy.json \
  --task noul --question-id listener_vote \
  --question 'Would a listener hearing only audio_0 describe the delivery as happy?' \
  --audio examples/audios/tasks/c6f94b2592487c7556bd86df.wav
```

Keep the trained question, question ID and option order when reusing these heads. For Python requests, pass the JSON path as `JevModel(checkpoint, decision_head=path, gpus=0)`. For a labelled manifest, `python benchmark/run.py --data test.jsonl --checkpoint "$JEV_CHECKPOINT" --decision-head "$HEAD_JSON" --gpus 0 --output predictions.jsonl` loads the model once. The run receipt records the task and both SHA-256 values. The CLI uses CPU float32 with `--gpus 0` and CUDA bfloat16 with `--gpus 1`.

## Compare a portable ZIP on CPU

[compare.py](compare.py) runs the original and adapted Tiny models sequentially on
the same audio. The recording and head stay on your machine. The output has the
same four fields as the [hosted JavaScript example](../hosted-head/README.md).
The SDK flag `--decision-head` takes a JSON descriptor. Pass a ZIP to this script instead.

Start in the repository root in a Python 3.12 environment. Install matching CPU
builds of PyTorch and TorchAudio, then run `python -m pip install -e '.[hf]'`
or [install the SDK 0.6.0 wheel](../../docs/dependencies.md#install-from-a-wheel).
Keep this script from the checkout. If you have a system FFmpeg, check that
`ffmpeg -version` works in the same shell.

The first two commands download the original Tiny checkpoint (about 1.73 GiB),
a 16 KiB ZIP and a public telephone recording. Skip downloads for files you
already have. Use a fresh directory for the checkpoint.

```bash
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny --revision 63057b786f90c0faf5a98ffaa285e05c9bb76a5d --local-dir jev-tiny
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-NISQA-Live nisqa-live-score.zip example.wav --revision 44048dff53a161e25160577a0824bc8c2974e3dd --local-dir nisqa-head
python examples/decision_heads/compare.py --validate-only nisqa-head/nisqa-live-score.zip nisqa-head/example.wav
python examples/decision_heads/compare.py --checkpoint jev-tiny nisqa-head/nisqa-live-score.zip nisqa-head/example.wav
```

The last two commands work offline. `VALIDATED` checks the archive structure,
declared Tiny base, weight digest, request and local file paths. Full inference
also decodes audio and checks the checkpoint and tensors. The SDK saves local
run files, including input paths. Set `JEV_WORK_DIR` to choose their directory.

On the bundled noisy clip `c02_f3.wav`, a CPU run gave
`original.mapped_score` **4.874** and `adapted.mapped_score` **3.287**.
The 24-listener mean was **1.375**. Read `mapped_score` for this 1–5 scale.
`adapted.score` is **2.287** on the 0–4 index. Each answer includes all five
probabilities. See the [evaluation and recording credits](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-NISQA-Live)
for the complete test set and terms.

For your own ZIP, keep the saved question and criteria. Supply recordings
in the order of `request.audio_roles` (one input by default). For a pair:

```bash
python examples/decision_heads/compare.py --checkpoint jev-tiny pair.zip reference.wav comparison.wav
```

The ZIP must contain exactly `request.json` (up to 8 KiB, without audio paths),
`decision-head.json` (up to 2 KiB) and its named safetensors file at the root, up to
200 KiB both packed and unpacked. Use trusted packages and short recordings.
The returned `request` preserves the template, and `sha256` identifies the
head weights. Read `choice` for the winning option or `noul` for the probability
of the proposition. A digest or base mismatch requires the matching export.
If decoding fails, check the indicated runtime log and your FFmpeg installation.

## Check a labelled split

Did the head improve the average while making some recordings worse? Reuse
the checkpoint and ZIP from [the single-clip example](#compare-a-portable-zip-on-cpu).
The [five quality examples](../tasks/quality/samples.jsonl) and their WAVs
are in this checkout. From the repository root, run both commands offline.

```bash
python examples/decision_heads/compare.py --validate-only --data examples/tasks/quality/samples.jsonl nisqa-head/nisqa-live-score.zip
python examples/decision_heads/compare.py --checkpoint jev-tiny --data examples/tasks/quality/samples.jsonl nisqa-head/nisqa-live-score.zip
```

Look for `VALIDATED`, `records: 5` and `split: demo` in the first result.
The second loads each model once on CPU. In one run the mean absolute error
in level indices (`mae_levels`) fell from **1.004** to **0.920**, yet three
recordings got worse. Read `items` to see both predictions for each ID.

| ID | Listener mean | Original | Adapted | Absolute error |
| --- | ---: | ---: | ---: | --- |
| quality-4 | 4.667 | 4.672 | 3.836 | Increased |
| quality-5 | 1.375 | 4.874 | 3.287 | Decreased |

The table uses `target + 1` and `mapped_score` for this 1–5 scale. The script
compares `target` with `score` on the original 0–4 scale. The large improvement
on quality-5 outweighs several smaller regressions. These five demo clips
illustrate the calculation. Use a separate test set for a performance claim.

For your own ZIP, pass a small [labelled JSONL file](../../finetune/README.md#one-example-per-jsonl-line)
from one offline `validation`, `test` or `demo` split. Keep IDs unique and audio
paths relative to the file. Check that recordings and speakers are independent
of training. The script checks split names and prompt consistency, including
option order and audio roles. It cannot detect overlap with training audio.
Fix mismatches at the indicated record before inference.

| Task | Summary | When a row counts as `improved` |
| --- | --- | --- |
| Choice | Accuracy, higher is better | A wrong answer becomes correct |
| Noul | Mean squared error, lower is better | The probability moves closer to the 0–1 target |
| Score | Mean absolute error in levels, lower is better | The expected level moves closer to the target |

`unchanged` means equal error, even if probabilities differ. The report
includes IDs, labels and predictions. Keep it private for sensitive inputs.

## CPU compatibility check

With two CPU threads, PyTorch 2.10 and float32 inference, the 131,344-byte Choice head reproduced all 144 probabilities from the full Speech Commands fine-tune on one official test recording per class. For CREMA-D recordings `1031_TIE_SAD_XX` and `1022_TAI_HAP_XX`, the Noul results matched the published runner at 0.00011899 and 0.33213967. These samples check loading and numerical agreement. [Speech Commands evaluation](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-Speech-Commands) · [CREMA-D head and held-out evaluation](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-CREMA-D-Listener-Joy)

## Load your own head

This method applies when training changed only one decision layer. Store its two tensors in a single safetensors file beside a JSON descriptor. Use either `weight` and `bias` or the full parameter names such as `jev_decision_head.choice.weight` and `jev_decision_head.choice.bias`. Retain the base checkpoint's stored tensor shapes and dtypes. Copy one of the descriptors above and set these four fields.

| Field | Value |
| --- | --- |
| `task` | `choice`, `noul` or `score` |
| `weights` | Sibling safetensors filename |
| `sha256` | Lowercase SHA-256 of the saved head file |
| `base_receipt_sha256` | Lowercase SHA-256 of the training base's original `HF_EXPORT_COMPLETE.json` |

Obtain the base revision and receipt hash from the training record. The loader hashes the actual model shards, config, tokenizer and mel resources against that receipt before applying either tensor. A different base or incompatible head raises an error. Use the regular full-checkpoint loader for exports without a base receipt or when training changed the encoder or backbone.
