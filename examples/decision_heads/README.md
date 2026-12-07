# Run a fine-tuned decision head on a shared Tiny checkpoint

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
