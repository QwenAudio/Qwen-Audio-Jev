# Run a published decision head from the installed SDK

These two examples run from an empty directory on a CPU. Install the [official SDK wheel with its HF runtime](../../docs/dependencies.md#install-from-a-wheel), put FFmpeg on your path, and run the shell commands below. The first Tiny download is about 1.85 GB. Both examples share that base. If the pinned revision is already cached, the Python client returns its directory.

```bash
export JEV_CHECKPOINT="$(python -c 'from huggingface_hub import snapshot_download
print(snapshot_download("FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny",
                       revision="63057b786f90c0faf5a98ffaa285e05c9bb76a5d"))')"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
```

## Speech Commands

Download the 131,344-byte Choice head and one official one-second recording. The model chose `down` with probability 0.99824 on a two-thread float32 CPU. The JSON response includes all twelve probabilities. [Public official test example](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-Speech-Commands-v2-Test/blob/2fff9c04a04ad07f00a773807dfd14ba8ffd87ba/examples/down.wav)

```bash
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-Speech-Commands adapters/choice.safetensors \
  --revision 7b7285991854b070ac6561db5921958d94612a91 --local-dir commands
curl -fLsS https://raw.githubusercontent.com/QwenAudio/Qwen-Audio-Jev/e43ac811cc34bfcd03623f2383bc61c53b828fbb/examples/decision_heads/speech-commands.json \
  -o commands/adapters/speech-commands.json
hf download FunAudioLLM/Jev-Tiny-Speech-Commands-v2-Test examples/down.wav --repo-type dataset \
  --revision 2fff9c04a04ad07f00a773807dfd14ba8ffd87ba --local-dir commands
qwen-audio-jev --gpus 0 --decision-head commands/adapters/speech-commands.json \
  --audio commands/examples/down.wav --task choice --question-id speech_command \
  --question 'Which command word is spoken? Choose silence if no speech is present, or unknown for a word outside the ten target commands.' \
  --criteria '{"down":null,"go":null,"left":null,"no":null,"off":null,"on":null,"right":null,"stop":null,"up":null,"yes":null,"silence":null,"unknown":null}'
```

## CREMA-D listener joy

Download the 2,234-byte Noul head and the publisher's recording of actor 1022. Nine of ten audio-only listeners selected happy. The model estimated 0.33214 on a two-thread float32 CPU and 0.32509 in the published bfloat16 GPU evaluation. [Listen and inspect the votes](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-CREMA-D-Listener-Votes/viewer/listening/test?row=19)

```bash
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-CREMA-D-Listener-Joy noul-head.safetensors \
  --revision 2a140376dec6b3a372c85e71d5d3d84e062030c4 --local-dir joy
curl -fLsS https://raw.githubusercontent.com/QwenAudio/Qwen-Audio-Jev/e43ac811cc34bfcd03623f2383bc61c53b828fbb/examples/decision_heads/crema-joy.json \
  -o joy/crema-joy.json
curl -fLsS https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/1658cd342dff90010aa843eaeebd53610a08b1dc/AudioWAV/1022_TAI_HAP_XX.wav \
  -o joy/1022_TAI_HAP_XX.wav
qwen-audio-jev --gpus 0 --decision-head joy/crema-joy.json \
  --audio joy/1022_TAI_HAP_XX.wav --task noul --question-id listener_vote \
  --question 'Would a listener hearing only audio_0 describe the delivery as happy?'
```

For other heads, see the [descriptor format and resident benchmark](README.md#load-your-own-head).
