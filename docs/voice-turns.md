# When does a voice app interrupt its own playback?

Try saying *stop* while a voice avatar is talking. Jev-Tiny can detect speech and score whether the speaker has finished a turn. The application also decides which audio packets to send. In this replay the same spoken *stop* opens a turn when the avatar is quiet and sends zero packets when it is talking. [Listen to the recordings and inspect both outcomes](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-Voice-Turn-Replay)

The [CHRO avatar's Prosodia engine](https://github.com/kkrishnan90/gemini-3-8-live-chro-avatar-demo/blob/107c61eeb82efa0b081c574587c014be3ebf09c2/backend/prosodia/engine.py) receives 20 ms audio packets. Its Tiny INT8 model estimates speech activity every 160 ms. To open a turn, a window needs both a speech probability of at least 0.62 and a waveform RMS of at least 0.008. During playback, the engine requires four speech-positive steps to confirm an interruption. When a short probe ends in quiet, the engine records a turn-completion score and suppresses the buffered audio regardless of that score.

## Replay a WAV on CPU

From a Qwen-Audio-Jev checkout, use Python 3.11 in a POSIX shell. The model and tokenizer download is about 960 MB. The local replay takes recordings directly from disk.

```sh
work=$(mktemp -d)
python3.11 -m venv "$work/venv"
. "$work/venv/bin/activate"
python -m pip install numpy==2.4.6 onnxruntime==1.32.0 tokenizers==0.23.3 huggingface-hub==2.6.0 \
  'qwen-audio-jev @ https://github.com/QwenAudio/Qwen-Audio-Jev/releases/download/sdk-v0.4.1/qwen_audio_jev-0.4.1-py3-none-any.whl#sha256=a25034920b5d83550f7ea8cbc746b10721d6557afe1bb0d897e536bf54733c78'
git clone -q https://github.com/kkrishnan90/gemini-3-8-live-chro-avatar-demo.git "$work/avatar"
git -C "$work/avatar" checkout -q --detach 107c61eeb82efa0b081c574587c014be3ebf09c2
export PYTHONPATH="$work/avatar"
hf download ahmadw/Qwen-Audio-3.1-Jev-Tiny-ONNX-INT8 \
  --revision cd8c9050f7287a2e173518183be47252e2ea4bd3 --local-dir "$work/model"
hf download FunAudioLLM/Jev-Tiny-Voice-Turn-Replay --repo-type dataset \
  audio/stop-0cb74144.wav audio/ES2002a.B.dialog-act.dharshi.20.wav audio/ES2002a.C.dialog-act.dharshi.1.wav \
  --revision 5d22253b2eba2401032031ec5cc35c0655d59ffa --local-dir "$work/clips"
python examples/voice_turn_replay.py --model-dir "$work/model" "$work/clips/audio/"*.wav
```

Replace the WAV arguments in the last command with your own mono, 16 kHz, signed 16-bit PCM WAVs. Each output line contains the recording hash and two runs with fresh session state. The script adds 320 ms of initial silence, pads the final 160 ms window and appends 2.56 seconds of silence so the engine can finish the turn. The avatar's speaking flag stays fixed for each run. The recording contains only the input channel.

| Recording | Packets sent with avatar quiet | Packets sent with avatar speaking | Event during playback |
| --- | ---: | ---: | --- |
| Speech Commands *stop* | 52 | 0 | Suppressed, turn-completion score 0.998 |
| AMI *Mm-hmm* (annotated backchannel) | 44 | 0 | Suppressed, turn-completion score 0.999 |
| AMI *Um I'm Craig and I'm User Interface* (annotated Inform) | 68 | 68 | Interruption confirmed, then turn ended with score 0.770 |

`send_packets` counts both the packets sent immediately and the buffered packets flushed when a turn opens. The counts include any leading or trailing silence selected by the application. Event times are measured from the beginning of the padded recording.

## What changed across the 23 recordings?

With the avatar quiet, the application opened a turn for all twelve isolated command recordings. With the avatar speaking, it suppressed six of six *stop* recordings and four of six *no* recordings. For seven human-annotated AMI backchannels, two reached the suppression branch and five never triggered speech onset. All five stayed below the RMS threshold at their original recording level. Three of four longer AMI Inform excerpts triggered an interruption. These are fixed-state replays of selected recordings. Measuring interruptions in conversation also requires playback, microphone mixing and annotated interaction timing.

The command words come from the Speech Commands v2 official test set. AMI excerpts come from the headset channels and dialogue-act annotations of meeting ES2002a. Both sources are distributed under CC BY 4.0. The listening set includes per-recording credits, clip hashes and event histories. [Speech Commands](https://www.tensorflow.org/datasets/catalog/speech_commands) · [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) · [Replay dataset](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-Voice-Turn-Replay) · [Community ONNX model](https://huggingface.co/ahmadw/Qwen-Audio-3.1-Jev-Tiny-ONNX-INT8)
