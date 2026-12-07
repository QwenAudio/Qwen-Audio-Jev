# Regenerate the English and French same-text audio pairs

These 16 pairs test how a voice preference decision changes when the two recordings or the two answer choices trade places. There are eight short, original sentences per language. For each sentence two Piper voices synthesize exactly the same text. Each language uses the same two voices throughout. The CSV records the voice assignments and the SHA-256 of each WAV used in the experiment. It contains no listener preference labels. [Pair list](pairs.csv) · [Four-order evaluation](../../../docs/pairwise-voice-preference.md)

## Generate the inputs

From the repository root, use Python 3.12 and a fresh environment. The first run downloads about 204 MB of public voice files to the Hugging Face cache. Subsequent runs can use the populated cache with `HF_HUB_OFFLINE=1`.

```sh
python3.12 -m venv .venv-piper
. .venv-piper/bin/activate
python -m pip install piper-tts==1.9.0 onnxruntime==1.32.0 numpy==2.5.5 huggingface-hub==2.6.0 imageio-ffmpeg==0.8.2
python benchmark/voice_preference/piper_order/regenerate.py \
  --ffmpeg "$(python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" \
  --output piper-pairs
```

Choose a new output directory for each run. The script stops if the specified path already exists. It writes 32 mono, 16 kHz PCM16 WAVs under `piper-pairs/audio/`, verifies all of their hashes, then writes `piper-pairs/pairs.jsonl` with relative paths. In an environment with the Jev inference dependencies and checkpoint, pass this manifest to the order comparison runner. [Inference setup and command](../../../docs/pairwise-voice-preference.md)

Each speaker session uses one CPU thread, seed 20261207, and the CSV sentence order. The 22,050 Hz source synthesis uses length scale 1.0, noise scale 0.55, duration noise scale 0.35, and volume 0.9 with amplitude normalization. The reference run used Apple M4, macOS arm64 and FFmpeg 9.0. Another platform or build may round floating-point samples differently. On a hash mismatch the script reports the affected filenames, leaves the WAVs available for inspection, and exits before creating the evaluation manifest.

## Voices and attribution

| Locale | A | B | Sources |
| --- | --- | --- | --- |
| en-US | LJSpeech | Norman | Both are single-speaker US English models trained from scratch by Bryce Beattie. The voice cards identify their training recordings as public domain. LJSpeech uses the LJ Speech Dataset compiled by Keith Ito and Linda Johnson. Norman uses LibriVox recordings. [LJSpeech voice card](https://huggingface.co/rhasspy/piper-voices/blob/b9110752e0ab85cfcf6fc4606b9a08df4c5c1c25/en/en_US/ljspeech/medium/MODEL_CARD) · [Norman voice card](https://huggingface.co/rhasspy/piper-voices/blob/b9110752e0ab85cfcf6fc4606b9a08df4c5c1c25/en/en_US/norman/medium/MODEL_CARD) · [LJ Speech dataset](https://keithito.com/LJ-Speech-Dataset/) |
| fr-FR | UPMC Jessica, speaker 0 | UPMC Pierre, speaker 1 | The French corpus recorded at ISIR, Université Pierre et Marie Curie, features Jessica Durand and Pierre Chauvin. The recordings are distributed under CC BY-SA 4.0. The voice was fine-tuned from the Hi-Fi TTS reader 92 base, Cori Samuel, using the NVIDIA Hi-Fi Multi-Speaker English TTS Dataset under CC BY 4.0. [UPMC voice card](https://huggingface.co/rhasspy/piper-voices/blob/b9110752e0ab85cfcf6fc4606b9a08df4c5c1c25/fr/fr_FR/upmc/medium/MODEL_CARD) · [Jessica corpus and license](https://github.com/marytts/upmc-jessica-data) · [Pierre corpus and license](https://github.com/marytts/upmc-pierre-data) · [Hi-Fi TTS attribution](https://www.openslr.org/109/) |

The script downloads each voice's original model card alongside its weights. Piper documents its engine license and the separate permissions attached to each voice and its training sources. [Piper voice licensing](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/LICENSING.md)
