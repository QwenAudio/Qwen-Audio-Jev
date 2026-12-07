"""Synthesize the fixed English and French voice pairs and verify their WAV hashes."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import wave

import onnxruntime as ort
from huggingface_hub import snapshot_download
from piper_tts.config import PiperConfig, SynthesisConfig
from piper_tts.voice import PiperVoice

REPO = "rhasspy/piper-voices"
REVISION = "b9110752e0ab85cfcf6fc4606b9a08df4c5c1c25"
VOICE_DIRS = {
    "en_US-ljspeech-medium": "en/en_US/ljspeech/medium",
    "en_US-norman-medium": "en/en_US/norman/medium",
    "fr_FR-upmc-medium": "fr/fr_FR/upmc/medium",
}


def load_voice(model):
    config = PiperConfig.from_dict(json.loads(Path(str(model) + ".json").read_text(encoding="utf-8")))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.use_deterministic_compute = True
    ort.set_seed(20261207)
    session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
    return PiperVoice(config=config, session=session)


def render(voice, text, speaker, ffmpeg):
    settings = SynthesisConfig(speaker_id=speaker, length_scale=1.0, noise_scale=0.55,
                               noise_w_scale=0.35, normalize_audio=True, volume=0.9)
    original = io.BytesIO()
    with wave.open(original, "wb") as wav:
        voice.synthesize_wav(text, wav, settings)
    pcm = subprocess.run(
        [ffmpeg, "-nostdin", "-loglevel", "error", "-f", "wav", "-i", "pipe:0",
         "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"],
        input=original.getvalue(), stdout=subprocess.PIPE, check=True,
    ).stdout
    result = io.BytesIO()
    with wave.open(result, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    return result.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="new directory for audio/ and pairs.jsonl")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg executable (default: ffmpeg on PATH)")
    args = parser.parse_args()
    try:
        args.output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.exit(1, f"Output path already exists: {args.output}. Choose a new directory.\n")
    resources = [f"{folder}/{file}" for name, folder in VOICE_DIRS.items()
                 for file in (name + ".onnx", name + ".onnx.json", "MODEL_CARD")]
    voices = Path(snapshot_download(REPO, revision=REVISION, allow_patterns=resources))
    with Path(__file__).with_name("pairs.csv").open(encoding="utf-8", newline="") as table:
        rows = list(csv.DictReader(table))
    (args.output / "audio").mkdir()
    pairs = [{"id": row["id"], "audio": [f"audio/{row['id']}-{side}.wav" for side in ("a", "b")]}
             for row in rows]
    mismatches = []
    for index, side in enumerate(("a", "b")):
        # The reference run starts each speaker from the same seed, then reads its sentences in CSV order.
        sessions = {}
        for row, pair in zip(rows, pairs, strict=True):
            name = row[f"voice_{side}"]
            speaker = row[f"speaker_id_{side}"]
            key = (name, speaker)
            if key not in sessions:
                sessions[key] = load_voice(voices / VOICE_DIRS[name] / (name + ".onnx"))
            wav = render(sessions[key], row["text"], int(speaker) if speaker else None, args.ffmpeg)
            relative_path = pair["audio"][index]
            with (args.output / relative_path).open("xb") as recording:
                recording.write(wav)
            if hashlib.sha256(wav).hexdigest() != row[f"sha256_{side}"]:
                mismatches.append(relative_path)
    if mismatches:
        print("Generated WAV hashes differ from the published inputs for " + ", ".join(mismatches),
              file=sys.stderr)
        return 1
    manifest = args.output / "pairs.jsonl"
    with manifest.open("x", encoding="utf-8") as stream:
        stream.writelines(json.dumps(p) + "\n" for p in pairs)
    print(f"Verified {len(rows) * 2} WAVs and wrote {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
