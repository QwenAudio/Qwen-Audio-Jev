"""Compare turn completion before and after appending 512 ms of silence."""
import argparse
import tempfile
import wave
from pathlib import Path

from qwen_audio_jev import JevModel
from qwen_audio_jev.data import load_examples


def add_pause(source, destination):
    with wave.open(source, "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2):
            raise ValueError(f"Expected 16 kHz mono PCM16 WAV: {source}")
        frames = audio.readframes(audio.getnframes())
        if not frames or len(frames) != audio.getnframes() * 2:
            raise ValueError(f"Empty or truncated WAV: {source}")
        with wave.open(str(destination), "wb") as output:
            output.setparams(audio.getparams())
            output.writeframes(frames + bytes(8192 * 2))  # 512 ms at 16 kHz


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", help="Local Tiny directory (defaults to JEV_CHECKPOINT)")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Choose finish at or above this +512 ms score (default: %(default)s)")
    parser.add_argument("--validate-only", action="store_true", help="Prepare audio pairs without loading weights")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be in [0, 1]")

    rows = load_examples(Path(__file__).with_name("samples.jsonl"))
    with tempfile.TemporaryDirectory() as folder:
        requests = []
        for index, row in enumerate(rows):
            request = row["request"]
            padded = Path(folder) / f"{index}.wav"
            add_pause(request["audio"][0], padded)
            requests.extend([request, {**request, "audio": [str(padded)]}])
        if args.validate_only:
            print(f"Prepared {len(rows)} pairs. No model loaded.")
            return
        model = JevModel(args.checkpoint, gpus=0)
        results = model.infer_batch(requests)

    scores = [item["answers"]["turn_completion"]["noul"] for item in results]
    print("sample  label  original  +512 ms  action")
    for i, (row, before, after) in enumerate(zip(rows, scores[::2], scores[1::2], strict=True), 1):
        action = "finish" if after >= args.threshold else "wait"
        print(f"{i:6}  {row['target']:5.0f}  {before:8.6f}  {after:8.6f}  {action}")


if __name__ == "__main__":
    main()
