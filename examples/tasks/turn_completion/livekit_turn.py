"""Replay two pauses with LiveKit AudioFrames and a local Jev-Tiny checkpoint."""
import argparse
import asyncio
from pathlib import Path
import time
import wave

from livekit import rtc
from qwen_audio_jev.data import load_examples
from qwen_audio_jev.livekit import JevTurnDetector
from qwen_audio_jev.turn_completion import RATE


def read_clip(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, RATE):
            raise ValueError("Use a 16 kHz mono PCM16 WAV")
        count = wav.getnframes()
        if not 0 < count <= 8 * RATE - RATE // 5:
            raise ValueError("Use a nonempty clip up to 7.8 seconds plus a 200 ms pause")
        audio = wav.readframes(count)
        if len(audio) != count * 2:
            raise ValueError("Truncated audio")
    return audio + bytes(2 * RATE // 5)


async def replay(detector, audio):
    """Supply a fixed VAD boundary so the same samples reach the model each run."""
    stream = detector.stream()
    try:
        stream.on_start_of_user_speech(time.time(), new_turn=True)
        size = 2 * RATE // 50  # 20 ms per frame
        for start in range(0, len(audio), size):
            data = audio[start:start + size]
            stream.push_audio(rtc.AudioFrame(data, RATE, 1, len(data) // 2))
        # Wait for the score even on a cold CPU. A live session enforces its timeout.
        event = await stream.predict()
        score = event.end_of_turn_probability
        return score, "wait" if score < detector.threshold else "reply"
    finally:
        await stream.aclose()


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", help="Local Tiny directory (defaults to JEV_CHECKPOINT)")
    parser.add_argument("--audio", help="Short WAV instead of samples 4 and 1")
    args = parser.parse_args()
    if args.audio:
        clips = [("own", read_clip(args.audio))]
    else:
        rows = load_examples(Path(__file__).with_name("samples.jsonl"))
        clips = [(i, read_clip(rows[i - 1]["request"]["audio"][0])) for i in (4, 1)]

    detector = JevTurnDetector.from_pretrained(args.checkpoint)
    try:
        for name, audio in clips:
            score, action = await replay(detector, audio)
            print(f"{name}  +200 ms  {score:.6f}  {action}")
    finally:
        detector.close()


if __name__ == "__main__":
    asyncio.run(main())
