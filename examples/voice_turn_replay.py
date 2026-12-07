"""Replay 16 kHz mono PCM16 WAVs through the CHRO avatar's Prosodia turn manager."""

import argparse
import hashlib
import json
from pathlib import Path
import wave

import numpy as np


RATE = 16_000
PACKET = RATE // 50  # 20 milliseconds
STEP = PACKET * 8  # one VAD decision every 160 milliseconds
LEADING = STEP * 2  # 320 ms
TRAILING = STEP * 16  # 2.56 s, including time for the end-of-turn decision


def read_wav(path):
    with wave.open(str(path), "rb") as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(),
                audio.getcomptype()) != (1, 2, RATE, "NONE"):
            raise ValueError(f"{path}: expected mono PCM16 WAV at 16000 Hz")
        samples = audio.getnframes()
        data = audio.readframes(samples)
    if not samples or len(data) != samples * 2:
        raise ValueError(f"{path}: empty or incomplete PCM data")
    return np.frombuffer(data, dtype="<i2")


def replay(manager, samples, avatar_speaking):
    # Complete the last model step so that the final partial packet is evaluated.
    pcm = np.pad(samples, (LEADING, (-len(samples)) % STEP + TRAILING))
    live_packets = 0
    flush_packets = 0
    decisions = []
    for start in range(0, len(pcm), PACKET):
        packet = pcm[start:start + PACKET]
        forward, events = manager.process_chunk_sync(
            packet.tobytes(), packet.astype(np.float32) / 32768.0, avatar_speaking
        )
        live_packets += int(forward)
        for event in events:
            if event.action in ("activity_start", "barge_in_start"):
                flush_packets += len(event.audio_to_flush)
            if event.action != "none":
                decisions.append({
                    "at_ms": (start + PACKET) * 1000 // RATE,
                    "action": event.action,
                    "speech_ms": event.speech_duration_ms,
                    "p_speech": float(event.p_speech),
                    "p_turn_complete": event.p_turn_complete,
                    "reason": event.reason,
                })
    return {
        "avatar_speaking": avatar_speaking,
        "send_packets": live_packets + flush_packets,
        "live_packets": live_packets,
        "flush_packets": flush_packets,
        "events": decisions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("wav", type=Path, nargs="+", help="one or more mono PCM16 WAV files at 16 kHz")
    args = parser.parse_args()

    from backend.prosodia.engine import ProsodiaModelBundle, ProsodiaTurnManager

    bundle = ProsodiaModelBundle(args.model_dir, threads=4)
    for path in args.wav:
        samples = read_wav(path)
        states = [replay(ProsodiaTurnManager(bundle), samples, speaking)
                  for speaking in (False, True)]
        print(json.dumps({
            "audio": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "samples": len(samples),
            "conditions": states,
        }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
