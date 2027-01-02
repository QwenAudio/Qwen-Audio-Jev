"""Replay a short utterance through local VAD, SenseVoice and Jev in a LiveKit AgentSession."""

import argparse
import asyncio
import logging
from pathlib import Path

from livekit import rtc
from livekit.agents import Agent, AgentSession, StopResponse, TurnHandlingOptions, io

from qwen_audio_jev.livekit import JevTurnDetector
from qwen_audio_jev.turn_completion import RATE


class Recording(io.AudioInput):
    """Send 20 ms frames at microphone speed, then silence for VAD to finish."""

    def __init__(self, pcm):
        super().__init__(label="wav")
        self.audio = memoryview(pcm)

    async def __anext__(self):
        samples = RATE // 50
        n = 2 * samples
        data = self.audio[:n].tobytes().ljust(n, b"\0")
        self.audio = self.audio[n:]
        await asyncio.sleep(samples / RATE)
        return rtc.AudioFrame(data, RATE, 1, samples)


class Listener(Agent):
    def __init__(self):
        super().__init__(instructions="Transcribe only.")
        self.turns = asyncio.Queue()

    async def on_user_turn_completed(self, turn_ctx, new_message):
        self.turns.put_nowait(new_message.text_content)
        raise StopResponse()


async def listen(detector, recognizer, vad, audio):
    session = AgentSession(
        stt=recognizer,
        vad=vad,
        turn_handling=TurnHandlingOptions(
            turn_detection=detector,
            endpointing={"min_delay": 0.45, "max_delay": 1.45},
            interruption={"mode": "vad"},
            preemptive_generation={"enabled": False},
        ),
    )
    listener = Listener()
    try:
        session.input.audio = Recording(audio)
        await session.start(agent=listener, record=False)
        return await asyncio.wait_for(listener.turns.get(), timeout=120)
    finally:
        await session.aclose()


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", help="Local Tiny directory (defaults to JEV_CHECKPOINT)")
    parser.add_argument("--audio", help="One short utterance instead of the two replays")
    args = parser.parse_args()
    try:
        from livekit.plugins import funasr, silero
    except ImportError as exc:
        raise SystemExit("Install Silero and the FunASR preview plugin from the turn guide.") from exc
    from livekit_turn import read_clip

    logger = logging.getLogger("qwen_audio_jev.livekit")
    logger.addHandler(logging.StreamHandler())
    logger.propagate = False
    logger.setLevel(logging.DEBUG)

    if args.audio:
        clips = [("own", read_clip(args.audio))]
    else:
        wav = Path(__file__).resolve().parents[2] / "audios" / "noul-comparison.wav"
        audio = read_clip(wav)
        # End the first replay after 1.7 seconds, in the middle of the sentence.
        clips = [("prefix", audio[:2 * (RATE * 17 // 10)]), ("full sentence", audio)]
    vad = silero.VAD.load(min_silence_duration=0.38)
    recognizer = funasr.STT(device="cpu")
    detector = JevTurnDetector.from_pretrained(args.checkpoint)
    try:
        for name, audio in clips:
            print(f"Listening to {name}...", flush=True)
            try:
                text = await listen(detector, recognizer, vad, audio)
            except asyncio.TimeoutError:
                raise SystemExit("No completed turn. Check the audio and the SenseVoice download.")
            print(f"First completed turn: {text}", flush=True)
    finally:
        detector.close()
        await recognizer.aclose()


if __name__ == "__main__":
    asyncio.run(main())
