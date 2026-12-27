"""Replay fixed VAD boundaries through a Pipecat stop strategy and local Jev-Tiny."""
import argparse
import asyncio
import json
import tempfile
import wave
from pathlib import Path

from pipecat.audio.turn.smart_turn.base_smart_turn import BaseSmartTurn, SmartTurnParams
from pipecat.audio.vad.vad_analyzer import VAD_STOP_SECS
from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import (
    InputAudioRawFrame, MetricsFrame, VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.utils.asyncio.task_manager import TaskManager

from qwen_audio_jev.data import load_examples

RATE = 16_000
HERE = Path(__file__).resolve().parent


def load_tiny(checkpoint):
    """Load once, then score each endpoint on Pipecat's analyzer thread."""
    import torch
    from qwen_audio_jev import JevModel, JevProcessor
    from qwen_audio_jev.hf.inference import load_inference_model

    root = JevModel(checkpoint, gpus=0).preflight()["path"]
    processor = JevProcessor.from_pretrained(root)
    model = load_inference_model(root, "cpu")
    request = json.loads((HERE / "demo.json").read_bytes())

    def score(path):
        inputs = processor({**request, "audio": [path]})
        with torch.inference_mode():
            return model(**inputs).noul_logits.float().sigmoid().item()

    return score


class JevTurnAnalyzer(BaseSmartTurn):
    def __init__(self, score, *, threshold=0.5):
        super().__init__()
        if not 0 <= threshold <= 1:
            raise ValueError("Expected a threshold between 0 and 1")
        self.score = score
        self.threshold = threshold

    def set_sample_rate(self, sample_rate):
        if sample_rate != RATE:
            raise ValueError("Configure Pipecat for 16 kHz mono PCM16 input")
        super().set_sample_rate(sample_rate)

    def _predict_endpoint(self, audio_array):
        # BaseSmartTurn converts PCM16 to float32 by dividing by 32768.
        # The Jev processor accepts local files, so restore the original samples.
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "turn.wav")
            with wave.open(path, "wb") as wav:
                wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                wav.writeframes((audio_array * 32768).astype("<i2").tobytes())
            probability = self.score(path)
        if not 0 <= probability <= 1:
            raise ValueError("Expected a finite completion probability between 0 and 1")
        return {"prediction": int(probability >= self.threshold), "probability": probability}


def read_clip(path):
    """Check the WAV before loading the model and leave room for the VAD pause."""
    pause = round(RATE * VAD_STOP_SECS)
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("Expected a 16 kHz mono PCM16 WAV")
        if wav.getnframes() + pause > RATE * SmartTurnParams().max_duration_secs:
            raise ValueError("Shorten the clip to fit the analyzer window including the pause")
        pcm = wav.readframes(wav.getnframes())
        if not pcm or len(pcm) != 2 * wav.getnframes():
            raise ValueError("Empty or truncated WAV")
    return pcm + bytes(2 * pause)


async def replay(analyzer, pcm):
    """Treat one clip as one speech span, including the pause in read_clip."""
    strategy = TurnAnalyzerUserTurnStopStrategy(turn_analyzer=analyzer, wait_for_transcript=False)
    stopped = asyncio.Event()
    scores = []

    @strategy.event_handler("on_push_frame")
    async def on_push_frame(strategy, frame, direction):
        if isinstance(frame, MetricsFrame):
            scores.extend(item.probability for item in frame.data)

    @strategy.event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(strategy, params):
        stopped.set()

    setup = FrameProcessorSetup(clock=SystemClock(), task_manager=TaskManager(), pipeline_worker=None,
                                audio_in_sample_rate=RATE)
    await strategy.setup(setup)
    try:
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        chunk = 2 * RATE // 50  # 20 ms of mono PCM16
        for start in range(0, len(pcm), chunk):
            await strategy.process_frame(InputAudioRawFrame(pcm[start:start + chunk], RATE, 1))
        await strategy.process_frame(VADUserStoppedSpeakingFrame(stop_secs=VAD_STOP_SECS))
        score, = scores
        return score, stopped.is_set()
    finally:
        analyzer.clear()  # Each replay is independent, even if the strategy kept listening.
        await strategy.cleanup()


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", help="Local Tiny directory (defaults to JEV_CHECKPOINT)")
    parser.add_argument("--audio", help="One short 16 kHz mono PCM16 WAV instead of samples 4 and 1")
    args = parser.parse_args()
    if args.audio:
        clips = [("own", read_clip(args.audio))]
    else:
        rows = load_examples(HERE / "samples.jsonl")
        clips = [(i, read_clip(rows[i - 1]["request"]["audio"][0])) for i in (4, 1)]
    analyzer = JevTurnAnalyzer(load_tiny(args.checkpoint))
    for name, pcm in clips:
        score, stopped = await replay(analyzer, pcm)
        action = "on_user_turn_stopped" if stopped else "wait"
        print(f"{name}  +{VAD_STOP_SECS * 1000:.0f} ms  {score:.6f}  {action}")


if __name__ == "__main__":
    asyncio.run(main())
