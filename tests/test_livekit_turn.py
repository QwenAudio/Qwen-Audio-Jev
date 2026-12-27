"""LiveKit frames, stream lifetime and VAD fallback without network or weights."""
import asyncio
import importlib.util
from pathlib import Path
import runpy
import threading
import time
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(
    importlib.util.find_spec("livekit") and importlib.util.find_spec("livekit.agents"),
    "optional livekit-agents dependency",
)
class LiveKitTurnTest(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = runpy.run_path(str(ROOT / "examples/tasks/turn_completion/livekit_turn.py"))

    def detector(self, score, **options):
        from qwen_audio_jev.livekit import JevTurnDetector
        detector = JevTurnDetector(score, **options)
        self.addCleanup(detector.close)
        return detector

    def stream(self, detector):
        stream = detector.stream()
        self.addAsyncCleanup(stream.aclose)
        return stream

    @staticmethod
    def frame(value, rate=16000, channels=1):
        from livekit import rtc
        return rtc.AudioFrame(bytes([value, 0]) * (rate // 50) * channels, rate, channels, rate // 50)

    async def test_livekit_stream_protocol_and_example(self):
        from livekit.agents import AgentSession, TurnHandlingOptions
        from livekit.agents.voice.turn import _StreamingTurnDetector, _StreamingTurnDetectorStream
        from livekit.agents.voice.turn import TurnDetectionEvent

        seen = []

        def score(path):
            with wave.open(path, "rb") as wav:
                seen.append((Path(path), wav.readframes(wav.getnframes())))
            return 0.5

        detector = self.detector(score)
        session = AgentSession(turn_handling=TurnHandlingOptions(turn_detection=detector))
        self.addAsyncCleanup(session.aclose)
        self.assertIsInstance(detector, _StreamingTurnDetector)
        stream = self.stream(detector)
        self.assertIsInstance(stream, _StreamingTurnDetectorStream)
        stream.push_audio(self.frame(1))
        self.assertIsInstance(await stream.predict(), TurnDetectionEvent)
        rows = self.demo["load_examples"](ROOT / "examples/tasks/turn_completion/samples.jsonl")
        audio = self.demo["read_clip"](rows[3]["request"]["audio"][0])
        self.assertEqual(await self.demo["replay"](detector, audio), (0.5, "reply"))
        self.assertEqual(seen[-1][1], audio)
        self.assertTrue(all(not path.exists() for path, _ in seen))
        with self.assertRaises(ValueError):
            self.demo["read_clip"](rows[1]["request"]["audio"][0])

    async def test_pause_resume_flush_and_independent_streams(self):
        seen = []

        def score(path):
            with wave.open(path, "rb") as wav:
                seen.append(wav.readframes(wav.getnframes()))
            return 0.2

        detector = self.detector(score)
        stream, other = self.stream(detector), self.stream(detector)
        a, b = self.frame(1), self.frame(2)
        stream.push_audio(a)  # before the onset event
        other.push_audio(b)
        stream.on_start_of_user_speech(time.time(), new_turn=True)
        first = stream.predict(chat_ctx=None)
        stream.push_audio(b)  # arrived after the snapshot
        self.assertLess((await first).end_of_turn_probability, await stream.unlikely_threshold(None))
        stream.on_end_of_user_speech(time.time())
        stream.on_start_of_user_speech(time.time(), new_turn=False)
        await stream.predict()
        stream.flush(reason="turn committed")
        stream.push_audio(b)
        await stream.predict()
        await other.predict()
        x, y = bytes(a.data), bytes(b.data)
        self.assertEqual(seen, [x, x + y, y, y])
        stream.end_input()
        with self.assertRaises(RuntimeError):
            stream.predict()

    async def test_window_and_resampling(self):
        sizes = []

        def score(path):
            with wave.open(path, "rb") as wav:
                sizes.append((wav.getnframes(), wav.getframerate()))
            return 0.9

        stream = self.stream(self.detector(score))
        for _ in range(50):
            stream.push_audio(self.frame(1))
        await stream.predict()
        stream.on_start_of_user_speech(time.time(), new_turn=True)
        for _ in range(450):
            stream.push_audio(self.frame(2))
        await stream.predict()
        self.assertEqual(sizes, [(8000, 16000), (128000, 16000)])
        stream.flush()
        stream.on_start_of_user_speech(time.time(), new_turn=True)
        for _ in range(50):
            stream.push_audio(self.frame(1, rate=48000))
        await stream.predict()
        self.assertEqual(sizes[-1][1], 16000)
        self.assertAlmostEqual(sizes[-1][0], 16000, delta=800)
        with self.assertRaisesRegex(ValueError, "mono"):
            stream.push_audio(self.frame(1, channels=2))

    async def test_cancel_during_inference_discards_late_result(self):
        started, release = threading.Event(), threading.Event()

        def score(path):
            started.set()
            release.wait(timeout=5)
            return 0.9

        stream = self.stream(self.detector(score, prediction_timeout=0.05))
        stream.push_audio(self.frame(1))
        pending = stream.predict()
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 2))
            stream.cancel_inference(timed_out=True)
            with self.assertRaises(asyncio.CancelledError):
                await pending
        finally:
            release.set()
        self.assertEqual((await stream.predict()).end_of_turn_probability, 0.9)

    async def test_invalid_predictions_are_unavailable(self):
        for key, value in [("threshold", -1), ("prediction_timeout", 0), ("prediction_timeout", float("inf"))]:
            with self.assertRaises(ValueError):
                self.detector(None, **{key: value})
        stream = self.stream(self.detector(lambda _: float("nan")))
        stream.push_audio(self.frame(1))
        with self.assertLogs("qwen_audio_jev.livekit", level="WARNING"):
            with self.assertRaises(asyncio.CancelledError):
                await stream.predict()
