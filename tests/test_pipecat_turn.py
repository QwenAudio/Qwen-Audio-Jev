"""Exercise the optional Pipecat strategy without a checkpoint or a microphone."""
import importlib.util
import json
import runpy
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(importlib.util.find_spec("pipecat"), "optional pipecat-ai dependency")
class PipecatTurnTest(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = runpy.run_path(str(ROOT / "examples/tasks/turn_completion/pipecat_turn.py"))

    def test_packaged_turn_request_matches_the_standalone_example(self):
        from qwen_audio_jev.pipecat import JevTurnAnalyzer, _turn_request, load_tiny

        self.assertIs(self.demo["JevTurnAnalyzer"], JevTurnAnalyzer)
        self.assertIs(self.demo["load_tiny"], load_tiny)
        request = json.loads((self.demo["HERE"] / "demo.json").read_bytes())
        # The prompt includes the question ID and the order of the criteria.
        self.assertEqual(json.dumps(_turn_request(request["audio"][0])), json.dumps(request))

    async def test_stop_event_threshold_and_independent_clips(self):
        demo = self.demo
        rows = demo["load_examples"](demo["HERE"] / "samples.jsonl")
        seen = []
        probabilities = iter([0.49, 0.5])

        def score(path):
            with wave.open(path, "rb") as wav:
                seen.append((Path(path), wav.readframes(wav.getnframes())))
            return next(probabilities)

        analyzer = demo["JevTurnAnalyzer"](score)
        for index, expected in [(4, (0.49, False)), (1, (0.5, True))]:
            path = rows[index - 1]["request"]["audio"][0]
            self.assertEqual(await demo["replay"](analyzer, demo["read_clip"](path)), expected)
            with wave.open(path, "rb") as wav:
                audio = wav.readframes(wav.getnframes())
            temporary, actual = seen[-1]
            self.assertEqual(actual, audio + bytes(2 * round(16000 * demo["VAD_STOP_SECS"])))
            self.assertFalse(temporary.exists())

    def test_reject_clip_that_would_be_truncated(self):
        demo = self.demo
        rows = demo["load_examples"](demo["HERE"] / "samples.jsonl")
        with self.assertRaisesRegex(ValueError, "window"):
            demo["read_clip"](rows[1]["request"]["audio"][0])  # 8 s before padding

    async def test_failed_score_cleans_up_audio(self):
        paths = []

        def score(path):
            paths.append(Path(path))
            return float("nan")

        analyzer = self.demo["JevTurnAnalyzer"](score)
        with self.assertRaisesRegex(ValueError, "16 kHz"):
            analyzer.set_sample_rate(8000)
        with self.assertRaisesRegex(ValueError, "probability"):
            await self.demo["replay"](analyzer, self.demo["read_clip"](ROOT / "examples/audios/choice.wav"))
        self.assertFalse(paths[0].exists())
