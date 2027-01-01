"""Turn scoring with raw PCM and file callbacks, without a checkpoint."""

import importlib.util
from io import StringIO
from pathlib import Path
import runpy
import struct
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave

from qwen_audio_jev.turn_completion import load_tiny, score_pcm


PCM = struct.pack("<hhhh", -32768, -1, 0, 32767)


class ComparePausesTests(unittest.TestCase):
    script = Path(__file__).resolve().parents[1] / "examples/tasks/turn_completion/compare_pauses.py"

    def run_example(self, *args):
        with patch("sys.argv", [str(self.script), *args]), patch("sys.stdout", new_callable=StringIO) as out:
            runpy.run_path(str(self.script), run_name="__main__")
        return out.getvalue()

    def test_threshold_applies_to_padded_score_including_equality(self):
        with patch("qwen_audio_jev.JevModel") as model:
            pair = [{"answers": {"turn_completion": {"noul": p}}} for p in (0.9, 0.15)]
            model.return_value.infer_batch.side_effect = lambda requests: pair * (len(requests) // 2)
            default = self.run_example()
            lowered = self.run_example("--threshold", "0.15")
        self.assertIn("0.900000  0.150000  wait", default)
        self.assertEqual(lowered, default.replace("wait", "finish"))

    def test_threshold_validation_before_inference(self):
        with patch("qwen_audio_jev.JevModel") as model:
            for value in ("0", "1"):
                self.assertIn("No model loaded", self.run_example("--threshold", value, "--validate-only"))
            for value in ("nan", "inf", "-inf", "-0.01", "1.01"):
                with self.subTest(value=value), patch("sys.stderr", new_callable=StringIO) as err:
                    with self.assertRaises(SystemExit) as exit_info:
                        self.run_example(f"--threshold={value}", "--validate-only")
                    self.assertEqual(exit_info.exception.code, 2)
                    self.assertIn("--threshold", err.getvalue())
                    self.assertIn("[0, 1]", err.getvalue())
            model.assert_not_called()


class PathCallbackTests(unittest.TestCase):
    def test_callback_receives_original_pcm_and_file_is_removed(self):
        paths = []

        def callback(path):
            paths.append(Path(path))
            with wave.open(path) as wav:
                self.assertEqual((wav.getframerate(), wav.getnchannels(), wav.getsampwidth()), (16000, 1, 2))
                self.assertEqual(wav.readframes(wav.getnframes()), PCM)
            return 0.25

        self.assertEqual(score_pcm(callback, PCM), 0.25)
        self.assertFalse(paths[0].exists())


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                     "Optional HF dependencies")
class InMemoryTurnTests(unittest.TestCase):
    def setUp(self):
        import torch
        from qwen_audio_jev import JevModel, JevProcessor
        from streaming_fixtures import aligned_tokenizer

        self.processor = JevProcessor(aligned_tokenizer(), __file__)
        self.processor.frontend = Mock(return_value=(torch.ones(1, 128, 8), [8]))
        self.model = Mock(return_value=SimpleNamespace(noul_logits=torch.zeros(1)))
        with patch.object(JevModel, "preflight", return_value={"path": "."}), \
             patch.object(JevProcessor, "from_pretrained", return_value=self.processor), \
             patch("qwen_audio_jev.hf.inference.load_inference_model", return_value=self.model):
            self.score = load_tiny(".")

    def test_pcm_bypasses_files_and_matches_path_prompt(self):
        import torch

        expected = torch.tensor([-32768, -1, 0, 32767], dtype=torch.float32) / 32768
        decoder = "qwen_audio_jev._vendor.funasr.utils.load_utils.load_audio"
        with patch("tempfile.TemporaryDirectory", side_effect=AssertionError("temporary audio")), \
             patch(decoder, side_effect=AssertionError("file decoder")):
            self.assertEqual(score_pcm(self.score, PCM), 0.5)
        samples = self.processor.frontend.call_args.args[0]
        self.assertTrue(torch.equal(samples, expected[None, :]))
        inputs = self.model.call_args.kwargs

        # A path-only wrapper should still take the same route as a WAV file.
        with patch(decoder, return_value=expected) as decode:
            self.assertEqual(score_pcm(lambda path: self.score(path), PCM), 0.5)
        decode.assert_called_once()
        file_inputs = self.model.call_args.kwargs
        self.assertTrue(torch.equal(inputs["input_ids"], file_inputs["input_ids"]))
        for key in ("feature_beg", "fake_token_len", "decision_position"):
            self.assertEqual(inputs[key], file_inputs[key])

    def test_rejects_empty_and_partial_samples(self):
        for audio in (b"", b"\0", PCM + b"\0"):
            with self.subTest(length=len(audio)), self.assertRaisesRegex(ValueError, "PCM16"):
                score_pcm(self.score, audio)
        self.model.assert_not_called()

    def test_packing_and_probability_checks_are_preserved(self):
        self.model.return_value.noul_logits.fill_(float("nan"))
        with self.assertRaisesRegex(ValueError, "probability"):
            score_pcm(self.score, PCM)
        self.processor.max_length = 1
        with self.assertRaisesRegex(ValueError, "max_length"):
            score_pcm(self.score, PCM)
