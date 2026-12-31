"""Turn scoring with raw PCM and file callbacks, without a checkpoint."""

import importlib.util
from pathlib import Path
import struct
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave

from qwen_audio_jev.turn_completion import load_tiny, score_pcm


PCM = struct.pack("<hhhh", -32768, -1, 0, 32767)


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
