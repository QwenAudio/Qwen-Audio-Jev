"""Check prompt bytes and actual frontend token positions independently of GPU weights."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import wave
from unittest import mock

from qwen_audio_jev.protocol import make_request, SYSTEM
import test_hf as hf_tests

AUDIO = str(Path(__file__).resolve().parents[1] / "examples/audios/noul-reference.wav")


class PromptProtocolTests(unittest.TestCase):
    def test_system_request_and_user_audio_are_separated_for_all_heads(self):
        for task, criteria in (("choice", {"B": "bird", "A": "dog"}),
                               ("noul", {"true": "Same", "false": "Different"}),
                               ("score", ["low", "high"])):
            for count in (1, 2):
                with self.subTest(task=task, count=count):
                    data = make_request(task, "Question?", criteria, [AUDIO] * count)
                    system, user, _ = data["example"]["messages"]
                    self.assertEqual(system["content"], SYSTEM + "\n\n" +
                                     json.dumps(data["request"], ensure_ascii=False, separators=(",", ":")))
                    self.assertEqual(user["content"], "".join(
                        f"<|audio_start|><|FUNAUDIO:{i}|><|audio_end|>" for i in range(count)) + "<decide>")
                    self.assertTrue(all("content" not in a for a in data["request"]["state"]["audio"]))
                    self.assertEqual(data["request"]["questions"]["q1"]["criteria"], criteria)

    def test_reserved_query_tokens_cannot_be_injected(self):
        for marker in ("<decide>", "<decide_streaming>"):
            with self.subTest(marker=marker), self.assertRaisesRegex(ValueError, "reserved"):
                make_request("choice", "Question?", [marker, "other"], [AUDIO])

    def test_streaming_cli_validation_does_not_need_weights(self):
        from qwen_audio_jev.cli import main
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(["--streaming", "--pad-final-chunk", "--task", "noul", "--question",
                         "Speech?", "--audio", AUDIO, "--variant", "tiny", "--validate-only"])
        self.assertEqual(code, 0)
        result = json.loads(output.getvalue())
        self.assertTrue(result["streaming"])
        self.assertEqual(result["chunk_samples"], 2560)


@unittest.skipUnless(hf_tests.hf_available(), "Optional torch and Transformers 5.3.0")
class PackedPromptTests(unittest.TestCase):
    def test_frontend_prefix_positions_and_exact_length_budget(self):
        import numpy as np
        import torch
        from streaming_fixtures import aligned_tokenizer
        from qwen_audio_jev.hf.processing_jev import JevProcessor
        tokenizer = aligned_tokenizer()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            filters = root / "mel_filters.npz"
            np.savez(filters, mel_128=np.ones((128, 201), dtype=np.float32))
            path = root / "input.wav"
            with wave.open(str(path), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(16000)
                stream.writeframes(b"\x01\x00" * 16000)

            def decode_pcm(path, **kwargs):
                with wave.open(str(path), "rb") as stream:
                    return torch.frombuffer(bytearray(stream.readframes(stream.getnframes())),
                                            dtype=torch.int16).float() / 32768

            for rate in (8, 16):
                processor = JevProcessor(tokenizer, filters, audio_downsample=rate)
                processor._prepare_frontend()
                with mock.patch("qwen_audio_jev._vendor.funasr.utils.load_utils.load_audio", side_effect=decode_pcm):
                    for task, criteria in (("choice", {"B": "bird", "A": "dog"}),
                                           ("noul", {"true": "Same", "false": "Different"}),
                                           ("score", ["low", "high"])):
                        for count in (1, 2):
                            with self.subTest(rate=rate, task=task, count=count):
                                request = dict(task=task, question="Question?", criteria=criteria,
                                               audio=[str(path)] * count)
                                inputs = processor(request)
                                system_request = {"state": {"audio": [
                                    {"id": f"audio_{i}", "role": "input"} for i in range(count)]},
                                    "model": "qwen-audio-jev", "questions": {"q1": {
                                        "type": task, "instructions": "Question?", "criteria": criteria}}}
                                prefix = ("<|im_start|>system\n" + SYSTEM + "\n\n" +
                                          json.dumps(system_request, ensure_ascii=False, separators=(",", ":")) +
                                          "<|im_end|>\n<|im_start|>user\n")
                                expected = tokenizer.encode(prefix)
                                for size in inputs["fake_token_len"]:
                                    expected += tokenizer.encode("<|audio_start|>") + [0] * size
                                    expected += tokenizer.encode("<|audio_end|>")
                                expected += tokenizer.encode("<decide>")
                                self.assertEqual(inputs["input_ids"][0].tolist(), expected)
                                self.assertEqual(inputs["decision_position"], len(expected) - 1)
                    processor.max_length = len(expected)
                    processor(request)
                    processor.max_length -= 1
                    with self.assertRaises(ValueError):
                        processor(request)

    def test_missing_query_token_is_rejected_without_modifying_tokenizer(self):
        from streaming_fixtures import aligned_tokenizer
        from qwen_audio_jev.hf.tokenization_jev import decision_token_id
        tokenizer = aligned_tokenizer()
        size = len(tokenizer)
        with self.assertRaisesRegex(ValueError, "one trained token"):
            decision_token_id(tokenizer, "<missing_query>")
        self.assertEqual(len(tokenizer), size)
