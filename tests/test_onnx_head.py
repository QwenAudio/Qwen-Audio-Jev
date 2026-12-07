import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from examples import tiny_onnx
from qwen_audio_jev.decision_head import read_descriptor


def tensor_file(entries):
    header = {}
    raw = bytearray()
    for name, (shape, dtype, value) in entries.items():
        start = len(raw)
        raw.extend(value * int(np.prod(shape)))
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(raw)]}
    encoded = json.dumps(header).encode()
    return struct.pack("<Q", len(encoded)) + encoded + raw


class PortableOnnxHeadTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def head(self, entries, task="noul"):
        path = self.root / "example.safetensors"
        data = tensor_file(entries)
        path.write_bytes(data)
        spec = {"task": task, "weights": path.name, "sha256": hashlib.sha256(data).hexdigest(),
                "base_receipt_sha256": tiny_onnx.TINY_BASE_RECEIPT}
        descriptor = self.root / "decision-head.json"
        descriptor.write_text(json.dumps(spec))
        return descriptor

    def test_all_heads_accept_short_and_checkpoint_names_and_transpose(self):
        for task, rows, name in (("choice", 64, "val_2726"), ("noul", 1, "val_2728"),
                                 ("score", 10, "val_2730")):
            for prefix in ("", f"jev_decision_head.{task}."):
                with self.subTest(task=task, prefix=prefix):
                    desc = self.head({prefix + "weight": ([rows, 1024], "BF16", b"\xc0\x3f"),
                                      prefix + "bias": ([rows], "BF16", b"\x00\xc0")}, task)
                    arrays = tiny_onnx.head_initializers(read_descriptor(desc))
                    self.assertEqual(set(arrays), {name, f"heads.{task}.bias"})
                    self.assertEqual(arrays[name].shape, (1024, rows))
                    self.assertEqual(arrays[name].dtype, np.float32)
                    self.assertTrue(arrays[name].flags.c_contiguous)
                    np.testing.assert_equal(arrays[name], 1.5)
                    np.testing.assert_equal(arrays[f"heads.{task}.bias"], -2.0)

    def test_weight_rows_are_transposed_for_onnx_matmul(self):
        data = tensor_file({"weight": ([10, 1024], "BF16", b"\0\0"),
                            "bias": ([10], "BF16", b"\0\0")})
        data = bytearray(data)
        offset = 8 + struct.unpack_from("<Q", data)[0] + 2 * (3 * 1024 + 5)
        struct.pack_into("<H", data, offset, 0x3F80)
        path = self.root / "score.safetensors"
        path.write_bytes(data)
        spec = {"task": "score", "weights": path, "sha256": hashlib.sha256(data).hexdigest(),
                "base_receipt_sha256": tiny_onnx.TINY_BASE_RECEIPT}
        spec["base_receipt_sha256"] = tiny_onnx.TINY_PIPELINE_BASE_RECEIPT
        weights = tiny_onnx.head_initializers(spec)["val_2730"]
        self.assertEqual(np.argwhere(weights).tolist(), [[5, 3]])
        self.assertEqual(weights[5, 3], 1.0)

    @unittest.skipUnless(os.environ.get("JEV_ONNX_MODEL"), "requires the pinned ONNX runtime and graphs")
    def test_zero_noul_head_reaches_paired_offline_and_every_streaming_window(self):
        import wave

        model = Path(os.environ["JEV_ONNX_MODEL"])
        descriptor = self.head({"weight": ([1, 1024], "BF16", b"\0\0"),
                                "bias": ([1], "BF16", b"\0\0")})
        with wave.open(str(self.root / "clip.wav"), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(b"\0\0" * 3000)
        request = self.root / "request.json"
        params = {"task": "noul", "question_id": "q1", "question": "Is there speech?"}
        request.write_text(json.dumps({**params, "audio": ["clip.wav", "clip.wav"]}))
        offline = tiny_onnx.run(request, model, 4, descriptor)
        self.assertEqual(offline["answers"]["q1"]["noul"], 0.5)
        request.write_text(json.dumps({**params, "audio": ["clip.wav"], "streaming": True,
                                       "pad_final_chunk": True}))
        stream = tiny_onnx.run(request, model, 4, descriptor)
        results = [step["response"]["answers"]["q1"]["noul"] for step in stream["steps"]]
        self.assertEqual(results, [0.5, 0.5])

    def test_wrong_base_hash_and_incompatible_payloads(self):
        weight = ([1, 1024], "BF16", b"\0\0")
        bias = ([1], "BF16", b"\0\0")
        for field, value in (("base_receipt_sha256", "0" * 64), ("sha256", "0" * 64)):
            spec = read_descriptor(self.head({"weight": weight, "bias": bias}))
            spec[field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "base receipt|SHA-256"):
                tiny_onnx.head_initializers(spec)
        for invalid in ({"weight": weight}, {"weight": weight, "bias": bias, "third": bias},
                        {"weight": weight, "jev_decision_head.noul.bias": bias},
                        {"weight": ([1024, 1], "BF16", b"\0\0"), "bias": bias},
                        {"weight": weight, "bias": ([1], "F16", b"\0\0")},
                        {"weight": weight, "bias": ([1], "BF16", b"\xc0\x7f")}):
            with self.subTest(keys=list(invalid)), self.assertRaises(ValueError):
                tiny_onnx.head_initializers(read_descriptor(self.head(invalid)))

    def test_every_runtime_asset_is_authenticated_before_opening_a_session(self):
        expected = {"frontend/frontend.onnx", "frontend/frontend.onnx.data", "audio/audio.onnx",
                    "decoder/decoder.onnx", "tokenizer.json"}
        self.assertEqual(set(tiny_onnx.ONNX_ASSETS), expected)
        for bad in expected:
            def digest(path):
                name = path.relative_to(self.root).as_posix()
                return "0" * 64 if name == bad else tiny_onnx.ONNX_ASSETS[name]
            with self.subTest(bad=bad), patch.object(tiny_onnx, "digest_file", digest):
                with self.assertRaisesRegex(ValueError, bad):
                    tiny_onnx.verify_onnx_assets(self.root)
