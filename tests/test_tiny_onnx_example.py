import json
import os
from pathlib import Path
import tempfile
import unittest
import wave

from examples.tiny_onnx import run


class TinyOnnxExampleTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.request = self.root / "request.json"

    def recording(self, samples):
        with wave.open(str(self.root / "clip.wav"), "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", ""))
            out.writeframes(bytes(2 * samples))

    def write_request(self, **fields):
        request = {"task": "noul", "question": "Is there speech?", "audio": "clip.wav"}
        self.request.write_text(json.dumps({**request, **fields}), encoding="utf-8")

    def test_paired_recordings_and_custom_roles_require_a_different_runtime(self):
        self.recording(2560)
        for fields in ({"audio": ["clip.wav", "clip.wav"]}, {"audio_roles": ["reference"]}):
            with self.subTest(fields=fields):
                self.write_request(**fields)
                with self.assertRaisesRegex(ValueError, "one recording with the input role"):
                    run(self.request, self.root, 1)

    @unittest.skipUnless(os.environ.get("JEV_ONNX_MODEL"), "requires community runtime and graphs")
    def test_partial_window_and_whole_clip_minimum(self):
        model = Path(os.environ["JEV_ONNX_MODEL"])
        self.recording(200)
        self.write_request()
        with self.assertRaisesRegex(ValueError, "201 samples"):
            run(self.request, model, 1)
        self.write_request(streaming=True)
        with self.assertRaisesRegex(ValueError, "pad_final_chunk"):
            run(self.request, model, 1)
        self.write_request(streaming=True, pad_final_chunk=True)
        result = run(self.request, model, 1)
        self.assertEqual(result["padded_samples"], 2360)
        self.assertEqual([s["end_sample"] for s in result["steps"]], [200])


if __name__ == "__main__":
    unittest.main()
