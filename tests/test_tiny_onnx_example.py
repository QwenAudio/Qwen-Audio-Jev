import json
import os
from pathlib import Path
import tempfile
import unittest
import wave

from examples.speech_commands_onnx import REQUEST, load_classifier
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

    def test_speech_commands_rejects_an_unrecognized_decoder(self):
        decoder = self.root / "decoder"
        decoder.mkdir()
        (decoder / "decoder.onnx").write_bytes(b"different model")
        with self.assertRaisesRegex(ValueError, "decoder does not match"):
            load_classifier(self.root, self.root / "choice.safetensors")

    @unittest.skipUnless(os.environ.get("JEV_ONNX_MODEL") and os.environ.get("JEV_SPEECH_COMMAND_HEAD"),
                         "requires pinned ONNX graphs and the Speech Commands head")
    def test_speech_commands_applies_head_to_original_graphs(self):
        from jev_onnx.pipeline import load_waveform
        from qwen_audio_jev.protocol import bundle_for, normalize_request, validate_response

        model = Path(os.environ["JEV_ONNX_MODEL"])
        wrong = self.root / "choice.safetensors"
        wrong.write_bytes(b"different adapter")
        with self.assertRaisesRegex(ValueError, "Choice head does not match"):
            load_classifier(model, wrong)

        classify = load_classifier(model, Path(os.environ["JEV_SPEECH_COMMAND_HEAD"]), threads=1)
        with self.assertRaisesRegex(ValueError, "201 samples"):
            classify([])
        request = json.loads(REQUEST.read_text())
        waveform = load_waveform(REQUEST.parent / request["audio"][0])
        response = classify(waveform)
        validate_response(bundle_for(normalize_request(request, REQUEST.parent)), response)
        answer = response["answers"]["speech_command"]
        scores = answer["probabilities"]
        self.assertEqual(list(scores), list(request["criteria"]))
        self.assertEqual(answer["choice"], "left")
        self.assertAlmostEqual(sum(scores.values()), 1.0)
        # This background recording gives about 0.10 for silence with the original head.
        self.assertAlmostEqual(scores["silence"], 0.3372, delta=0.035)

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
