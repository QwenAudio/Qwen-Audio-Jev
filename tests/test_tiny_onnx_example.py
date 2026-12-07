import json
import os
from pathlib import Path
import tempfile
import unittest
import wave

from examples.speech_commands_onnx import REQUEST, load_classifier
from examples.tiny_onnx import run
from qwen_audio_jev.protocol import bundle_for, normalize_request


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

    def test_streaming_still_requires_one_input_recording(self):
        self.recording(2560)
        for fields, error in (({"audio": ["clip.wav", "clip.wav"]}, "one audio stream"),
                              ({"audio_roles": ["reference"]}, "input role")):
            with self.subTest(fields=fields):
                self.write_request(streaming=True, **fields)
                with self.assertRaisesRegex(ValueError, error):
                    run(self.request, self.root, 1)

    def test_offline_slots_preserve_roles_question_and_both_clip_lengths(self):
        from examples.tiny_onnx import offline_tokens

        self.recording(2560)
        for roles in (["reference", "comparison"], ["input", "input"], ["comparison"]):
            with self.subTest(roles=roles):
                lengths = [2, 3][:len(roles)]
                self.write_request(audio=["clip.wav"] * len(roles), audio_roles=roles,
                                   question_id="same_voice")
                bundle = bundle_for(normalize_request(json.loads(self.request.read_text()), self.root))
                system = bundle["example"]["messages"][0]["content"]
                self.assertEqual([a["role"] for a in bundle["request"]["state"]["audio"]], roles)
                self.assertIn("same_voice", system)
                # Use bytes as tokens so the expected delimiters and offsets are explicit.
                def encode(text):
                    return list(text.encode("utf-8"))

                prefix = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n".encode()
                expected = prefix + b"<|audio_start|>\x00\x00<|audio_end|>"
                starts = [len(prefix) + len(b"<|audio_start|>")]
                if len(roles) == 2:
                    starts.append(len(expected) + len(b"<|audio_start|>"))
                    expected += b"<|audio_start|>\x00\x00\x00<|audio_end|>"
                expected += b"<decide>"
                ids, offsets = offline_tokens(bundle, lengths, encode, len(expected))
                self.assertEqual(ids, list(expected))
                self.assertEqual(offsets, starts)
                with self.assertRaisesRegex(ValueError, "context"):
                    offline_tokens(bundle, lengths, encode, len(expected) - 1)

    @unittest.skipUnless(os.environ.get("JEV_ONNX_MODEL"), "requires community runtime and graphs")
    def test_paired_speaker_and_mapped_score(self):
        model = Path(os.environ["JEV_ONNX_MODEL"])
        examples = Path(__file__).resolve().parents[1] / "examples"
        demo = examples / "tasks/speaker_verification/demo.json"
        request = json.loads(demo.read_text())
        request["audio"] = [str((demo.parent / x).resolve()) for x in request["audio"]]
        self.write_request(**request)
        same = run(self.request, model, 4)["answers"][request["question_id"]]["noul"]
        self.assertGreater(same, 0.95)
        request["audio"][1] = str(examples / "audios/tasks/0b1785dba56f22af426ccb25.wav")
        self.write_request(**request)
        different = run(self.request, model, 4)["answers"][request["question_id"]]["noul"]
        self.assertLess(different, 0.25)
        request.update(task="score", question_id="similarity",
                       question="How similar are the voices in audio_0 and audio_1?",
                       criteria=["different", "uncertain", "similar"], score_values=[1, 2, 3])
        self.write_request(**request)
        score = run(self.request, model, 4)["answers"]["similarity"]
        self.assertAlmostEqual(score["mapped_score"], score["score"] + 1)
        self.assertEqual(list(score["legend"].values()), request["criteria"])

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
