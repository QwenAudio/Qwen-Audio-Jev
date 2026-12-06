from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from qwen_audio_jev import JevModel
from qwen_audio_jev.cli import main
from qwen_audio_jev.protocol import normalize_request


class CliTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        audio = Path(directory.name) / "audio.wav"
        audio.write_bytes(b"placeholder")
        self.audio = str(audio)

    def invoke(self, arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(arguments)
        return code, stdout.getvalue(), stderr.getvalue()

    def flags(self):
        return ["--task", "choice", "--question", "Which?", "--criteria", '["A","B"]',
                "--audio", self.audio, "--validate-only"]

    def test_validate_only_needs_no_weights_or_runtime(self):
        with patch("qwen_audio_jev.hf_runner.inspect_hf_checkpoint", side_effect=AssertionError("must not read weights")):
            code, stdout, stderr = self.invoke(self.flags())
        self.assertEqual(code, 0, stderr)
        self.assertEqual(json.loads(stdout)["status"], "VALIDATED")

    def test_public_variants_and_checkpoint_aliases_work_without_runtime(self):
        from qwen_audio_jev.cli import parser
        names = {"base": "qwen-audio-3.1-jev", "tiny": "qwen-audio-3.1-jev-tiny"}
        for alias, name in names.items():
            for value in (alias, name):
                with self.subTest(variant=value):
                    self.assertEqual(parser().parse_args(["--variant", value]).variant, name)
                    self.assertEqual(JevModel(variant=value).variant, name)
                    code, stdout, stderr = self.invoke(self.flags() + ["--variant", value])
                    self.assertEqual(code, 0, stderr)
                    self.assertEqual(json.loads(stdout)["status"], "VALIDATED")
        for value in ("qwen-audio-3.1-unknown", "Qwen-Audio-3.1-Jev", [], 1):
            with self.subTest(variant=value), self.assertRaisesRegex(ValueError, "Unsupported Jev variant"):
                JevModel(variant=value)

    def test_sdk_and_cli_are_consistent(self):
        code, stdout, stderr = self.invoke(self.flags())
        sdk = JevModel().predict(task="choice", question="Which?", criteria=["A", "B"],
                                 audio=self.audio, mode="validate-only")
        self.assertEqual(code, 0, stderr)
        self.assertEqual(json.loads(stdout), sdk)

    def test_score_mapping_flags_and_sdk_are_consistent(self):
        code, stdout, stderr = self.invoke([
            "--task", "score", "--question", "Quality?", "--criteria", '["low","high"]',
            "--score-values", '[1,5]', "--audio", self.audio, "--validate-only"])
        sdk = JevModel().predict(task="score", question="Quality?", criteria=["low", "high"],
                                 score_values=[1, 5], audio=self.audio, mode="validate-only")
        self.assertEqual(code, 0, stderr)
        self.assertEqual(json.loads(stdout), sdk)
        self.assertEqual(sdk["score_values"], [1, 5])

    def test_invalid_score_mapping_flags_fail_before_worker(self):
        code, _, stderr = self.invoke(self.flags() + ["--score-values", "not-json"])
        self.assertEqual(code, 2)
        self.assertIn("--score-values must be valid JSON", stderr)
        code, _, stderr = self.invoke(["--input", "anything.json", "--score-values", "[1,5]"])
        self.assertEqual(code, 2)
        self.assertIn("not both", stderr)

    def test_json_file_paths_relative_to_file_not_cwd(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "sample.wav").write_bytes(b"placeholder")
            path = root / "request.json"
            path.write_text(json.dumps({"task": "noul", "question": "Speech?", "audio": "sample.wav"}))
            code, stdout, stderr = self.invoke(["--input", str(path), "--validate-only"])
            self.assertEqual(code, 0, stderr)
            self.assertEqual(json.loads(stdout)["audio"], [str((root / "sample.wav").resolve())])

    def test_output_parent_created_and_existing_output_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "result.json"
            code, stdout, stderr = self.invoke(self.flags() + ["--output", str(path)])
            self.assertEqual(code, 0, stderr)
            before = path.read_bytes()
            code, stdout, stderr = self.invoke(self.flags() + ["--output", str(path)])
            self.assertEqual(code, 2)
            self.assertIn("already exists", stderr)
            self.assertEqual(path.read_bytes(), before)

    def test_noul_criteria_default(self):
        code, stdout, stderr = self.invoke(["--task", "noul", "--question", "Speech?",
                                            "--audio", self.audio, "--validate-only"])
        self.assertEqual(code, 0, stderr)
        self.assertEqual(json.loads(stdout)["criteria"], [0, 1])

    def test_file_and_flags_cannot_be_mixed(self):
        code, stdout, stderr = self.invoke(["--input", "anything.json", "--task", "noul", "--validate-only"])
        self.assertEqual(code, 2)
        self.assertIn("not both", stderr)

    def test_invalid_criteria_has_clear_error(self):
        flags = self.flags()
        flags[flags.index('["A","B"]')] = "not-json"
        code, stdout, stderr = self.invoke(flags)
        self.assertEqual(code, 2)
        self.assertIn("valid JSON", stderr)

    def test_actual_inference_requires_explicit_checkpoint(self):
        flags = self.flags()[:-1]
        with patch.dict(os.environ, {}, clear=True):
            code, stdout, stderr = self.invoke(flags)
        self.assertEqual(code, 2)
        self.assertIn("JEV_CHECKPOINT", stderr)

    def test_sdk_import_and_validate_do_not_import_torch(self):
        script = ("import sys; from qwen_audio_jev import JevModel; "
                  "result=JevModel().predict(task='noul',question='Speech?',"
                  "audio=sys.argv[1],mode='validate-only'); "
                  "assert result['status']=='VALIDATED'; assert 'torch' not in sys.modules")
        completed = subprocess.run([sys.executable, "-c", script, self.audio], capture_output=True, text=True, check=False)
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_cpu_selection_with_cli_and_vllm(self):
        flags = self.flags() + ["--gpus", "0"]
        code, stdout, stderr = self.invoke(flags)
        self.assertEqual(code, 0, stderr)
        self.assertEqual(json.loads(stdout)["status"], "VALIDATED")
        code, _, stderr = self.invoke(flags + ["--backend", "vllm"])
        self.assertEqual(code, 2)
        self.assertIn("CPU inference requires the HF backend", stderr)

    def test_unsupported_profiles_rejected_before_runtime(self):
        for values in ({"gpus": 2}, {"gpus": 8}, {"seq_length": 123}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                JevModel(**values)

    def test_output_cannot_write_inside_source_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "model_weights"
            source.mkdir()
            path = source / "response.json"
            code, stdout, stderr = self.invoke(self.flags() + ["--checkpoint", str(source), "--output", str(path)])
            self.assertEqual(code, 2)
            self.assertIn("source checkpoint", stderr)
            self.assertFalse(path.exists())

    def test_cli_preserves_question_id(self):
        code, stdout, stderr = self.invoke(self.flags() + ["--question-id", "custom-id"])
        self.assertEqual(code, 0, stderr)
        self.assertEqual(json.loads(stdout)["question_id"], "custom-id")

    def test_missing_request_points_to_help(self):
        code, stdout, stderr = self.invoke(["--validate-only"])
        self.assertEqual(code, 2)
        self.assertIn("--help", stderr)

    def test_legacy_checkpoint_options_are_rejected(self):
        for flag in ("--checkpoint-repair-config", "--runtime-dir"):
            with self.subTest(flag=flag), redirect_stderr(io.StringIO()) as stderr:
                with self.assertRaises(SystemExit) as exit_code:
                    main(self.flags() + [flag, "/not/provided"])
                self.assertEqual(exit_code.exception.code, 2)
                self.assertIn(f"unrecognized arguments: {flag}", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
