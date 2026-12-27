"""Exercise repeated audio selection in the CPU notebook without downloading weights."""
import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "examples" / "first_audio_decision.ipynb"
CELLS = {c["id"]: "".join(c["source"]) for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]}


class AudioSelectionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "my sample.wav"
        self.path.write_bytes(b"first")
        self.display = Mock()
        self.run = Mock(side_effect=AssertionError("must not run inference"))
        self.env = dict(Path=Path, workspace=self.root, bin_dir=self.root, checkpoint=self.root,
                        runtime_env={}, tempfile=tempfile, subprocess=SimpleNamespace(
                            run=self.run, PIPE=subprocess.PIPE, DEVNULL=subprocess.DEVNULL))

    def select(self):
        def preview(data=None, filename=None):
            return data if data is not None else Path(filename).read_bytes()

        module = SimpleNamespace(Audio=preview, display=self.display)
        cell = CELLS["audio"].replace('audio_file = ""', f"audio_file = {str(self.path)!r}")
        with patch.dict(sys.modules, {"IPython.display": module}):
            exec(cell, self.env)

    def test_failed_selection_invalidates_previous_recording(self):
        self.select()
        self.path = self.root / "missing.wav"
        with self.assertRaises(FileNotFoundError):
            self.select()
        with self.assertRaisesRegex(RuntimeError, "Step 3"):
            exec(CELLS["ask"], self.env)
        self.run.assert_not_called()

    def test_replacement_requires_new_preview(self):
        self.select()
        self.display.assert_called_once_with(b"first")
        self.path.write_bytes(b"other")
        with self.assertRaisesRegex(RuntimeError, "Step 3"):
            exec(CELLS["ask"], self.env)
        self.run.assert_not_called()

        self.select()
        self.display.assert_called_with(b"other")

        def decide(args, **kwargs):
            sent = Path(args[args.index("--audio") + 1])
            self.path.write_bytes(b"third")
            self.assertEqual(sent.read_bytes(), b"other")
            return subprocess.CompletedProcess(args, 0, stdout=json.dumps({
                "answers": {"q1": {"choice": "English", "probabilities": {"English": 1.0}}}
            }))

        self.run.side_effect = decide
        with patch("builtins.print"):
            exec(CELLS["ask"], self.env)
        self.run.assert_called_once()
        self.assertEqual(self.env["answer"]["choice"], "English")
        self.assertEqual(self.path.read_bytes(), b"third")
        sent = self.run.call_args.args[0]
        self.assertFalse(Path(sent[sent.index("--audio") + 1]).exists())

    def test_deleted_file_cannot_be_scored(self):
        self.select()
        self.path.unlink()
        with self.assertRaisesRegex(RuntimeError, "Step 3"):
            exec(CELLS["ask"], self.env)
        self.run.assert_not_called()

    def test_failed_decision_gives_a_safe_retry_instead_of_a_deleted_log(self):
        self.select()
        for cause, hint in [
            ("ValueError: Audio packing failed: request requires 2072 tokens", "shorter clip"),
            ("ValueError: FFmpeg exited with status 1", "PCM WAV"),
            ("ValueError: FFmpeg did not decode any audio samples", "PCM WAV"),
            ("Unexpected error", "Step 1"),
            (None, "Step 1"),
        ]:
            with self.subTest(cause=cause):
                def fail(args, **kwargs):
                    self.assertEqual(kwargs["stderr"], subprocess.DEVNULL)
                    run = Path(args[args.index("--work-dir") + 1])
                    if cause:
                        directory = run / "request_123"
                        directory.mkdir()
                        (directory / "runtime.log").write_text(
                            f"private diagnostic {self.path}\n{cause}\n", encoding="utf-8")
                    return subprocess.CompletedProcess(args, 2, stdout="")

                self.run.side_effect = fail
                self.env["answer"] = {"choice": "stale"}
                with patch("builtins.print") as display, self.assertRaisesRegex(RuntimeError, hint) as error:
                    exec(CELLS["ask"], self.env)
                display.assert_not_called()
                self.assertIsNone(self.env["answer"])
                message = str(error.exception)
                self.assertNotIn("private diagnostic", message)
                self.assertNotIn(str(self.path), message)
                args = self.run.call_args.args[0]
                run = Path(args[args.index("--work-dir") + 1])
                self.assertNotIn(str(run), message)
                self.assertFalse(run.exists())

    def test_more_than_64_candidates_stops_before_inference(self):
        self.select()
        cell = CELLS["ask"].replace('["English", "French", "Mandarin Chinese"]',
                                     repr([str(i) for i in range(65)]))
        with self.assertRaisesRegex(ValueError, "64"):
            exec(cell, self.env)
        self.run.assert_not_called()
