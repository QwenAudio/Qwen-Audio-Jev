"""Exercise data commands outside the checkout with no installed SDK or an older SDK."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
VALIDATORS = ("benchmark/run.py", "finetune/train.py")
SCORER = "benchmark/evaluate.py"


class CheckoutCommandTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.cwd = Path(work.name)
        # The 0.6.0 wheel provides these two functions but lacks unique_json_object.
        legacy = self.cwd / "qwen_audio_jev"
        legacy.mkdir()
        (legacy / "__init__.py").touch()
        (legacy / "data.py").write_text("load_examples = write_jsonl = None\n")

    def command(self, script, *args, isolated=False):
        return subprocess.run(
            [sys.executable, "-IS" if isolated else "-S", str(ROOT / script), *args],
            cwd=self.cwd, env=dict(os.environ, PYTHONPATH=str(self.cwd)),
            capture_output=True, text=True,
        )

    def prepare(self, *args):
        return self.command("benchmark/prepare.py", "--task", "language", "--split", "train",
                            "--output", "train.jsonl", *args)

    def test_help_without_an_installed_sdk(self):
        for script in ("benchmark/prepare.py", *VALIDATORS, SCORER):
            with self.subTest(script=script):
                result = self.command(script, "--help", isolated=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("--help", result.stdout)

    def test_importing_commands_leaves_the_search_path_unchanged(self):
        code = (
            "import sys\n"
            "sys.path[:0] = sys.argv[1:]\n"
            "before = sys.path.copy()\n"
            "from benchmark import prepare, run, evaluate\n"
            "from finetune import train\n"
            "assert sys.path == before\n"
        )
        subprocess.run([sys.executable, "-IS", "-c", code, str(ROOT), str(ROOT / "src")],
                       cwd=self.cwd, check=True)

    def test_csv_from_older_environment_validates_without_an_install(self):
        (self.cwd / "a.wav").write_bytes(b"placeholder")
        (self.cwd / "labels.csv").write_text("id,audio_0,target\na,a.wav,English\n")
        result = self.prepare("--csv", "labels.csv")
        self.assertEqual(result.returncode, 0, result.stderr)
        row = json.loads((self.cwd / "train.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(row["target"], "English")
        for script in VALIDATORS:
            with self.subTest(script=script):
                result = self.command(script, "--data", "train.jsonl", "--validate-only", isolated=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout)["records"], 1)

    def test_ambiguous_chatml_rejected_before_audio_conversion(self):
        row = {"messages": [
            {"role": "user", "content": '{"questions":{"q":{"type":"noul","instructions":"Speech?"}}}'},
            {"role": "assistant", "content": '{"answers":{"q":{"noul":0,"noul":1}}}'},
        ]}
        (self.cwd / "labels.jsonl").write_text(json.dumps(row))
        result = self.prepare("--native", "labels.jsonl", "--question-id", "q")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("labels.jsonl:1: Duplicate JSON key 'noul'", result.stderr)
        self.assertFalse((self.cwd / "train.jsonl").exists())

    def test_older_sdk_cannot_mask_conflicting_labels(self):
        (self.cwd / "labels.jsonl").write_text('\n{"target":0,"target":1}\n')
        for script in (*VALIDATORS, SCORER):
            flags = ("--validate-only",)
            if script == SCORER:
                flags = ("--predictions", "pred.jsonl", "--output", "metrics.json")
            with self.subTest(script=script):
                result = self.command(script, "--data", "labels.jsonl", *flags)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("labels.jsonl:2: Duplicate JSON key 'target'", result.stderr)
        self.assertFalse((self.cwd / "metrics.json").exists())


if __name__ == "__main__":
    unittest.main()
