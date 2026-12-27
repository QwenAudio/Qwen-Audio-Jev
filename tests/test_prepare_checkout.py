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
SWIFT = "finetune/ms_swift/prepare.py"
LAUNCHER = "finetune/ms_swift/train_cpu.py"
KESPEECH = "benchmark/dialect/KeSpeech/prepare.py"
LIVETALK = "benchmark/rank_livetalk.py"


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
        for script in ("benchmark/prepare.py", *VALIDATORS, SCORER, SWIFT, LAUNCHER, KESPEECH, LIVETALK):
            with self.subTest(script=script):
                result = self.command(script, "--help", isolated=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("--help", result.stdout)

    def test_importing_commands_leaves_the_search_path_unchanged(self):
        code = (
            "import sys\n"
            "sys.path[:0] = sys.argv[1:]\n"
            "before = sys.path.copy()\n"
            "from benchmark import prepare, run, evaluate, rank_livetalk\n"
            "from benchmark.dialect.KeSpeech import prepare as kespeech\n"
            "from finetune import train\n"
            "from finetune.ms_swift import prepare as swift, train_cpu\n"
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
        commands = {
            **dict.fromkeys(VALIDATORS, ("--validate-only",)),
            SCORER: ("--predictions", "pred.jsonl", "--output", "metrics.json"),
            SWIFT: ("--split", "train", "--output", "swift.jsonl"),
            LIVETALK: ("--predictions", "pred.jsonl", "--csv", "rank.csv"),
        }
        for script, flags in commands.items():
            with self.subTest(script=script):
                result = self.command(script, "--data", "labels.jsonl", *flags)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("labels.jsonl:2: Duplicate JSON key 'target'", result.stderr)
        for filename in ("metrics.json", "swift.jsonl", "rank.csv"):
            self.assertFalse((self.cwd / filename).exists())

    def test_swift_launcher_rejects_conflicting_labels_with_older_sdk(self):
        (self.cwd / "config.json").write_text("{}")
        (self.cwd / "labels.jsonl").write_text('{"target":0,"target":1}\n')
        result = self.command(LAUNCHER, "--model", ".", "--output", "run",
                              "--train", "labels.jsonl", "--validation", "validation.jsonl")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("labels.jsonl:1: Duplicate JSON key 'target'", result.stderr)
        self.assertFalse((self.cwd / "run").exists())

    def test_swift_uses_checkout_and_keeps_label_position(self):
        (self.cwd / "a.wav").write_bytes(b"placeholder")
        row = {"id": "a", "split": "train", "target": "down", "request": {
            "audio": ["a.wav"], "task": "choice", "question": "Which word?",
            "criteria": {"up": None, "down": None, "go": None}}}
        source = self.cwd / "labels.jsonl"
        source.write_text(json.dumps(row), encoding="utf-8")
        flags = ("--data", source.name, "--split", "train", "--output", "swift.jsonl")
        result = self.command(SWIFT, *flags)
        self.assertEqual(result.returncode, 0, result.stderr)
        converted = json.loads((self.cwd / "swift.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(converted["target_probs"], [0, 1, 0])
        request = json.loads(converted["chat_template_kwargs"]["jev_request"])
        self.assertEqual(list(request["criteria"]), ["up", "down", "go"])

    def test_kespeech_rejects_conflicting_references_before_conversion(self):
        (self.cwd / "input.jsonl").write_text('\n{"reference":"Mandarin","reference":"Beijing"}\n')
        result = self.command(KESPEECH, "--input", "input.jsonl", "--output", "dialect.jsonl")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("input.jsonl:2: Duplicate JSON key 'reference'", result.stderr)
        self.assertFalse((self.cwd / "dialect.jsonl").exists())

    def test_livetalk_module_checks_predictions_with_older_sdk(self):
        (self.cwd / "a.wav").write_bytes(b"placeholder")
        row = {"id": "a", "split": "test", "target": 0, "request": {
            "audio": ["a.wav"], "task": "score", "question": "Rate the audio.",
            "criteria": ["bad", "poor", "fair", "good", "excellent"], "score_values": [1, 2, 3, 4, 5]}}
        (self.cwd / "test.jsonl").write_text(json.dumps(row))
        (self.cwd / "pred.jsonl").write_text('{"id":"a","response":{},"response":{}}\n')
        result = subprocess.run(
            [sys.executable, "-S", "-m", "benchmark.rank_livetalk", "--data", "test.jsonl",
             "--predictions", "pred.jsonl", "--csv", "rank.csv"],
            cwd=self.cwd, env=dict(os.environ, PYTHONPATH=os.pathsep.join((str(ROOT), str(self.cwd)))),
            capture_output=True, text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("pred.jsonl:1: Duplicate JSON key 'response'", result.stderr)
        self.assertFalse((self.cwd / "rank.csv").exists())


if __name__ == "__main__":
    unittest.main()
