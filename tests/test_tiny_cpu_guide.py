"""Exercise the CPU guide commands with small stand-in CLI processes."""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("sh") and shutil.which("jq"), "requires sh and jq")
class TinyCpuGuideTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        guide = (ROOT / "docs/tiny-cpu-gguf.md").read_text(encoding="utf-8")
        section = guide.split("## Classify the bundled NSynth recording\n", 1)[1].split("\n## ", 1)[0]
        cls.command, = re.findall(r"(?ms)^```sh\n(.*?)^```$", section)

    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="jev guide ")
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        exe = self.work / "build/bin/audiocpp_cli"
        exe.parent.mkdir(parents=True)
        exe.write_text(
            "#!/bin/sh\nprintf '%s\\n' \"$@\" > \"$jev_work/args\"\n"
            "printf '%s\\n' \"$FIXTURE_STDOUT\"\nexit \"$FIXTURE_STATUS\"\n",
            encoding="utf-8",
        )
        exe.chmod(0o755)

    @staticmethod
    def line(choice, probabilities):
        answer = {"choice": choice, "probabilities": probabilities}
        return "custom_schema_output=" + json.dumps({"data": {"answers": {"instrument": answer}}})

    def classify(self, stdout, status=0):
        return subprocess.run(
            ["sh", "-c", self.command], cwd=ROOT, text=True, capture_output=True, timeout=10,
            env={**os.environ, "jev_work": str(self.work), "jev_gguf": str(self.work / "tiny.gguf"),
                 "FIXTURE_STDOUT": stdout, "FIXTURE_STATUS": str(status)},
        )

    def test_valid_result_uses_request_and_returns_the_selected_probability(self):
        result = self.classify("runtime log\n" + self.line("organ", {"organ": 0.8, "bass": 0.2}))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), {"choice": "organ", "probability": 0.8})
        args = (self.work / "args").read_text().splitlines()
        task = ROOT / "examples/tasks/instrument"
        request = json.loads((task / "demo.json").read_text())
        self.assertEqual((ROOT / args[args.index("--audio") + 1]).resolve(),
                         (task / request["audio"][0]).resolve())
        self.assertIn(request["question"], args)
        self.assertIn("question_id=" + request["question_id"], args)
        criteria, = (arg for arg in args if arg.startswith("criteria="))
        self.assertEqual(json.loads(criteria.split("=", 1)[1]), request["criteria"])

    def test_failed_cli_does_not_publish_even_a_well_formed_answer(self):
        result = self.classify(self.line("bass", {"bass": 1}), status=17)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout.strip(), "")

    def test_requires_one_valid_answer_for_an_actual_candidate(self):
        valid = self.line("bass", {"bass": 1})
        for label, output in {
            "no result": "diagnostic only", "duplicate": valid + "\n" + valid,
            "malformed": "custom_schema_output={", "missing probability": self.line("bass", {}),
            "string probability": self.line("bass", {"bass": "1"}),
            "out of range": self.line("bass", {"bass": 1.1}),
            "unknown candidate": self.line("oboe", {"oboe": 1}),
        }.items():
            with self.subTest(label=label):
                result = self.classify(output)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout.strip(), "")


    def test_streaming_guide_reads_each_step_before_sending_the_next(self):
        guide = (ROOT / "docs/tiny-cpu-gguf.md").read_text(encoding="utf-8")
        section = guide.split("## Stream speech activity from PCM on stdin\n", 1)[1]
        command, = re.findall(r"(?ms)^```sh\n(.*?)^```$", section)
        exe = self.work / "build/bin/audiocpp_cli"
        exe.write_text(f"#!{sys.executable}\n" + '''
import json, sys
from pathlib import Path

args = sys.argv[1:]
assert args[args.index("--mode") + 1] == "streaming"
assert args[args.index("--audio") + 1] == "-"
assert args[args.index("--input-format") + 1] == "s16le"
assert args[args.index("--input-rate") + 1] == "16000"
assert args[args.index("--input-channels") + 1] == "1"
path = Path(args[args.index("--out-dir") + 1]) / "qwen_audio_jev_decision.json"
for step in range(1, 37):
    packet = sys.stdin.buffer.read(5120)
    assert len(packet) == 5120
    p = float(any(packet))
    event = {"time_seconds": step * 0.16, "response": {"answers": {"vad": {"noul": p}}}}
    path.write_text(json.dumps({"payload_hex": json.dumps(event).encode().hex()}))
    print(f"artifact_out[qwen_audio_jev.decision]={path}", flush=True)
assert sys.stdin.buffer.read(1) == b""
''', encoding="utf-8")
        result = subprocess.run(
            ["sh", "-c", command], cwd=ROOT, text=True, capture_output=True, timeout=15,
            env={**os.environ, "jev_work": str(self.work), "jev_gguf": str(self.work / "tiny.gguf")},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = [0] * 8 + [1] * 20 + [0] * 8
        self.assertEqual(result.stdout.splitlines(), [
            f"{step * 0.16:.2f}s  {p:.4f}" for step, p in enumerate(expected, 1)
        ])
