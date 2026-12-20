"""Keep both user-facing task indexes in sync with the runnable catalog."""

import json
import re
import shlex
import subprocess
import sys
import unittest
from pathlib import Path


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
TASK_ROW = re.compile(
    r"^\| \[[^\]]+\]\((tasks/([^/]+)/README\.md)\) \| `([^`]+)` \| "
    r"\[[^\]]+\]\((\.\./benchmark/[^)]+/README\.md)\)",
    re.MULTILINE,
)


class TaskIndexTest(unittest.TestCase):
    def test_both_readmes_run_the_same_tiny_request(self):
        root = EXAMPLES.parent
        blocks = []
        for filename in ("README.md", "README.zh-CN.md"):
            guide = (root / filename).read_text(encoding="utf-8")
            blocks.append(re.search(r"(?ms)^```bash\n(.*?)^```$", guide).group(1))
        self.assertEqual(*blocks)
        lines = blocks[0].replace("\\\n", " ").splitlines()
        download, = [shlex.split(line) for line in lines if line.startswith("hf download ")]
        command, = [shlex.split(line) for line in lines if line.startswith("qwen-audio-jev ")]
        self.assertEqual(download[2], "FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny")
        self.assertEqual(download[download.index("--local-dir") + 1],
                         command[command.index("--checkpoint") + 1])
        self.assertEqual(command[command.index("--gpus") + 1], "0")
        result = subprocess.run(
            [sys.executable, "-m", "qwen_audio_jev", *command[1:], "--validate-only"],
            cwd=root, text=True, capture_output=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        request = json.loads(result.stdout)
        self.assertEqual(request["question_id"], "instrument_family")
        self.assertIn("bass", request["criteria"])
        self.assertEqual(request["audio"], [str(EXAMPLES / "audios/choice.wav")])

    def test_instrument_comparison_changes_only_candidates_and_prompt_id(self):
        from qwen_audio_jev.cli import load_batch

        root = EXAMPLES.parent
        sample = "examples/choice_candidates.jsonl"
        for filename in ("README.md", "README.zh-CN.md"):
            guide = (root / filename).read_text(encoding="utf-8")
            self.assertIn(f"]({sample})", guide)
            self.assertIn(f"--batch {sample} --output choices.jsonl", guide)

        original = json.loads((EXAMPLES / "choice.json").read_text(encoding="utf-8"))
        self.assertEqual(len(original["criteria"]), 10)
        reduced = dict(original["criteria"])
        del reduced["bass"]
        expected = [
            dict(original, question_id=qid, criteria=choices)
            for qid in ("instrument_family", "q1")
            for choices in (original["criteria"], reduced)
        ]
        lines = (root / sample).read_text(encoding="utf-8").splitlines()
        self.assertEqual([json.loads(line) for line in lines], expected)
        for (number, request), reference in zip(load_batch(root / sample), expected):
            with self.subTest(line=number):
                self.assertEqual(list(request["criteria"]), list(reference["criteria"]))
                self.assertEqual(request["audio"], [str(EXAMPLES / "audios/choice.wav")])

    def test_indexes_link_each_runnable_task_and_benchmark(self):
        catalog = json.loads((EXAMPLES / "tasks/catalog.json").read_text(encoding="utf-8"))
        for filename in ("TASKS.md", "TASKS.zh-CN.md"):
            with self.subTest(guide=filename):
                guide = (EXAMPLES / filename).read_text(encoding="utf-8")
                rows = TASK_ROW.findall(guide)
                self.assertCountEqual([task_id for _, _, task_id, _ in rows], catalog["tasks"].keys())
                for guide_path, directory, task_id, benchmark_path in rows:
                    self.assertEqual(directory, task_id)
                    self.assertTrue((EXAMPLES / guide_path).is_file(), guide_path)
                    self.assertTrue((EXAMPLES / benchmark_path).is_file(), benchmark_path)


if __name__ == "__main__":
    unittest.main()
