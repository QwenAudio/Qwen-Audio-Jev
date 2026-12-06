"""Keep both user-facing task indexes in sync with the runnable catalog."""

import json
import re
import unittest
from pathlib import Path


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
TASK_ROW = re.compile(
    r"^\| \[[^\]]+\]\((tasks/([^/]+)/README\.md)\) \| `([^`]+)` \| "
    r"\[[^\]]+\]\((\.\./benchmark/[^)]+/README\.md)\)",
    re.MULTILINE,
)


class TaskIndexTest(unittest.TestCase):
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
