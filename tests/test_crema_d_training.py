"""Regression checks for modality, fractional targets and actor-grouped splits."""
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

from finetune import prepare_crema_d as recipe


class GuideCommandsTest(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "requires Bash")
    def test_all_documented_shell_blocks_parse(self):
        guide = Path(__file__).resolve().parents[1] / "finetune" / "crema_d.md"
        blocks = re.findall(r"^```bash\n(.*?)^```$", guide.read_text(encoding="utf-8"),
                            flags=re.MULTILINE | re.DOTALL)
        self.assertTrue(blocks)
        for number, block in enumerate(blocks, start=1):
            with self.subTest(block=number):
                subprocess.run(["bash", "-n"], input=block, text=True, check=True)


class ListenerVotesTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.audio = self.root / "AudioWAV"
        self.audio.mkdir()
        annotations = self.root / "processedResults"
        annotations.mkdir()
        self.table = annotations / "tabulatedVotes.csv"
        with self.table.open("w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(["", "fileName", "numResponses", *"ADFHNS"])
            for idx, actor in enumerate(range(1001, 1092), start=1):
                name = f"{actor}_DFA_HAP_XX"
                writer.writerow([100000 + idx, name, 8, 0, 1, 1, 3, 3, 0])
                writer.writerow([200000 + idx, name, 8, 0, 0, 0, 8, 0, 0])
                writer.writerow([300000 + idx, name, 8, 0, 0, 0, 8, 0, 0])
                with wave.open(str(self.audio / (name + ".wav")), "wb") as wav:
                    wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                    wav.writeframes(b"\x00\x00" * 16)
        # These voice rows intentionally have no WAV in the fixture: they must be
        # filtered before attempting to read audio or construct a training target.
        with self.table.open("a", encoding="utf-8", newline="") as out:
            writer = csv.writer(out, lineterminator="\n")
            for i, name in enumerate(sorted(recipe.EXCLUDED_PRESENTATIONS), start=100):
                writer.writerow([100000 + i, name, 7, 0, 0, 0, 0, 7, 0])
        self.digest = hashlib.sha256(self.table.read_bytes()).hexdigest()

    def test_listener_target_keeps_ties_and_excludes_other_modalities(self):
        out = self.root / "results"
        with patch.object(recipe, "VOTE_SHA256", self.digest):
            report = recipe.prepare(self.root, out, "joy")
        self.assertEqual(report["clips"], {"train": 72, "validation": 9, "test": 9, "demo": 1})
        self.assertEqual(report["actors"]["demo"], ["1001"])
        self.assertEqual(len(report["excluded_presentations"]), 4)
        self.assertEqual(len({actor for actors in report["actors"].values() for actor in actors}), 91)
        for file in out.glob("*.jsonl"):
            for line in file.read_text().splitlines():
                row = json.loads(line)
                self.assertEqual(row["target"], 3 / 8)
                self.assertEqual(row["request"]["question_id"], "listener_vote")
                self.assertEqual(row["provenance"]["voice_votes"]["N"], 3)
                self.assertIn(row["provenance"]["actor"], report["actors"][row["split"]])
                self.assertTrue((out / row["request"]["audio"][0]).is_file())

    def test_rejects_pointers_or_unrecognized_annotations_without_partial_output(self):
        out = self.root / "results"
        with self.assertRaisesRegex(ValueError, "published CREMA-D"):
            recipe.prepare(self.root, out, "joy")
        (self.audio / "1001_DFA_HAP_XX.wav").write_text("version https://git-lfs.github.com/spec/v1\n")
        with patch.object(recipe, "VOTE_SHA256", self.digest), self.assertRaisesRegex(ValueError, "Git LFS"):
            recipe.prepare(self.root, out, "joy")
        self.assertFalse(out.exists())

    def test_order_does_not_change_actor_assignments(self):
        with patch.object(recipe, "VOTE_SHA256", self.digest):
            rows = recipe.voice_rows(self.table)
        self.assertEqual(recipe.actor_splits(rows), recipe.actor_splits(reversed(rows)))


if __name__ == "__main__":
    unittest.main()
