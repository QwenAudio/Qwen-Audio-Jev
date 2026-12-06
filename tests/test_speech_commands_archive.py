import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "benchmark" / "prepare_speech_commands.py"
SPEC = importlib.util.spec_from_file_location("prepare_speech_commands", SCRIPT)
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)


class TestSpeechCommandsArchive(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.archive = self.root / "test.tar.gz"
        self.output = self.root / "prepared"

    def write_archive(self, names):
        with tarfile.open(self.archive, "w:gz") as archive:
            for name in names:
                data = name.encode()
                member = tarfile.TarInfo("./" + name)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
        return hashlib.sha256(self.archive.read_bytes()).hexdigest()

    def test_keeps_original_bytes_and_label_order(self):
        names = ["yes/sample.wav", "_unknown_/x.wav", "_silence_/b.wav", "LICENSE", "README.md"]
        digest = self.write_archive(names)
        prepare.prepare(self.archive, self.output, digest)
        rows = [json.loads(line) for line in (self.output / "test.jsonl").read_text().splitlines()]
        self.assertEqual([r["id"] for r in rows], sorted(names[:3]))
        self.assertEqual([r["target"] for r in rows], ["silence", "unknown", "yes"])
        demo = json.loads(prepare.DEMO.read_text())
        for row in rows:
            request = row["request"]
            self.assertEqual(request["question_id"], demo["question_id"])
            self.assertEqual(request["question"], demo["question"])
            self.assertEqual(list(request["criteria"]), list(demo["criteria"]))
            self.assertEqual((self.output / request["audio"][0]).read_bytes(), row["id"].encode())
        self.assertEqual((self.output / "LICENSE").read_bytes(), b"LICENSE")
        with self.assertRaises(FileExistsError):
            prepare.prepare(self.archive, self.output, digest)

    def test_wrong_digest_never_creates_output(self):
        self.write_archive(["yes/a.wav"])
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            prepare.prepare(self.archive, self.output)
        self.assertFalse(self.output.exists())

    def test_invalid_or_duplicate_record_cannot_leave_partial_output(self):
        for invalid in ["../outside.wav", "yes/a.wav", "other/b.wav"]:
            with self.subTest(invalid=invalid):
                digest = self.write_archive(["yes/a.wav", invalid])
                with self.assertRaises(ValueError):
                    prepare.prepare(self.archive, self.output, digest)
                self.assertFalse(self.output.exists())
