import hashlib
import importlib.util
import io
import json
from pathlib import Path
import struct
import tarfile
import tempfile
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "finetune" / "prepare_speech_commands.py"
DEMO = json.loads((ROOT / "examples/tasks/speech_command/demo.json").read_text())
UNKNOWN = "backward bed bird cat dog eight five follow forward four happy house learn marvin nine one seven sheila six three tree two visual wow zero".split()


def wav(value):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(struct.pack("<h", value) * 1000)
    return buf.getvalue()


def archive(path, content):
    with tarfile.open(path, "w:gz") as tar:
        for name, payload in content.items():
            member = tarfile.TarInfo("./" + name)
            member.size = len(payload)
            tar.addfile(member, io.BytesIO(payload))
    return hashlib.sha256(path.read_bytes()).hexdigest()


class SpeechCommandsTrainingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.full = self.root / "full.tar.gz"
        self.test = self.root / "test.tar.gz"
        self.out = self.root / "training"
        self.words = [k for k in DEMO["criteria"] if k not in ("silence", "unknown")] + UNKNOWN
        content = {}
        validation = []
        for w, word in enumerate(self.words):
            for n in range(30 if w < 10 else 2):
                for group in ("aaa", "bbb"):
                    name = f"{word}/{group}{n:02x}_nohash_0.wav"
                    content[name] = wav(1 + 60*w + 2*n + int(group == "bbb"))
                    if group == "bbb":
                        validation.append(name)
        self.leak = wav(24000)
        content.update({"yes/fff_nohash_0.wav": self.leak, "go/fff_nohash_1.wav": wav(24001),
                        "yes/ddd_nohash_0.wav": wav(24002), "yes/eee_nohash_0.wav": self.leak,
                        "_background_noise_/room.wav": wav(24003), "LICENSE": b"original notice",
                        "validation_list.txt": ("\n".join(validation) + "\n").encode(),
                        "testing_list.txt": b"yes/fff_nohash_0.wav\n"})
        self.hashes = (archive(self.full, content), archive(self.test, {"_unknown_/bird_ddd_nohash_0.wav.wav": wav(24004),
                                                                       "yes/fff_nohash_0.wav": self.leak, "_silence_/1000.wav": wav(24003)}))

    def prepare(self, count, out=None, hashes=None):
        self.assertTrue(SCRIPT.is_file(), "Training archive preparation entry point is missing")
        spec = importlib.util.spec_from_file_location("speech_commands_training", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.prepare(self.full, self.test, self.out if out is None else out, count, 2, 42, self.hashes if hashes is None else hashes)

    def test_keeps_speakers_audio_and_backgrounds_separate(self):
        self.prepare(25)
        rows = {}
        for split, count in [("train", 25), ("validation", 2)]:
            rows[split] = [json.loads(line) for line in (self.out / (split + ".jsonl")).read_text().splitlines()]
            for label in DEMO["criteria"]:
                self.assertEqual(sum(r["target"] == label for r in rows[split]), count)
            for row in rows[split]:
                self.assertEqual(row["split"], split)
                self.assertEqual(row["task_id"], "speech_command")
                self.assertEqual(row["request"], {**DEMO, "audio": row["request"]["audio"]})
                self.assertEqual(list(row["request"]["criteria"]), list(DEMO["criteria"]))
                audio = self.out / row["request"]["audio"][0]
                self.assertTrue(audio.is_file())
                src = row["provenance"]
                if row["target"] == "silence":
                    self.assertEqual(src["source"], "procedural-background-v1")
                    self.assertNotIn("_background_noise_", str(src))
                else:
                    self.assertNotIn(src["speaker_id"], ("fff", "ddd"))
                    self.assertNotEqual(audio.read_bytes(), self.leak)
        by_split = lambda split,key: {r["provenance"][key] for r in rows[split] if key in r["provenance"]}
        self.assertFalse(by_split("train", "speaker_id") & by_split("validation", "speaker_id"))
        self.assertFalse(by_split("train", "pcm_sha256") & by_split("validation", "pcm_sha256"))
        self.assertEqual({r["provenance"]["source_word"] for r in rows["train"] if r["target"] == "unknown"}, set(UNKNOWN))
        second = self.root / "repeat"
        self.prepare(25, out=second)
        for filename in ("train.jsonl", "validation.jsonl", "protocol.json"):
            self.assertEqual((self.out / filename).read_bytes(), (second / filename).read_bytes())

    def test_wrong_corrupt_or_insufficient_archive_cannot_leave_output(self):
        for hashes, count in [(("0"*64, self.hashes[1]), 2), (self.hashes, 1000)]:
            with self.subTest(count=count):
                with self.assertRaises(ValueError):
                    self.prepare(count, hashes=hashes)
                self.assertFalse(self.out.exists())
