"""Exercise the notebook's data cell; no GPU, dataset download or model."""
import csv
from collections import Counter
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave
import zipfile


NOTEBOOK = Path(__file__).resolve().parents[1] / "finetune/esc10.ipynb"
REVISION = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"


def sample_archive(*, omit_last=False):
    wav = io.BytesIO()
    with wave.open(wav, "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\0\0")
    result, metadata = io.BytesIO(), io.StringIO()
    rows = csv.writer(metadata)
    rows.writerow(["filename", "category", "fold", "src_file", "esc10"])
    prefix = f"ESC-50-{REVISION}/"
    with zipfile.ZipFile(result, "w") as archive:
        for fold in range(1, 6):
            for label in range(10):
                for clip in range(8):
                    if omit_last and (fold, label, clip) == (5, 9, 7):
                        continue
                    key = f"{fold}-{label}-{clip}"
                    rows.writerow([key + ".wav", f"class_{label}", fold, key, "True"])
                    archive.writestr(prefix + "audio/" + key + ".wav", wav.getvalue())
        archive.writestr(prefix + "meta/esc50.csv", metadata.getvalue())
        archive.writestr(prefix + "LICENSE", "synthetic test fixture")
    return result.getvalue()


class Esc10CacheTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        cell, = (c for c in notebook["cells"] if c["id"] == "prepare-data")
        cls.program = compile("".join(cell["source"]), str(NOTEBOOK), "exec")
        cls.valid = sample_archive()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.cache = self.work / "esc50.zip"

    def prepare(self, **environment):
        values = {"Path": Path, "work": self.work}
        with patch.dict(os.environ, environment, clear=True), redirect_stdout(io.StringIO()):
            exec(self.program, values)
        return values["data_dir"]

    def test_short_transfer_does_not_prevent_a_successful_retry(self):
        with patch("urllib.request.urlopen", side_effect=[
            io.BytesIO(self.valid[:100]), io.BytesIO(self.valid),
        ]) as download:
            with self.assertRaises(zipfile.BadZipFile):
                self.prepare()
            self.assertFalse(self.cache.exists())
            prepared = self.prepare()
            self.assertEqual(download.call_count, 2)
            self.assertEqual(self.cache.read_bytes(), self.valid)
            for split, count in [("train", 24), ("validation", 8), ("test", 8)]:
                rows = [json.loads(x) for x in (prepared / f"{split}.jsonl").read_text().splitlines()]
                self.assertEqual(Counter(r["target"] for r in rows),
                                 {f"class {i}": count for i in range(10)})
                self.assertTrue(all((prepared / r["request"]["audio"][0]).is_file() for r in rows))
            self.prepare()
            self.assertEqual(download.call_count, 2, "valid cache should be reused")

    def test_each_clip_is_held_out_once_across_five_runs(self):
        self.cache.write_bytes(self.valid)
        held_out = set()
        for fold in range(1, 6):
            validation = (fold - 2) % 5 + 1
            prepared = self.prepare(ESC10_TEST_FOLD=str(fold))
            for split, folds in [
                ("test", {fold}), ("validation", {validation}),
                ("train", set(range(1, 6)) - {fold, validation}),
            ]:
                records = [json.loads(x) for x in (prepared / f"{split}.jsonl").read_text().splitlines()]
                self.assertEqual({r["provenance"]["fold"] for r in records}, folds)
                if split == "test":
                    ids = {r["id"] for r in records}
                    self.assertTrue(held_out.isdisjoint(ids))
                    held_out.update(ids)
        self.assertEqual(len(held_out), 400)

    def test_invalid_test_fold_is_rejected_before_downloading(self):
        with patch("urllib.request.urlopen") as download:
            for value in ("0", "6", "first"):
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "ESC10_TEST_FOLD"):
                    self.prepare(ESC10_TEST_FOLD=value)
            download.assert_not_called()

    def test_wrong_archive_is_not_promoted_to_the_default_cache(self):
        wrong = io.BytesIO()
        with zipfile.ZipFile(wrong, "w") as archive:
            archive.writestr("other/README", "not the pinned layout")
        with patch("urllib.request.urlopen", return_value=io.BytesIO(wrong.getvalue())):
            with self.assertRaises(KeyError):
                self.prepare()
        self.assertFalse(self.cache.exists())

    def test_incomplete_split_leaves_no_cache_or_partial_manifests(self):
        with patch("urllib.request.urlopen", return_value=io.BytesIO(sample_archive(omit_last=True))):
            with self.assertRaisesRegex(ValueError, "Unexpected test label counts"):
                self.prepare()
        self.assertEqual(list(self.work.iterdir()), [])

    def test_invalid_user_archive_is_not_replaced_or_downloaded(self):
        path = self.work / "provided.zip"
        path.write_bytes(self.valid[:100])
        with patch("urllib.request.urlopen") as download:
            with self.assertRaises(zipfile.BadZipFile):
                self.prepare(ESC50_ARCHIVE=str(path))
            download.assert_not_called()
        self.assertEqual(path.read_bytes(), self.valid[:100])
        self.assertFalse(self.cache.exists())
