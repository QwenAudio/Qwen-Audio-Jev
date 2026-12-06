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
        if "run_dir" not in environment:
            location = tempfile.TemporaryDirectory()
            self.addCleanup(location.cleanup)
            environment["run_dir"] = Path(location.name)
        values = {"Path": Path, "work": self.work, "run_dir": environment.pop("run_dir")}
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

    def test_recovery_matches_the_original_audio_and_split(self):
        self.cache.write_bytes(self.valid)
        run_dir = self.work / "run-test"
        run_dir.mkdir()
        first = self.prepare(run_dir=run_dir)
        self.assertEqual(self.prepare(run_dir=run_dir), first)
        with self.assertRaisesRegex(ValueError, "data"):
            self.prepare(run_dir=run_dir, ESC10_TEST_FOLD="1")
        next((first / "audio").glob("*.wav")).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "data"):
            self.prepare(run_dir=run_dir)


class Esc10RetryTest(unittest.TestCase):
    def setUp(self):
        book = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        self.cells = {c["id"]: "".join(c["source"]) for c in book["cells"]}
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.calls = []
        data = self.root / "data"
        data.mkdir()
        self.scope = dict(Path=Path, json=json, tempfile=tempfile, run_dir=self.root,
                          jev_source=self.root / "Jev", recipe=self.root / "FunASR",
                          checkpoint=self.root / "base", env={}, run=self.run_command,
                          data_dir=data, prepared_for=(self.root, data), verify_data=lambda: None)

    def run_cell(self, name):
        with redirect_stdout(io.StringIO()):
            exec(self.cells[name], self.scope)

    def run_command(self, args, log, env):
        args = list(map(str, args))
        self.calls.append(args)
        def arg(name):
            return Path(args[args.index(name) + 1])
        if "--validate-only" in args:
            (self.root / log).write_text("valid")
        elif args[0].endswith("train.py"):
            target = arg("--output")
            if "--resume" not in args:
                target.mkdir()
            (target / "model.pt").touch()
            (target / "model.pt.best").touch()
        elif args[0].endswith("export.py"):
            arg("--output").mkdir()
        elif args[0].endswith("run.py"):
            with arg("--output").open("x") as f:
                f.write("prediction")
        elif args[0].endswith("evaluate.py"):
            with arg("--output").open("x") as f:
                json.dump(dict(records=80, accuracy=0.5, macro_f1=0.5), f)

    def test_training_reenters_native_resume_and_rejects_partial_first_epoch(self):
        self.run_cell("train")
        self.assertNotIn("--resume", self.calls[-1])
        self.run_cell("train")
        self.assertIn("--resume", self.calls[-1])
        (self.root / "train" / "model.pt").unlink()
        with self.assertRaisesRegex(RuntimeError, "epoch"):
            self.run_cell("train")
        with self.assertRaisesRegex(RuntimeError, "train"):
            self.run_cell("export")

    def test_interrupted_export_and_evaluation_leave_earlier_results_untouched(self):
        self.run_cell("train")
        self.run_cell("export")
        first_export = self.scope["exported_checkpoint"]
        self.run_cell("export")
        self.assertNotEqual(first_export, self.scope["exported_checkpoint"])
        self.assertTrue(first_export.is_dir())
        (self.root / "original.predictions.jsonl").write_text("partial")
        self.run_cell("evaluate")
        first = self.scope["evaluation_dir"]
        self.run_cell("evaluate")
        second = self.scope["evaluation_dir"]
        self.assertNotEqual(first, second)
        self.assertEqual((self.root / "original.predictions.jsonl").read_text(), "partial")
        for round_dir in [first, second]:
            for model in ["original", "tuned"]:
                self.assertTrue((round_dir / f"{model}.metrics.json").is_file())

    def test_new_run_cannot_export_weights_or_evaluate_a_different_run(self):
        self.run_cell("train")
        self.run_cell("export")
        self.scope["data_dir"] = self.root / "other"
        with self.assertRaisesRegex(RuntimeError, "train"):
            self.run_cell("export")
        with self.assertRaisesRegex(RuntimeError, "export"):
            self.run_cell("evaluate")

    def test_failed_export_invalidates_previous_success(self):
        self.run_cell("train")
        self.run_cell("export")
        def broken(*args):
            raise RuntimeError("export failed")
        self.scope["run"] = broken
        with self.assertRaisesRegex(RuntimeError, "export failed"):
            self.run_cell("export")
        with self.assertRaisesRegex(RuntimeError, "export"):
            self.run_cell("evaluate")

    def test_failed_data_preparation_cannot_train_with_an_earlier_fold(self):
        self.run_cell("train")
        values = self.scope
        values.update(work=self.root, trained_for="old", exported_for="old")
        with patch.dict(os.environ, {"ESC10_TEST_FOLD": "invalid"}, clear=True):
            with self.assertRaisesRegex(ValueError, "ESC10_TEST_FOLD"):
                self.run_cell("prepare-data")
        with self.assertRaisesRegex(RuntimeError, "prepar"):
            self.run_cell("train")
        self.assertIsNone(values["exported_for"])

    def test_skipping_training_does_not_require_its_local_helpers(self):
        self.scope.update(trained_for=None, exported_for=None)
        for cell, message in [("export", "train"), ("evaluate", "export")]:
            with self.subTest(cell=cell), self.assertRaisesRegex(RuntimeError, message):
                self.run_cell(cell)
