import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from safetensors.torch import save_file
from qwen_audio_jev.decision_head import read_descriptor, verified_tensors


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class DecisionHeadTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.base = self.root / 'base'
        self.base.mkdir()
        self.raw = self.root / 'head.safetensors'
        self.desc = self.root / 'head.json'
        self.source = {'weight': torch.ones(1, 3).bfloat16(), 'bias': torch.zeros(1).bfloat16()}
        self.prefix = 'jev_decision_head.noul.'
        save_file({self.prefix + k: v for k, v in self.source.items()}, self.base / 'model.safetensors')
        for name in ('config.json', 'tokenizer_config.json', 'tokenizer.json', 'mel_filters.npz'):
            (self.base / name).write_bytes(b'{}')
        self.receipt = self.base / 'HF_EXPORT_COMPLETE.json'
        self.records = [{'file': p.name, 'bytes': p.stat().st_size, 'sha256': digest(p)}
                        for p in sorted(self.base.iterdir())]
        self.write_receipt()
        self.write_head(self.source)

    def write_receipt(self):
        self.receipt.write_text(json.dumps({'format': 'huggingface_qwen_audio_jev_v1',
                                            'status': 'PASS', 'files': self.records}))

    def write_head(self, tensors):
        save_file(tensors, self.raw)
        self.desc.write_text(json.dumps({'task': 'noul', 'weights': self.raw.name,
                                         'sha256': digest(self.raw), 'base_receipt_sha256': digest(self.receipt)}))

    def test_published_naming_conventions(self):
        for prefix in ('', self.prefix):
            self.write_head({prefix + k: v for k, v in self.source.items()})
            result = verified_tensors(self.base, read_descriptor(self.desc))
            layer = torch.nn.Linear(3, 1)
            layer.load_state_dict(result)
            self.assertEqual(layer(torch.ones(3)).item(), 3)

    def test_snapshot_symlinks_and_standalone_descriptor_alias(self):
        snapshot = self.root / "snapshots" / "revision"
        blobs = self.root / "blobs"
        snapshot.mkdir(parents=True)
        blobs.mkdir()
        descriptor_blob = blobs / digest(self.desc)
        weight_blob = blobs / digest(self.raw)
        self.desc.rename(descriptor_blob)
        self.raw.rename(weight_blob)
        alias = snapshot / self.desc.name
        weight_alias = snapshot / self.raw.name
        try:
            alias.symlink_to(Path("../../blobs") / descriptor_blob.name)
            weight_alias.symlink_to(Path("../../blobs") / weight_blob.name)
        except OSError as error:
            self.skipTest(f"Directory does not support symlinks: {error}")

        def load():
            return verified_tensors(self.base, read_descriptor(alias))

        self.assertTrue(torch.equal(load()["weight"], self.source["weight"]))

        project = self.root / "project"
        project.mkdir()
        outside_alias = project / "my-head.json"
        outside_alias.symlink_to(Path("../snapshots/revision") / self.desc.name)
        nested = verified_tensors(self.base, read_descriptor(outside_alias))
        self.assertTrue(torch.equal(nested["weight"], self.source["weight"]))

        # Some local setups link only the descriptor, next to the original weights.
        weight_alias.unlink()
        weight_blob.rename(blobs / self.raw.name)
        self.assertTrue(torch.equal(load()["bias"], self.source["bias"]))

        # A local sibling is authoritative. A corrupt or dangling link must fail.
        weight_alias.write_bytes(b"corrupt weights")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            load()
        weight_alias.unlink()
        weight_alias.symlink_to(blobs / "missing")
        with self.assertRaises(FileNotFoundError):
            load()

    def test_loader_replaces_only_named_head_and_accepts_an_index(self):
        from qwen_audio_jev.hf.inference import load_inference_model
        from qwen_audio_jev.hf.modeling_jev import JevForAudioDecision

        shard = self.base / 'part-0001.safetensors'
        (self.base / 'model.safetensors').rename(shard)
        index = self.base / 'model.safetensors.index.json'
        index.write_text(json.dumps({'weight_map': {self.prefix + k: shard.name for k in self.source}}))
        self.records = [r for r in self.records if r['file'] != 'model.safetensors']
        for p in (index, shard):
            self.records.append({'file': p.name, 'bytes': p.stat().st_size, 'sha256': digest(p)})
        self.write_receipt()
        self.write_head(self.source)
        model = torch.nn.Module()
        model.jev_decision_head = torch.nn.ModuleDict({task: torch.nn.Linear(3, 1) for task in ('noul', 'choice')})
        before = model.jev_decision_head.choice.weight.detach().clone()
        with patch.object(JevForAudioDecision, 'from_pretrained', return_value=model):
            loaded = load_inference_model(self.base, 'cpu', decision_head=read_descriptor(self.desc))
        self.assertTrue(torch.equal(loaded.jev_decision_head.choice.weight, before))
        self.assertEqual(loaded.jev_decision_head.noul(torch.ones(3)).item(), 3)
        save_file(self.source, self.base / 'model.safetensors')
        with self.assertRaisesRegex(ValueError, 'both'):
            verified_tensors(self.base, read_descriptor(self.desc))

    def test_incomplete_wrong_head_shape_dtype_or_nonfinite(self):
        bad = [{'weight': self.source['weight']}, dict(self.source, extra=self.source['bias'].clone()),
               {'jev_decision_head.score.' + k: v for k, v in self.source.items()},
               dict(self.source, bias=torch.ones(2).bfloat16()), dict(self.source, bias=torch.zeros(1)),
               dict(self.source, bias=torch.tensor([float('nan')]).bfloat16())]
        for tensors in bad:
            with self.subTest(keys=list(tensors)):
                self.write_head(tensors)
                with self.assertRaises(ValueError):
                    verified_tensors(self.base, read_descriptor(self.desc))

    def test_reject_changed_adapter_base_receipt_or_tokenizer(self):
        spec = read_descriptor(self.desc)
        original = self.raw.read_bytes()
        self.raw.write_bytes(original + b'x')
        with self.assertRaisesRegex(ValueError, 'SHA'):
            verified_tensors(self.base, spec)
        self.raw.write_bytes(original)
        self.receipt.write_bytes(self.receipt.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'receipt'):
            verified_tensors(self.base, spec)
        self.write_receipt()
        (self.base / 'tokenizer.json').write_bytes(b'xx')
        with self.assertRaisesRegex(ValueError, 'tokenizer'):
            verified_tensors(self.base, spec)

    def test_receipt_must_cover_actual_model(self):
        self.records = [r for r in self.records if r['file'] != 'model.safetensors']
        self.write_receipt()
        self.write_head(self.source)
        with self.assertRaisesRegex(ValueError, 'model.safetensors'):
            verified_tensors(self.base, read_descriptor(self.desc))

    def test_descriptor_rejects_unknown_task_and_nonlocal_filename(self):
        original = json.loads(self.desc.read_text())
        for patch in ({'task': 'unknown'}, {'weights': '../head.safetensors'},
                      {'weights': r'..\head.safetensors'}, {'sha256': 'untrusted'}):
            self.desc.write_text(json.dumps(dict(original, **patch)))
            with self.assertRaises(ValueError):
                read_descriptor(self.desc)


class PortableComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        script = Path(__file__).resolve().parents[1] / "examples/decision_heads/compare.py"
        spec = importlib.util.spec_from_file_location("compare_heads", script)
        cls.example = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.example)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.audio = self.root / "first.wav"
        self.audio.write_bytes(b"fixture")
        self.package = self.root / "head.zip"
        self.weights = b"test weights"
        self.descriptor = dict(task="score", weights="score.safetensors",
                               sha256=hashlib.sha256(self.weights).hexdigest(),
                               base_receipt_sha256=self.example.TINY_RECEIPT)
        self.template = dict(task="score", question_id="quality", question="How clear?",
                             criteria=["low", "high"], score_values=[1, 5])

    def bundle(self, **entries):
        files = {"decision-head.json": json.dumps(self.descriptor),
                 "request.json": json.dumps(self.template),
                 "score.safetensors": self.weights}
        with ZipFile(self.package, "w", ZIP_DEFLATED) as archive:
            for name, data in {**files, **entries}.items():
                archive.writestr(name, data)

    def test_compare_returns_both_answers_and_keeps_audio_paths_local(self):
        self.bundle()
        seen = []

        def infer(model, request):
            seen.append(model.decision_head)
            self.assertEqual(model.gpus, 0)
            self.assertEqual(request["score_values"], [1, 5])
            self.assertEqual(request["audio"], [str(self.audio.resolve())])
            if model.decision_head:
                path = Path(read_descriptor(model.decision_head)["weights"])
                self.assertEqual(path.read_bytes(), self.weights)
            return {"answers": {"quality": {"mapped_score": 3 if model.decision_head else 4}}}

        with patch.object(self.example.JevModel, "infer", infer):
            result = self.example.compare(self.package, [self.audio], checkpoint=self.root)
        self.assertEqual(result, {"original": {"mapped_score": 4}, "adapted": {"mapped_score": 3},
                                  "request": self.template, "sha256": self.descriptor["sha256"]})
        self.assertEqual(len(seen), 2)
        self.assertFalse(any(Path(p).exists() for p in seen if p))

    def test_validate_only_checks_two_roles_and_ordered_choice_without_loading(self):
        self.descriptor["task"] = "choice"
        self.template = dict(task="choice", question_id="pair", question="Which one?",
                             criteria=[{"name": "z", "description": None},
                                       {"name": "a", "description": "Second"}],
                             audio_roles=["reference", "comparison"])
        self.bundle()
        second = self.root / "second.wav"
        second.write_bytes(b"other fixture")
        with patch.object(self.example, "JevModel") as model:
            with self.assertRaisesRegex(ValueError, "reference.*comparison.*got 1"):
                self.example.compare(self.package, [self.audio], validate_only=True)
            result = self.example.compare(self.package, [self.audio, second], validate_only=True)
            self.assertEqual(result["request"], self.template)
            self.assertEqual(result["status"], "VALIDATED")
            model.assert_not_called()
            infer = model.return_value.infer
            infer.return_value = {"answers": {"pair": {"choice": "z"}}}
            self.example.compare(self.package, [self.audio, second])
            self.assertEqual(infer.call_count, 2)
            for call in infer.call_args_list:
                request = call.args[0]
                self.assertEqual(request["audio"], [str(self.audio.resolve()), str(second.resolve())])
                self.assertEqual(request["audio_roles"], ["reference", "comparison"])
                self.assertEqual(list(request["criteria"]), ["z", "a"])

    def test_reject_invalid_packages_before_inference(self):
        for overrides in [
            {"score.safetensors": b"wrong bytes"},
            {"score.safetensors": b"x" * (205 * 1024)},
            {"../extra": b"unexpected"},
            {"decision-head.json": json.dumps(dict(self.descriptor, weights="../score.safetensors"))},
            {"decision-head.json": json.dumps(dict(self.descriptor, base_receipt_sha256="0" * 64))},
            {"request.json": json.dumps(dict(self.template, audio=["bundled.wav"]))},
            {"request.json": json.dumps(dict(self.template, task="noul"))},
            {"request.json": json.dumps(dict(self.template, score_values=[5, 1]))},
            {"request.json": '{"task":"score",' + json.dumps(self.template)[1:]},
        ]:
            with self.subTest(fields=list(overrides)), patch.object(self.example, "JevModel") as model:
                self.bundle(**overrides)
                with self.assertRaises(ValueError):
                    self.example.compare(self.package, [self.audio])
                model.assert_not_called()

    def manifest(self, targets, **last):
        rows = [dict(id=f"clip-{i}", split="test", target=target,
                     request=dict(self.template, audio=[self.audio.name]))
                for i, target in enumerate(targets)]
        rows[-1].update(last)
        path = self.root / "records.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def test_compare_manifest_pairs_by_id_and_uses_level_indices(self):
        self.bundle()
        data = self.manifest([0.25, 1])
        calls = []

        def batch(model, requests):
            calls.append(bool(model.decision_head))
            self.assertEqual(model.gpus, 0)
            self.assertEqual(len(requests), 2)
            for request in requests:
                self.assertNotIn("target", request)
                self.assertNotIn("id", request)
                self.assertEqual(request["audio"], [str(self.audio.resolve())])
            scores = [0.25, 0.5] if model.decision_head else [1, 1]
            return [{"answers": {"quality": {"score": s, "mapped_score": 1 + 4*s}}} for s in scores]

        with patch.object(self.example.JevModel, "infer_batch", batch):
            result = self.example.compare_manifest(self.package, data)
        self.assertEqual(calls, [True, False])
        self.assertEqual(result["metric"], "mae_levels")
        self.assertEqual((result["original"], result["adapted"]), (0.375, 0.25))
        self.assertEqual([r["id"] for r in result["items"]], ["clip-0", "clip-1"])
        self.assertEqual([r["change"] for r in result["items"]], ["improved", "regressed"])
        self.assertNotIn(self.audio.name, json.dumps(result))

    def test_compare_manifest_rejects_mixed_splits_and_prompt_drift_before_loading(self):
        self.descriptor["task"] = "choice"
        self.template = dict(task="choice", question_id="command", question="Which?",
                             criteria={"yes": None, "no": None})
        self.bundle()
        good = dict(self.template, audio=[self.audio.name])
        with patch.object(self.example, "JevModel") as model:
            for bad in [dict(split="train"), dict(split="demo"), dict(id="clip-0"),
                        dict(request=dict(good, question_id="another")),
                        dict(request=dict(good, question="Changed?")),
                        dict(request=dict(good, criteria={"no": None, "yes": None})),
                        dict(request=dict(good, audio_roles=["reference"])),
                        dict(request=dict(good, audio=[self.audio.name] * 2))]:
                with self.subTest(last=bad), self.assertRaises(ValueError):
                    self.example.compare_manifest(self.package, self.manifest(["yes", "no"], **bad))
            data = self.manifest(["yes", "no"])
            self.assertEqual(self.example.compare_manifest(self.package, data, validate_only=True)["records"], 2)
            model.assert_not_called()

    def test_compare_manifest_accuracy_and_soft_vote_mse(self):
        for task, criteria, targets, adapted, original, metric, expected in [
            ("choice", ["z", "a"], ["z", "a"], ["z", "a"], ["a", "a"], "accuracy", (0.5, 1)),
            ("noul", [0, 1], [0.25, 0.5], [0.25, 0.5], [0.75, 0.5], "mse", (0.125, 0)),
        ]:
            with self.subTest(task=task), patch.object(self.example.JevModel, "infer_batch") as batch:
                self.descriptor["task"] = task
                self.template = dict(task=task, question_id="q", question="Which?", criteria=criteria)
                self.bundle()
                data = self.manifest(targets)
                batch.side_effect = [[{"answers": {"q": {task: item}}} for item in values]
                                     for values in (adapted, original)]
                result = self.example.compare_manifest(self.package, data)
                self.assertEqual(result["metric"], metric)
                self.assertEqual((result["original"], result["adapted"]), expected)
                self.assertEqual([r["change"] for r in result["items"]], ["improved", "unchanged"])

    def test_manifest_rejects_duplicate_targets_wrong_scale_and_training_data(self):
        self.bundle()
        with patch.object(self.example, "JevModel") as model:
            data = self.manifest([0.25])
            text = data.read_text(encoding="utf-8")
            data.write_text(text.replace('"target":', '"target":0,"target":'), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate JSON"):
                self.example.compare_manifest(self.package, data)
            mismatch = dict(self.template, audio=[self.audio.name], score_values=[0, 1])
            with self.assertRaisesRegex(ValueError, "clip-0"):
                self.example.compare_manifest(self.package, self.manifest([0.25], request=mismatch))
            with self.assertRaisesRegex(ValueError, "training"):
                self.example.compare_manifest(self.package, self.manifest([1], split="train"))
            model.assert_not_called()

    def test_incomplete_manifest_predictions_cannot_produce_metrics(self):
        self.bundle()
        with patch.object(self.example.JevModel, "infer_batch", return_value=[]):
            with self.assertRaisesRegex(RuntimeError, "Incomplete adapted batch"):
                self.example.compare_manifest(self.package, self.manifest([0.25]))
