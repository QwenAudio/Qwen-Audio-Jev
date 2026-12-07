import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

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
