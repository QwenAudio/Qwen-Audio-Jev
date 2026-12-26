"""HF release contracts and inference for both model variants."""
import importlib.util
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
import wave
from unittest.mock import patch

from qwen_audio_jev.hf_runner import JevModel, inspect_hf_checkpoint, verify_export_receipt
from qwen_audio_jev.variants import normalize_variant


def hf_available():
    return all(importlib.util.find_spec(name) is not None for name in ("torch", "transformers"))


class HFCheckpointTests(unittest.TestCase):
    def test_full_export_copies_the_runtimes_registered_by_the_base(self):
        from finetune.train import copy_checkpoint_assets
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "base"
            output = Path(directory) / "full"
            base.mkdir()
            output.mkdir()
            modules = ("feature_extraction_jev.py", "pipeline_jev.py", "modeling_jev_decision.py")
            for name in modules:
                (base / name).write_bytes(name.encode("ascii"))
            (base / "HF_EXPORT_COMPLETE.json").write_bytes(b"original base receipt")
            copy_checkpoint_assets(base, output)
            self.assertEqual({path.name for path in output.iterdir()}, set(modules))
            for name in modules:
                self.assertEqual((output / name).read_bytes(), (base / name).read_bytes())


    def test_prepare_reports_public_variant_and_keeps_streaming_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio = root / "audio.wav"
            audio.write_bytes(b"placeholder")
            for variant in ("qwen-audio-3.1-jev", "qwen-audio-3.1-jev-tiny"):
                model = JevModel(variant=variant, work_dir=root / variant)
                inspected = {"variant": variant, "format": "huggingface-safetensors"}
                with self.subTest(variant=variant), patch.object(model, "preflight", return_value=inspected):
                    if variant == "qwen-audio-3.1-jev":
                        with self.assertRaisesRegex(ValueError, "Streaming requires"):
                            model.predict(task="noul", question="Speech?", audio=str(audio),
                                          streaming=True, mode="prepare-only")
                        self.assertFalse(model.work_dir.exists())
                    else:
                        prepared = model.predict(task="noul", question="Speech?", audio=str(audio),
                                                 streaming=True, mode="prepare-only")
                        self.assertEqual(prepared["variant"], variant)
                        state = json.loads((Path(prepared["run_dir"]) / "request.json").read_text())
                        self.assertEqual(state["checkpoint"]["variant"], variant)

    def test_hf_checkpoint_requires_config_json(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "config.json"):
                inspect_hf_checkpoint(directory)

    @staticmethod
    def write_export_receipt(root, files):
        records = []
        for name in files:
            content = (root / name).read_bytes()
            records.append({"file": name, "bytes": len(content),
                            "sha256": hashlib.sha256(content).hexdigest()})
        (root / "HF_EXPORT_COMPLETE.json").write_text(json.dumps({
            "status": "PASS", "format": "huggingface_qwen_audio_jev_v1", "files": records}))

    def test_legacy_receipt_accepts_edited_or_missing_model_card(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertFalse(verify_export_receipt(root))
            card = root / "README.md"
            card.write_text("original model card")
            (root / "config.json").write_text("{}")
            self.write_export_receipt(root, ["README.md", "config.json"])
            self.assertTrue(verify_export_receipt(root))
            card.write_text("updated model card with evaluation results")
            self.assertTrue(verify_export_receipt(root))
            card.unlink()
            self.assertTrue(verify_export_receipt(root))

    def test_receipt_checks_every_other_listed_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = ["model.safetensors.index.json", "part-00001.safetensors", "config.json",
                     "tokenizer.json", "chat_template.jinja", "mel_filters.npz", "modeling_jev.py",
                     "THIRD_PARTY_NOTICES.md"]
            for name in names:
                (root / name).write_bytes(b"A")
            self.write_export_receipt(root, names)
            self.assertTrue(verify_export_receipt(root))
            for name in names:
                with self.subTest(name=name):
                    (root / name).write_bytes(b"B")
                    with self.assertRaisesRegex(ValueError, "integrity check failed"):
                        verify_export_receipt(root)
                    (root / name).write_bytes(b"A")

    def test_multigpu_profile_rejected_before_checkpoint_access(self):
        for count in (-1, 2, 8):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "single-GPU"):
                JevModel(checkpoint="/missing", gpus=count)

    def test_cpu_bundle_and_dry_run_use_zero_gpus(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio = root / "a.wav"
            audio.write_bytes(b"placeholder")
            model = JevModel(gpus=0, work_dir=root)
            inspected = {"variant": "qwen-audio-3.1-jev-tiny", "format": "huggingface-safetensors"}
            with patch("qwen_audio_jev.hf_runner.inspect_hf_checkpoint", return_value=inspected):
                result = model.predict(task="noul", audio=str(audio), question="Speech?", mode="dry-run")
            data = json.loads((Path(result["run_dir"]) / "request.json").read_text())
            self.assertEqual(data["gpus"], 0)
            self.assertFalse(result["checks"]["single_gpu_only"])

    def test_cpu_rejects_base_checkpoint_before_creating_a_worker(self):
        model = JevModel(gpus=0)
        with patch("qwen_audio_jev.hf_runner.inspect_hf_checkpoint", return_value={"variant": "qwen-audio-3.1-jev"}):
            with self.assertRaisesRegex(ValueError, "CPU inference requires a Jev-Tiny checkpoint"):
                model.preflight()

    def test_validation_stays_independent_of_model_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "audio.wav"
            audio.write_bytes(b"placeholder")
            result = JevModel(checkpoint="/missing").predict(
                audio=str(audio), task="score", question="Quality?",
                criteria=["low", "high"], score_values=[1, 5], mode="validate-only")
        self.assertEqual(result["score_values"], [1, 5])


@unittest.skipUnless(hf_available(), "Optional torch and Transformers HF checks")
class NativeHFTests(unittest.TestCase):
    def test_processor_uses_tiny_frontend_rate_for_public_variant(self):
        from qwen_audio_jev.hf.processing_jev import JevProcessor
        from streaming_fixtures import aligned_tokenizer
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "mel_filters.npz").touch()
            for variant, rate in (("qwen-audio-3.1-jev", 8), ("qwen-audio-3.1-jev-tiny", 16)):
                (root / "config.json").write_text(json.dumps({"variant": variant}))
                with self.subTest(variant=variant), patch(
                        "qwen_audio_jev.hf.processing_jev.AutoTokenizer.from_pretrained", return_value=aligned_tokenizer()):
                    self.assertEqual(JevProcessor.from_pretrained(root).audio_downsample, rate)

    def test_processor_rejects_duplicate_keys_in_request_files(self):
        from qwen_audio_jev import JevProcessor
        from streaming_fixtures import aligned_tokenizer

        processor = JevProcessor(aligned_tokenizer(), __file__)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "request.json"
            (path.parent / "clip.wav").write_bytes(b"unused")
            for key, fields in (
                ("question", '"question":"First?", "question":"Second?", "criteria":["x","y"]'),
                ("music", '"question":"Which?", "criteria":{"music":"a","speech":"b","music":"c"}'),
            ):
                path.write_text('{"task":"choice","audio":"clip.wav",' + fields + '}', encoding="utf-8")
                with self.subTest(key=key), patch.object(processor, "_prepare_frontend",
                                                         side_effect=AssertionError("unexpected decoding")):
                    with self.assertRaisesRegex(ValueError, f"Duplicate JSON key '{key}'"):
                        processor(path)

    def test_bundled_frontend_does_not_shadow_funasr(self):
        import pickle
        import sys
        from types import ModuleType
        from qwen_audio_jev import JevProcessor
        from streaming_fixtures import aligned_tokenizer

        public = ModuleType("funasr")
        public.__file__ = __file__
        for installed in (None, public):
            with self.subTest(preloaded=installed is not None), patch.dict(sys.modules), patch.object(sys, "path", sys.path.copy()):
                if installed is None:
                    sys.modules.pop("funasr", None)
                else:
                    sys.modules["funasr"] = installed
                path = sys.path.copy()
                processor = JevProcessor(aligned_tokenizer(), __file__)
                processor._prepare_frontend()
                self.assertEqual(sys.path, path)
                self.assertIs(sys.modules.get("funasr"), installed)
                frontend = processor.frontend
                self.assertIs(type(pickle.loads(pickle.dumps(frontend))), type(frontend))

    def test_processor_accepts_explicit_offline_tokenizer_loading(self):
        from qwen_audio_jev.hf.processing_jev import JevProcessor
        from streaming_fixtures import aligned_tokenizer
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text("{}")
            (root / "mel_filters.npz").touch()
            with patch("qwen_audio_jev.hf.processing_jev.AutoTokenizer.from_pretrained",
                       return_value=aligned_tokenizer()) as load:
                processor = JevProcessor.from_pretrained(root, local_files_only=True)
                load.assert_called_once_with(root.resolve(), local_files_only=True)
            processor._prepare_frontend()
            self.assertIsNotNone(processor.frontend)

    @staticmethod
    def config(variant="base"):
        from qwen_audio_jev.hf import JevConfig
        return JevConfig(
            variant=variant,
            text_config={"vocab_size": 64, "hidden_size": 16, "num_hidden_layers": 4,
                         "intermediate_size": 32,
                         "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
                         "linear_key_head_dim": 4, "linear_value_head_dim": 4,
                         "linear_num_key_heads": 2, "linear_num_value_heads": 2,
                         "moe_intermediate_size": 8, "shared_expert_intermediate_size": 8,
                         "num_experts": 2, "num_experts_per_tok": 1,
                         "rope_parameters": {"rope_type": "default", "rope_theta": 10000,
                                             "partial_rotary_factor": 0.5}},
            audio_config={"input_size": 8, "encoder_dim": 16, "attention_heads": 2,
                          "num_blocks": 1, "kernel_size": 3, "adaptor_ffn_dim": 16,
                          "adaptor_attention_heads": 2, "adaptor_num_layers": int(variant == "base"),
                          "conv_dim": 12, "intermediate_size": 32, "kv_heads": 1, "head_dim": 8})

    @staticmethod
    def inputs():
        import torch
        return {"input_ids": torch.tensor([[1, 0, 0, 0, 0, 2, 3, 4]]), "speech": [torch.randn(32, 8)],
                "feature_beg": [1], "fake_token_len": [4], "decision_position": 7}

    def test_batch_worker_reuses_processor_and_loaded_model(self):
        import io
        import sys
        from contextlib import redirect_stdout
        from transformers.feature_extraction_utils import BatchFeature
        from qwen_audio_jev.hf import JevForAudioDecision, worker

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "tiny"
            JevForAudioDecision(self.config("tiny")).save_pretrained(checkpoint)
            audio = root / "audio.wav"
            audio.write_bytes(b"placeholder")
            model = JevModel(checkpoint, gpus=0, work_dir=root / "runs")
            runs = [Path(model.predict(task=kind, question_id="reused", audio=str(audio), question="Which?",
                                       criteria=criteria, mode="prepare-only")["run_dir"])
                    for kind, criteria in [("choice", ["A", "B"]), ("noul", None), ("score", ["low", "high"])]]
            instructions = "".join(json.dumps(str(run / "request.json")) + "\n" for run in runs)
            with patch.object(worker.JevProcessor, "from_pretrained") as processor, \
                    patch.object(worker, "load_inference_model", wraps=worker.load_inference_model) as load, \
                    patch.object(sys, "argv", ["worker", "--batch"]), \
                    patch.object(sys, "stdin", io.StringIO(instructions)), redirect_stdout(io.StringIO()):
                inputs = self.inputs()
                inputs["fake_token_len"] = [2]
                processor.return_value.return_value = BatchFeature(data=inputs)
                worker.main()
            processor.assert_called_once()
            load.assert_called_once()
            self.assertEqual([json.loads((run / "response.json").read_bytes())["answers"]["reused"]["type"]
                              for run in runs], ["choice", "noul", "score"])

    def test_cpu_worker_runs_tiny_and_reports_zero_gpu_allocation(self):
        import io
        import sys
        from contextlib import redirect_stdout
        from transformers.feature_extraction_utils import BatchFeature
        from qwen_audio_jev.hf import JevForAudioDecision, worker

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "tiny"
            JevForAudioDecision(self.config("tiny")).save_pretrained(checkpoint)
            audio = root / "test.wav"
            audio.write_bytes(b"placeholder")
            model = JevModel(checkpoint, gpus=0, work_dir=root / "runs")
            result = model.predict(task="choice", audio=str(audio), question="Which?",
                                   criteria=["A", "B"], mode="prepare-only")
            run = Path(result["run_dir"])
            log = io.StringIO()
            with patch.object(worker.JevProcessor, "from_pretrained") as processor, \
                    patch.object(sys, "argv", ["worker", "--bundle", str(run / "request.json")]), \
                    redirect_stdout(log):
                inputs = self.inputs()
                inputs["fake_token_len"] = [2]
                processor.return_value.return_value = BatchFeature(data=inputs)
                worker.main()
            answer = json.loads((run / "response.json").read_text())["answers"]["q1"]
            self.assertEqual(set(answer["probabilities"]), {"A", "B"})
            stats = json.loads(log.getvalue().splitlines()[-1])
            self.assertEqual(stats["gpu_count"], 0)
            self.assertEqual(stats["peak_allocated_gib"], 0)

    def test_complete_hf_model_roundtrip_preserves_all_head_logits(self):
        import torch
        from qwen_audio_jev.hf import JevForAudioDecision
        for variant, other in (("base", "tiny"), ("tiny", "base")):
            model = JevForAudioDecision(self.config(variant)).eval()
            inputs = self.inputs()
            if variant == "tiny":
                inputs["fake_token_len"] = [2]
            with torch.no_grad():
                before = model(**inputs)
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as directory:
                model.save_pretrained(directory)
                if variant == "base":
                    config_path = Path(directory) / "config.json"
                    legacy = json.loads(config_path.read_text())
                    legacy.pop("variant", None)
                    config_path.write_text(json.dumps(legacy))
                clone = JevForAudioDecision.from_pretrained(directory)
                self.assertEqual(clone.config.variant, variant)
                self.assertFalse(clone.training)
                self.assertFalse(any(p.requires_grad for p in clone.parameters()))
                with torch.no_grad():
                    after = clone(**inputs)
                for name in ("choice_logits", "noul_logits", "score_logits", "decision_state"):
                    torch.testing.assert_close(getattr(before, name), getattr(after, name), rtol=0, atol=0)
                public_variant = normalize_variant(variant)
                for requested in (variant, public_variant):
                    self.assertEqual(JevModel(directory, variant=requested).preflight()["variant"], public_variant)
                with self.assertRaisesRegex(ValueError, f"checkpoint is {public_variant}"):
                    JevModel(directory, variant=other).preflight()
                config_path = Path(directory) / "config.json"
                published = json.loads(config_path.read_text())
                published["variant"] = public_variant
                config_path.write_text(json.dumps(published))
                self.assertEqual(JevModel(directory, variant=public_variant).preflight()["variant"], public_variant)
                renamed = JevForAudioDecision.from_pretrained(directory)
                self.assertEqual(renamed.config.variant, variant)
                with torch.no_grad():
                    renamed_output = renamed(**inputs)
                for name in ("choice_logits", "noul_logits", "score_logits", "decision_state"):
                    torch.testing.assert_close(getattr(before, name), getattr(renamed_output, name), rtol=0, atol=0)
                # Release memory-mapped weights before the temporary directory is removed on NFS.
                del clone, renamed

    def test_decision_only_base_roundtrip_without_ar_output_head(self):
        import torch
        from qwen_audio_jev.hf import JevForAudioDecision
        config = self.config("base")
        self.assertFalse(hasattr(config, "ar_head_removed"))
        model = JevForAudioDecision(config).eval()
        self.assertFalse(hasattr(model.language_model, "lm_head"))
        self.assertNotIn("language_model.lm_head.weight", model.state_dict())
        with torch.inference_mode():
            inputs = self.inputs()
            before = model(**inputs)
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            clone = JevForAudioDecision.from_pretrained(directory)
            self.assertFalse(hasattr(clone.language_model, "lm_head"))
            with torch.inference_mode():
                after = clone(**inputs)
            for name in ("choice_logits", "noul_logits", "score_logits"):
                torch.testing.assert_close(getattr(before, name), getattr(after, name), rtol=0, atol=0)
            del clone

    def test_ar_output_weights_are_rejected_for_both_variants(self):
        import torch
        from safetensors.torch import load_file, save_file
        from qwen_audio_jev.hf import JevForAudioDecision
        for variant in ("base", "tiny"):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as directory:
                model = JevForAudioDecision(self.config(variant)).eval()
                self.assertFalse(any("lm_head" in name for name in model.state_dict()))
                model.save_pretrained(directory)
                path = Path(directory) / "model.safetensors"
                # load_file tensors keep the file's memory mapping alive; clone so
                # save_file can rewrite the same path on Windows (os error 1224).
                state = {k: v.clone() for k, v in load_file(path).items()}
                state["language_model.lm_head.weight"] = torch.zeros(64, 16)
                save_file(state, path, metadata={"format": "pt"})
                with self.assertRaisesRegex(ValueError, "without an AR output head"):
                    inspect_hf_checkpoint(directory)
                with self.assertRaisesRegex(ValueError, "Incomplete"):
                    JevForAudioDecision.from_pretrained(directory)

    def test_missing_head_weights_never_leave_random_parameters(self):
        from safetensors.torch import load_file, save_file
        from qwen_audio_jev.hf import JevForAudioDecision
        with tempfile.TemporaryDirectory() as directory:
            model = JevForAudioDecision(self.config()).eval()
            model.save_pretrained(directory)
            path = Path(directory) / "model.safetensors"
            # Clone for the same reason as in test_ar_output_weights_are_rejected_for_both_variants.
            state = {k: v.clone() for k, v in load_file(path).items()}
            del state["jev_decision_head.score.bias"]
            save_file(state, path, metadata={"format": "pt"})
            with self.assertRaisesRegex(ValueError, "decision heads"):
                inspect_hf_checkpoint(directory)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                JevForAudioDecision.from_pretrained(directory)

    def test_forward_rejects_gradients_targets_and_wrong_audio_spans(self):
        import torch
        from qwen_audio_jev.hf import JevForAudioDecision
        model = JevForAudioDecision(self.config()).eval()
        inputs = self.inputs()
        with self.assertRaisesRegex(RuntimeError, "disabled gradients"):
            model(**inputs)
        with torch.no_grad():
            with self.assertRaisesRegex(ValueError, "without target labels"):
                model(**inputs, labels=inputs["input_ids"])
            inputs["fake_token_len"] = [3]
            with self.assertRaisesRegex(ValueError, "embedding length"):
                model(**inputs)
            inputs["fake_token_len"] = [4]
            inputs["speech"] = [inputs["speech"][0].T]
            with self.assertRaisesRegex(ValueError, "frames, mel"):
                model(**inputs)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required")
    def test_real_wav_processor_returns_time_major_features_and_prefix_only(self):
        import numpy as np
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast
        from qwen_audio_jev.hf.processing_jev import JevProcessor

        backend = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
        tokenizer.add_special_tokens({"additional_special_tokens": ["<decide>", "<decide_streaming>"]})
        with tempfile.TemporaryDirectory() as directory:
            filters = Path(directory) / "mel_filters.npz"
            np.savez(filters, mel_128=np.ones((128, 201), dtype=np.float32))
            processor = JevProcessor(tokenizer, filters)
            tiny_processor = JevProcessor(tokenizer, filters, audio_downsample=16)
            path = Path(directory) / "test.wav"
            with wave.open(str(path), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(16000)
                stream.writeframes(b"\x00\x00" * 16000)
            request = {"task": "noul", "question": "Is audio_0 speech?", "audio": str(path)}
            inputs = processor(request)
            tiny_inputs = tiny_processor(request)
            total = int(inputs["input_ids"].shape[-1])
            audio = sum(inputs["fake_token_len"])
            processor.max_length = total
            self.assertEqual(processor(request)["decision_position"], total - 1)
            processor.max_length -= 1
            with self.assertRaisesRegex(
                ValueError,
                f"requires {total} tokens .*{audio} audio, {total - audio} non-audio.*"
                f"max_length is {total - 1}",
            ):
                processor(request)
            processor.max_length = total
            processor.decision_token_id = -1
            with self.assertRaisesRegex(ValueError, "one decision token at the end"):
                processor(request)
        self.assertEqual(inputs["speech"][0].shape[1], 128)
        self.assertNotEqual(inputs["speech"][0].shape[0], 128)
        self.assertEqual(inputs["input_ids"].shape[1], inputs["decision_position"] + 1)
        frames = inputs["speech"][0].shape[0]
        self.assertEqual(tiny_inputs["fake_token_len"], [(frames + 15) // 16])
        self.assertEqual(tiny_inputs["feature_beg"], inputs["feature_beg"])
        self.assertEqual(tiny_inputs["decision_position"], inputs["decision_position"] -
                         inputs["fake_token_len"][0] + tiny_inputs["fake_token_len"][0])

    def test_model_loader_rejects_automatic_multidevice_dispatch(self):
        from qwen_audio_jev.hf import JevForAudioDecision
        with self.assertRaisesRegex(ValueError, "one GPU"):
            JevForAudioDecision.from_pretrained("/missing", device_map="auto")
