import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from qwen_audio_jev import JevVLLMModel
from qwen_audio_jev.protocol import bundle_for, normalize_request, validate_response, validate_stream_response
from qwen_audio_jev.variants import JEV, JEV_TINY


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def request(name):
    return json.loads((EXAMPLES / (name + ".json")).read_text())


class VLLMRunnerTests(unittest.TestCase):
    def test_protocol_only_needs_no_model_dependencies(self):
        script = ("from qwen_audio_jev.cli import main; import sys; "
                  "assert main(['--backend','vllm','--validate-only','--input',sys.argv[1]]) == 0; "
                  "assert 'torch' not in sys.modules and 'vllm' not in sys.modules")
        result = subprocess.run([sys.executable, "-c", script, str(EXAMPLES / "choice.json")],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["status"], "VALIDATED")

    def test_invalid_batch_and_base_stream_before_engine(self):
        model = JevVLLMModel()
        self.assertEqual(model.infer_batch([]), [])
        with self.assertRaisesRegex(ValueError, "sequence of request"):
            model.infer_batch(request("choice"))
        with self.assertRaisesRegex(ValueError, "missing or empty"):
            model.infer_batch([request("choice"), {**request("noul"), "audio": "missing.wav",
                                                    "audio_roles": ["input"]}], base_dir=EXAMPLES)
        with patch("qwen_audio_jev.vllm_runner.inspect_hf_checkpoint", return_value={"variant": JEV}):
            with self.assertRaisesRegex(ValueError, "Streaming requires"):
                model.infer(request("streaming_vad"), base_dir=EXAMPLES)

    def test_live_session_selects_tiny_native_and_delegates_to_loaded_engine(self):
        with self.assertRaisesRegex(ValueError, "native"):
            JevVLLMModel().streaming_session(task="noul", question="Speech?")
        model = JevVLLMModel(jev_precision="native")
        model._engine = Mock()
        question = dict(task="noul", question="Speech?", question_id="vad")
        with patch("qwen_audio_jev.vllm_runner.inspect_hf_checkpoint", return_value={"variant": JEV_TINY}):
            session = model.streaming_session(**question)
        self.assertIs(session, model._engine.streaming_session.return_value)
        model._engine.streaming_session.assert_called_once_with(**question)
        model._checkpoint_info = {"variant": JEV}
        with self.assertRaisesRegex(ValueError, "Streaming requires"):
            model.streaming_session(**question)

    def test_cli_batch_writes_ordered_results_from_one_call(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from qwen_audio_jev.cli import main

        with tempfile.TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            output = Path(directory) / "result.jsonl"
            results = [{"result": k} for k in ("first", "second", "third")]
            with patch.object(JevVLLMModel, "infer_batch", return_value=results) as encode:
                self.assertEqual(main(["--backend", "vllm", "--batch", str(EXAMPLES / "batch.jsonl"),
                                       "--output", str(output)]), 0)
            requests, = encode.call_args.args
            records = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(encode.call_count, 1)
            self.assertEqual([r["line"] for r in records], [1, 2, 3])
            self.assertEqual([r["question_id"] for r in records], [r["question_id"] for r in requests])
            self.assertEqual([r["response"] for r in records], results)

    def test_cli_forwards_engine_memory_and_precision(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from qwen_audio_jev.cli import main

        with patch("qwen_audio_jev.cli.JevVLLMModel") as runner, redirect_stdout(StringIO()):
            runner.return_value.checkpoint = "/local/jev"
            runner.return_value.infer.return_value = {"answers": {}}
            rc = main(["--backend", "vllm", "--gpu-memory-utilization", "0.88", "--vllm-precision", "native",
                       "--input", str(EXAMPLES / "choice.json")])
        self.assertEqual(rc, 0)
        runner.assert_called_once_with(None, variant=None, seq_length=2048, gpu_memory_utilization=0.88,
                                       jev_precision="native")

    def test_batch_and_single_call_share_the_funasr_engine(self):
        import types

        info = {"variant": JEV_TINY, "path": "/local/jev"}
        backend_module = types.ModuleType("funasr.auto.auto_model_vllm")
        engine = Mock()
        engine.generate.side_effect = [
            [{"key": "first", "decision": {"id": 1}}, {"key": "next", "decision": {"id": 2}}],
            [{"key": "last", "decision": {"id": 3}}],
        ]
        backend_module.AutoModelVLLM = Mock(return_value=engine)
        with patch("qwen_audio_jev.vllm_runner.inspect_hf_checkpoint", return_value=info), \
             patch.dict(sys.modules, {backend_module.__name__: backend_module}):
            model = JevVLLMModel(info["path"], seq_length=4096)
            requests = [request("noul"), request("choice")]
            self.assertEqual(model.infer_batch(requests, base_dir=EXAMPLES), [{"id": 1}, {"id": 2}])
            self.assertEqual(model.infer(requests[0], base_dir=EXAMPLES), {"id": 3})
        backend_module.AutoModelVLLM.assert_called_once_with(model="/local/jev", max_model_len=4096)
        batch = engine.generate.call_args_list[0].kwargs["inputs"]
        self.assertEqual([req["task"] for req in batch], ["noul", "choice"])
        self.assertTrue(all(Path(path).is_absolute() for req in batch for path in req["audio"]))

    @unittest.skipUnless(os.environ.get("JEV_TEST_VLLM_CHECKPOINT"), "requires a GPU and released Jev weights")
    def test_real_checkpoint_batch(self):
        checkpoint = os.environ["JEV_TEST_VLLM_CHECKPOINT"]
        config = json.loads((Path(checkpoint) / "config.json").read_text())
        cases = ["choice", "noul", "score"]
        if config["variant"] == "tiny":
            cases.append("streaming_vad")
        reqs = [request(name) for name in cases]
        model = JevVLLMModel(checkpoint, max_num_seqs=2)
        results = model.infer_batch(reqs, base_dir=EXAMPLES)
        for req, result in zip(reqs, results, strict=True):
            bundle = bundle_for(normalize_request(req, EXAMPLES))
            bundle["checkpoint"] = config
            (validate_stream_response if req.get("streaming") else validate_response)(bundle, result)


if __name__ == "__main__":
    unittest.main()
