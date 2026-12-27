from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
import wave
from unittest.mock import patch

from qwen_audio_jev.cli import load_batch, load_request, main
from qwen_audio_jev.hf_runner import JevModel


class BatchTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        audio = Path(directory.name) / "audio.wav"
        audio.write_bytes(b"placeholder")
        self.audio = str(audio)

    def request(self, qid):
        return {"task": "noul", "question": "Speech?", "audio": self.audio, "question_id": qid}

    def invoke(self, arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(arguments)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_utf8_bom_only_at_start_of_request_files(self):
        root = Path(self.audio).parent
        request = dict(self.request("问1"), question="是 speech，还是音\ufeff乐？", audio="audio.wav")
        text = json.dumps(request, ensure_ascii=False)
        single = root / "request.json"
        batch = root / "requests.jsonl"
        single.write_bytes(text.encode("utf-8-sig"))
        batch.write_bytes(("\r\n" + text + "\r\n").encode("utf-8-sig"))

        normalized = load_request(single)
        self.assertEqual(normalized["question"], request["question"])
        self.assertEqual(normalized["audio"], [str(Path(self.audio).resolve())])
        self.assertEqual(load_batch(batch), [(2, normalized)])

        # A repeated signature is not a file prefix. Retain the original line on failure.
        batch.write_bytes((text + "\r\n\ufeff" + text).encode("utf-8-sig"))
        with self.assertRaisesRegex(ValueError, "line 2"):
            load_batch(batch)

    def test_duplicate_json_members_fail_before_output(self):
        root = Path(self.audio).parent
        criteria = '{"piano":"first","voice":null,"piano":"second"}'
        # Write the JSON directly: a Python dict cannot represent the duplicate.
        row = '{"task":"choice","question":"Which?","audio":' + json.dumps(self.audio) + ',"criteria":' + criteria + '}'
        single = root / "request.json"
        single.write_text(row, encoding="utf-8")
        batch = root / "requests.jsonl"
        batch.write_text(json.dumps(self.request("valid")) + "\n\n" + row, encoding="utf-8")
        cases = [
            (["--input", str(single)], str(single.resolve())),
            (["--batch", str(batch)], "line 3"),
            (["--task", "choice", "--question", "Which?", "--audio", self.audio,
              "--criteria", criteria], None),
        ]
        for i, (args, context) in enumerate(cases):
            with self.subTest(source=args[0]):
                output = root / f"result-{i}.json"
                code, stdout, stderr = self.invoke(args + ["--validate-only", "--output", str(output)])
                self.assertEqual(code, 2)
                self.assertEqual(stdout, "")
                self.assertIn("Duplicate JSON key 'piano'", stderr)
                if context:
                    self.assertIn(context, stderr)
                self.assertFalse(output.exists())

    def test_multilingual_json_on_legacy_and_utf8_output_streams(self):
        request = dict(self.request("language"), task="choice", criteria=["日本語", "français"])
        root = Path(self.audio).parent
        request_file = root / "request.json"
        request_file.write_text(json.dumps(request, ensure_ascii=False), encoding="utf-8")
        for encoding in ("ascii", "cp1252", "utf-8"):
            for batch in (False, True):
                with self.subTest(encoding=encoding, batch=batch):
                    output = root / f"結果-{encoding}-{batch}.json"
                    args = ["--batch" if batch else "--input", str(request_file),
                            "--validate-only", "--output", str(output)]
                    buffer = io.BytesIO()
                    with io.TextIOWrapper(buffer, encoding=encoding, write_through=True) as stream:
                        with redirect_stdout(stream), redirect_stderr(io.StringIO()):
                            self.assertEqual(main(args), 0)
                        raw = buffer.getvalue()
                    displayed = json.loads(raw.decode("utf-8"))
                    saved = json.loads(output.read_bytes())
                    if batch:
                        self.assertEqual(displayed["output"], str(output.resolve()))
                        saved = saved["response"]
                    else:
                        self.assertEqual(displayed, saved)
                    self.assertEqual(list(saved["criteria"]), ["日本語", "français"])
                    self.assertIn("日本語".encode(), output.read_bytes())
                    self.assertEqual(any(b > 127 for b in raw), encoding == "utf-8")

    def test_read_worker_response_uses_its_utf8_encoding(self):
        from subprocess import CompletedProcess
        from qwen_audio_jev.hf_runner import atomic_json
        from qwen_audio_jev.protocol import response_for

        request = dict(self.request("language"), task="choice", criteria=["日本語", "英語"])
        model = JevModel(work_dir=Path(self.audio).parent / "runs", gpus=0)
        def fake_worker(command, **kwargs):
            folder = Path(kwargs["cwd"])
            bundle = json.loads((folder / "request.json").read_bytes())
            atomic_json(folder / "response.json", response_for(bundle, [0.8, 0.2]))
            return CompletedProcess(command, 0)

        # Reproduce the system locale independently of the machine running this test.
        read_text = Path.read_text
        def read_with_legacy_default(file, encoding=None, **kwargs):
            return read_text(file, encoding=encoding or "ascii", **kwargs)

        inspected = {"variant": "qwen-audio-3.1-jev-tiny"}
        with patch.object(model, "preflight", return_value=inspected), \
                patch("qwen_audio_jev.hf_runner.subprocess.run", side_effect=fake_worker), \
                patch.object(Path, "read_text", read_with_legacy_default):
            self.assertEqual(model.infer(request)["answers"]["language"]["choice"], "日本語")

    def test_bundled_examples_use_task_specific_wav_files(self):
        examples = Path(__file__).resolve().parents[1] / "examples"
        batch = [request for _, request in load_batch(examples / "batch.jsonl")]
        self.assertEqual([request["task"] for request in batch], ["choice", "noul", "score"])
        audio_paths = set()
        for request in batch:
            with self.subTest(task=request["task"]):
                self.assertEqual(request, load_request(examples / (request["task"] + ".json")))
                self.assertEqual(len(request["audio"]), 2 if request["task"] == "noul" else 1)
                for filename in request["audio"]:
                    self.assertNotIn(filename, audio_paths)
                    audio_paths.add(filename)
                    with wave.open(filename) as wav:
                        self.assertEqual((wav.getnchannels(), wav.getsampwidth()), (1, 2))
                        self.assertEqual(wav.getframerate(), 48_000 if request["task"] == "score" else 16_000)
                        self.assertGreater(wav.getnframes(), 0)

    def test_validate_batch_preserves_ids_and_physical_line_numbers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch = root / "requests.jsonl"
            batch.write_text(json.dumps(self.request("first")) + "\n\n" + json.dumps(self.request("second")) + "\n")
            output = root / "nested" / "results.jsonl"
            code, stdout, stderr = self.invoke(["--batch", str(batch), "--output", str(output), "--validate-only"])
            self.assertEqual(code, 0, stderr)
            records = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual([record["line"] for record in records], [1, 3])
            self.assertEqual([record["question_id"] for record in records], ["first", "second"])
            self.assertEqual(json.loads(stdout)["requests"], 2)

    def test_python_batch_validates_before_loading_and_resolves_relative_files(self):
        model = JevModel(gpus=0)
        with patch.object(model, "preflight", return_value={"variant": "tiny"}) as inspect:
            self.assertEqual(model.infer_batch([]), [])
            with self.assertRaisesRegex(ValueError, "sequence"):
                model.infer_batch(self.request("single"))
            with self.assertRaises(ValueError):
                model.infer_batch([self.request("first"), {**self.request("bad"), "task": "invalid"}])
            inspect.assert_not_called()
            request = {**self.request("relative"), "audio": ["audio.wav"]}
            with patch.object(model, "_batch_responses", return_value=iter([{"ok": 1}])) as run:
                self.assertEqual(model.infer_batch([request], base_dir=Path(self.audio).parent), [{"ok": 1}])
            self.assertEqual(run.call_args.args[0][0]["audio"], [str(Path(self.audio).resolve())])
            inspect.assert_called_once()

    def test_all_input_records_validated_before_output_or_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch, output = root / "requests.jsonl", root / "output.jsonl"
            invalid = {**self.request("invalid"), "task": "not-a-task"}
            batch.write_text(json.dumps(self.request("first")) + "\n" + json.dumps(invalid))
            with patch("qwen_audio_jev.cli.JevModel.run_request") as worker:
                code, stdout, stderr = self.invoke(["--batch", str(batch), "--output", str(output), "--validate-only"])
            self.assertEqual(code, 2)
            self.assertIn("line 2", stderr)
            self.assertIn("invalid", stderr)
            self.assertFalse(output.exists())
            worker.assert_not_called()

    def test_json_parse_error_does_not_reuse_previous_id(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch = root / "requests.jsonl"
            batch.write_text(json.dumps(self.request("first")) + "\n{" )
            with self.assertRaisesRegex(ValueError, "line 2.*question_id='\\?'"):
                load_batch(batch)

    def test_batch_requires_output(self):
        code, stdout, stderr = self.invoke(["--batch", "anything.jsonl", "--validate-only"])
        self.assertEqual(code, 2)
        self.assertIn("requires --output", stderr)

    def test_empty_batch_rejected_without_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch, output = root / "requests.jsonl", root / "output.jsonl"
            batch.write_text("\n\n")
            code, stdout, stderr = self.invoke(["--batch", str(batch), "--output", str(output), "--validate-only"])
            self.assertEqual(code, 2)
            self.assertIn("no requests", stderr)
            self.assertFalse(output.exists())

    def test_batch_relative_audio_paths_resolve_against_jsonl(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "audio.wav").write_bytes(b"placeholder")
            batch = root / "requests.jsonl"
            batch.write_text(json.dumps({**self.request("relative"), "audio": ["audio.wav"]}))
            requests = load_batch(batch)
            self.assertEqual(requests[0][1]["audio"], [str((root / "audio.wav").resolve())])

    def test_runtime_failure_reports_line_and_preserves_completed_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch, output = root / "requests.jsonl", root / "output.jsonl"
            batch.write_text("\n".join(json.dumps(self.request(qid)) for qid in ["first", "second"]))
            def responses():
                yield {"ok": 1}
                raise RuntimeError("worker failed")

            with patch("qwen_audio_jev.cli.JevModel.preflight"), patch(
                    "qwen_audio_jev.cli.JevModel._batch_responses", return_value=responses()):
                code, stdout, stderr = self.invoke(["--batch", str(batch), "--output", str(output)])
            self.assertEqual(code, 2)
            self.assertIn("line 2", stderr)
            self.assertIn("second", stderr)
            records = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["question_id"], "first")

    def test_existing_batch_output_preserved_without_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch, output = root / "requests.jsonl", root / "output.jsonl"
            batch.write_text(json.dumps(self.request("first")))
            output.write_text("keep me\n")
            with patch("qwen_audio_jev.cli.JevModel.run_request") as worker:
                code, stdout, stderr = self.invoke(["--batch", str(batch), "--output", str(output), "--validate-only"])
            self.assertEqual(code, 2)
            self.assertEqual(output.read_text(), "keep me\n")
            worker.assert_not_called()


if __name__ == "__main__":
    unittest.main()
