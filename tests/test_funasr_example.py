"""Check the published Score example without requiring FunASR, CUDA or weights."""

import base64
import io
import json
import os
import re
import runpy
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from qwen_audio_jev.protocol import bundle_for, normalize_request, response_for


ROOT = Path(__file__).resolve().parents[1]


class FunASRExampleTest(unittest.TestCase):
    def test_install_guides_allow_newer_funasr(self):
        for name in ("huggingface.md", "funasr-segment-attributes-zh.md"):
            with self.subTest(guide=name):
                text = (ROOT / "docs" / name).read_text(encoding="utf-8")
                commands = text.replace("\\\n", " ").splitlines()
                installs = [line for line in commands if "pip install" in line and "funasr" in line]
                self.assertTrue(installs)
                for line in installs:
                    self.assertNotRegex(line, r"(?i)\bfunasr\s*==")

    def test_default_install_examples_allow_compatible_packages(self):
        guides = [
            "docs/canton-bite.md", "docs/flide.md", "docs/funasr-segment-attributes-zh.md",
            "docs/huggingface.md", "docs/oida-audio-routing.md", "docs/speech-regions.md",
            "docs/tiny-mlx.md", "docs/tiny-onnx.md", "docs/vllm.md", "docs/voice-turns.md",
            "finetune/ms_swift/README.md",
        ]
        for name in guides:
            with self.subTest(guide=name):
                text = (ROOT / name).read_text(encoding="utf-8")
                commands = text.replace("\\\n", " ").splitlines()
                installs = [line for line in commands if "pip install" in line]
                self.assertTrue(installs)
                for line in installs:
                    self.assertNotIn("==", line)
                    self.assertNotIn("jev/Qwen-Audio-Jev/requirements/hf.txt", line)
                    self.assertNotIn("sdk-v0.4.1/", line)

    def test_calling_example_score_request(self):
        name = "examples/CALLING_EXAMPLES.md"
        section = (ROOT / name).read_text(encoding="utf-8").split(
            "### FunASR AutoModel\n", 1
        )[1].split("\n## ", 1)[0]
        (program,) = re.findall(r"(?ms)^```python\n(.*?)^```$", section)

        def generate(*, input, key, jev_base_dir):
            request = normalize_request(input, base_dir=jev_base_dir)
            self.assertEqual(request["audio"], [str(ROOT / "examples/audios/score.wav")])
            self.assertTrue(Path(request["audio"][0]).is_file())
            decision = response_for(bundle_for(request), [0.0, 0.25, 0.5, 0.25, 0.0])
            return [{"key": key, "decision": decision}]

        for device in ("cpu", "cuda:0"):
            with self.subTest(device=device):
                sdk = Mock()
                sdk.AutoModel.return_value.generate.side_effect = generate
                out = io.StringIO()
                with patch.dict(sys.modules, funasr=sdk), patch.dict(
                    os.environ, JEV_SOURCE=str(ROOT), JEV_CHECKPOINT="/local/tiny", JEV_DEVICE=device
                ), redirect_stdout(out):
                    exec(compile(program, name, "exec"), {})
                sdk.AutoModel.assert_called_once_with(
                    model="Qwen-Audio-Jev", jev_checkpoint="/local/tiny",
                    device=device, disable_update=True, disable_pbar=True,
                )
                row = json.loads(out.getvalue())
                self.assertEqual(row["key"], "quality-demo")
                answer = row["decision"]["answers"]["speech_quality"]
                self.assertEqual((answer["score"], answer["mapped_score"]), (2.0, 3.0))

    def test_upstream_vllm_wav_requests(self):
        client = runpy.run_path(str(ROOT / "examples/vllm_systemone.py"))
        for case in ("choice", "noul", "score"):
            with self.subTest(case=case):
                path = ROOT / "examples" / (case + ".json")
                original = json.loads(path.read_text(encoding="utf-8"))
                payload = client["payload_for"](path)
                self.assertEqual(set(payload), {"audio", "state", "questions"})
                self.assertEqual(payload["questions"], {original["question_id"]: {
                    "type": case, "instructions": original["question"], "criteria": original["criteria"],
                }})
                self.assertEqual(payload["state"]["audio"], [
                    {"id": f"audio_{i}", "role": role}
                    for i, role in enumerate(original["audio_roles"])
                ])
                self.assertEqual(len(payload["audio"]), len(original["audio"]))
                for url, name in zip(payload["audio"], original["audio"]):
                    scheme, encoded = url.split(",", 1)
                    self.assertEqual(scheme, "data:audio/wav;base64")
                    self.assertEqual(base64.b64decode(encoded, validate=True), (path.parent / name).read_bytes())
        with self.assertRaisesRegex(ValueError, "complete recordings"):
            client["payload_for"](ROOT / "examples/streaming_vad.json")

    def test_upstream_client_defaults_to_bundled_clip(self):
        response = io.BytesIO(
            b'HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n'
            b'{"answers":{"instrument_family":{"choice":"bass"}}}'
        )
        proxy = {"http_proxy": "http://127.0.0.1:8888", "no_proxy": "", "NO_PROXY": ""}
        with patch.dict(os.environ, proxy), patch.object(sys, "argv", ["vllm_systemone.py"]), \
                patch.object(sys, "path", sys.path.copy()), patch("socket.create_connection") as connect, \
                redirect_stdout(io.StringIO()) as out:
            connect.return_value.makefile.return_value = response
            runpy.run_path(str(ROOT / "examples/vllm_systemone.py"), run_name="__main__")
        self.assertEqual(connect.call_args.args[0], ("127.0.0.1", 8000))
        sent = b"".join(call.args[0] for call in connect.return_value.sendall.call_args_list)
        headers, body = sent.split(b"\r\n\r\n", 1)
        self.assertTrue(headers.startswith(b"POST /v1/systemone HTTP/1.1\r\n"))
        self.assertEqual(list(json.loads(body)["questions"]), ["instrument_family"])
        self.assertEqual(json.loads(out.getvalue())["instrument_family"]["choice"], "bass")

    def test_upstream_client_rejects_redirects(self):
        response = io.BytesIO(
            b"HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:8888/other\r\nContent-Length: 0\r\n\r\n"
        )
        args = ["vllm_systemone.py", "--port", "8123"]
        with patch.object(sys, "argv", args), patch.object(sys, "path", sys.path.copy()), \
                patch("socket.create_connection") as connect:
            connect.return_value.makefile.return_value = response
            with self.assertRaisesRegex(SystemExit, "127.0.0.1:8123/v1/systemone.*302"):
                runpy.run_path(str(ROOT / "examples/vllm_systemone.py"), run_name="__main__")
        connect.assert_called_once()
        self.assertEqual(connect.call_args.args[0], ("127.0.0.1", 8123))
