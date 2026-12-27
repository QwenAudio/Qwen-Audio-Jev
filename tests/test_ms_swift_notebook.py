"""Check the portable CPU notebook without downloading a model or starting training."""
import base64
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile


BOOK = Path(__file__).resolve().parents[1] / "finetune/ms_swift/quickstart.ipynb"
CELLS = {c["id"]: "".join(c["source"]) for c in json.loads(BOOK.read_text(encoding="utf-8"))["cells"]}


class QuickstartTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        examples = self.root / "finetune/ms_swift/examples"
        examples.mkdir(parents=True)
        self.request = dict(task="choice", question="Which word?", criteria=dict(up=None, down=None, go=None))
        row = dict(request=dict(self.request, audio=["sample.wav"]), target="down")
        (examples / "validation.jsonl").write_text(json.dumps(row))
        env = dict(JEV_SWIFT_REPO=str(self.root), JEV_SWIFT_PYTHON=sys.executable, JEV_SWIFT_TINY=str(self.root))
        self.scope, self.display = {}, Mock()
        self.display.HTML.side_effect = str
        modules = patch.dict(sys.modules, {"IPython.display": self.display})
        modules.start()
        self.addCleanup(modules.stop)
        with patch.dict(os.environ, env), patch.object(Path, "cwd", return_value=self.root), \
                patch("shutil.which", return_value="ffmpeg"), patch("subprocess.run") as command:
            self.cell("setup")
            self.cell("sample")
            command.assert_not_called()
        self.scope["run"] = self.run_example

    def cell(self, name):
        with redirect_stdout(io.StringIO()) as stream:
            exec(CELLS[name], self.scope)
        return stream.getvalue()

    def run_example(self, *args, **kwargs):
        if args[0] == "-m":
            self.assertEqual(args[1], "qwen_audio_jev")
            self.assertEqual(args[args.index("--checkpoint") + 1], self.root)
            self.assertEqual(args[args.index("--decision-head") + 1], self.scope["head"])
            self.assertEqual(args[args.index("--gpus") + 1], "0")
            return subprocess.CompletedProcess(args, 0, stdout='{"answers":{"q1":{"choice":"down"}}}')
        self.assertEqual(args[0].name, "train_cpu.py")
        self.assertIn("--portable", args)
        output = args[args.index("--output") + 1]
        self.assertFalse(output.exists())
        folder = output / "heads/choice"
        folder.mkdir(parents=True)
        (folder / "decision-head.json").write_text('{"weights": "custom.safetensors"}')
        (folder / "custom.safetensors").write_bytes(b"choice weights")
        history = [dict(step=1, eval_loss=0.1), dict(step=2, eval_loss=0.04)]
        summary = dict(global_step=2, log_history=history + history[-1:])
        (output / "logging.jsonl").write_text("{}\n" + json.dumps(summary) + "\n")

    def test_link_contains_only_the_choice_head_and_ordered_question(self):
        self.assertEqual(self.cell("train").count("validation loss"), 2)
        self.assertIn("Choice: down", self.cell("export"))
        link = self.display.display.call_args.args[0]
        encoded = re.search(r'href="data:application/zip;base64,([^"]+)"', link).group(1)
        data = base64.b64decode(encoded, validate=True)
        self.assertEqual(data, self.scope["bundle"].read_bytes())
        with ZipFile(io.BytesIO(data)) as archive:
            self.assertCountEqual(archive.namelist(), ["decision-head.json", "custom.safetensors", "request.json"])
            self.assertEqual(archive.read("custom.safetensors"), b"choice weights")
            request = json.loads(archive.read("request.json"))
            self.assertEqual(request, dict(self.request, question_id="q1"))
            self.assertEqual(list(request["criteria"]), ["up", "down", "go"])

    def test_failed_rerun_cannot_export_the_previous_run(self):
        self.cell("train")
        self.cell("export")
        previous = self.scope["bundle"]
        self.scope["run"] = Mock(side_effect=subprocess.CalledProcessError(1, "train"))
        with self.assertRaises(subprocess.CalledProcessError):
            self.cell("train")
        with self.assertRaises(RuntimeError):
            self.cell("export")
        self.assertIsNone(self.scope["bundle"])
        self.assertTrue(previous.exists())
        self.scope["run"] = self.run_example
        self.cell("train")
        self.cell("export")
        self.assertNotEqual(previous, self.scope["bundle"])

    def test_linux_venv_torch_libraries_precede_the_host_only_in_the_child(self):
        runtime = self.root / "runtime"
        lib = runtime / "lib/python3.12/site-packages/torch/lib"
        lib.mkdir(parents=True)
        inherited = "/opt/ffmpeg/lib:/opt/gpu/torch/lib"
        env = dict(JEV_SWIFT_REPO=str(self.root), JEV_SWIFT_PYTHON=str(runtime / "bin/python"),
                   LD_LIBRARY_PATH=inherited)
        with patch.dict(os.environ, env), patch.object(sys, "platform", "linux"), \
                patch.object(Path, "cwd", return_value=self.root), patch("shutil.which", return_value="ffmpeg"):
            self.cell("setup")
            self.assertEqual(self.scope["env"]["LD_LIBRARY_PATH"], str(lib) + ":" + inherited)
            self.assertEqual(os.environ["LD_LIBRARY_PATH"], inherited)
            del os.environ["LD_LIBRARY_PATH"]
            self.cell("setup")
            self.assertEqual(self.scope["env"]["LD_LIBRARY_PATH"], str(lib))
            self.assertNotIn("LD_LIBRARY_PATH", os.environ)
