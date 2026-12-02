"""Check the published Score example without requiring FunASR, CUDA or weights."""

import io
import json
import os
import re
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from qwen_audio_jev.protocol import bundle_for, normalize_request, response_for


ROOT = Path(__file__).resolve().parents[1]


class FunASRExampleTest(unittest.TestCase):
    def test_readme_score_request(self):
        for name in ("README.md", "README.zh-CN.md"):
            with self.subTest(name=name):
                section = (ROOT / name).read_text(encoding="utf-8").split(
                    '<a id="funasr-automodel"></a>', 1
                )[1]
                (program,) = re.findall(r"(?ms)^python - <<'PY'\n(.*?)^PY$", section)

                def generate(*, input, key, jev_base_dir):
                    request = normalize_request(input, base_dir=jev_base_dir)
                    self.assertEqual(request["audio"], [str(ROOT / "examples/audios/score.wav")])
                    self.assertTrue(Path(request["audio"][0]).is_file())
                    decision = response_for(bundle_for(request), [0.0, 0.25, 0.5, 0.25, 0.0])
                    return [{"key": key, "decision": decision}]

                sdk = Mock()
                sdk.AutoModel.return_value.generate.side_effect = generate
                out = io.StringIO()
                with patch.dict(sys.modules, funasr=sdk), patch.dict(
                    os.environ, JEV_SOURCE=str(ROOT), JEV_CHECKPOINT="/local/tiny"
                ), redirect_stdout(out):
                    exec(compile(program, name, "exec"), {})
                sdk.AutoModel.assert_called_once_with(
                    model="Qwen-Audio-Jev", jev_checkpoint="/local/tiny",
                    device="cuda:0", disable_update=True, disable_pbar=True,
                )
                row = json.loads(out.getvalue())
                self.assertEqual(row["key"], "quality-demo")
                answer = row["decision"]["answers"]["speech_quality"]
                self.assertEqual((answer["score"], answer["mapped_score"]), (2.0, 3.0))
