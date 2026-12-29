"""Input encoding consistency for labelled examples and saved predictions."""
import json
from pathlib import Path
import tempfile
import unittest

from benchmark.evaluate import read_predictions
from qwen_audio_jev.data import load_examples


class EvalJsonlTest(unittest.TestCase):
    def test_optional_signature_only_at_file_start(self):
        root = Path(__file__).resolve().parents[1]
        example = load_examples(root / "examples/tasks/language/samples.jsonl")[0]
        example["id"] = "a\ufeffb\u2028c"
        prediction = {"id": example["id"], "response": {}}

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.jsonl"
            for reader, record in [(load_examples, example), (read_predictions, prediction)]:
                with self.subTest(reader=reader.__name__):
                    line = json.dumps(record, ensure_ascii=False)
                    path.write_bytes(("\r\n" + line + "\r\n").encode("utf-8-sig"))
                    self.assertEqual(list(reader(path))[0]["id"], record["id"])

                    path.write_bytes((line + "\r\n\ufeff" + line).encode("utf-8-sig"))
                    with self.assertRaisesRegex(ValueError, r"data\.jsonl:2:"):
                        list(reader(path))
