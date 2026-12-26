"""Exact ID matching with the benchmark's JSONL prediction reader."""

import json
import tempfile
import unittest
import wave
from pathlib import Path

from benchmark.evaluate import read_predictions
from benchmark.metrics import evaluate
from qwen_audio_jev.protocol import bundle_for, response_for


class PredictionIDsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        audio = Path(temp.name) / 'input.wav'
        with wave.open(str(audio), 'wb') as stream:
            stream.setparams((1, 2, 16000, 0, 'NONE', ''))
            stream.writeframes(bytes(320))
        request = {
            'task': 'choice', 'criteria': ['a', 'b'], 'question_id': 'q',
            'question': 'Which sound?', 'audio': [str(audio)], 'audio_roles': ['input'],
        }
        self.rows = [
            {'id': name, 'request': request, 'target': target}
            for name, target in [('first', 'a'), ('second', 'b')]
        ]
        bundle = bundle_for(request)
        self.predictions = [
            {'id': 'second', 'response': response_for(bundle, [0.0, 1.0])},
            {'id': 'first', 'response': response_for(bundle, [1.0, 0.0])},
        ]

    def test_read_predictions_can_feed_evaluate_directly(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'predictions.jsonl'
            path.write_text(''.join(json.dumps(p) + '\n' for p in self.predictions), encoding='utf-8')
            result = evaluate(self.rows, read_predictions(path))
        self.assertEqual(result['accuracy'], 1.0)
        self.assertEqual(result['decisions'], 2)

    def test_duplicate_ids_on_either_side_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            evaluate(self.rows + self.rows[:1], self.predictions)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            evaluate(self.rows, iter(self.predictions + self.predictions[:1]))
