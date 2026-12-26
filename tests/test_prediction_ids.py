"""Exact ID matching with the benchmark's JSONL prediction reader."""

import json
import tempfile
import unittest
import wave
from pathlib import Path

from benchmark.evaluate import read_predictions
from benchmark.metrics import evaluate
from benchmark.rank_livetalk import rank_livetalk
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

    def test_livetalk_ranking_accepts_the_prediction_reader(self):
        request = dict(self.rows[0]['request'], task='score', question='Rate the audio.',
                       criteria=['bad', 'poor', 'fair', 'good', 'excellent'],
                       score_values=[1, 2, 3, 4, 5])
        bundle = bundle_for(request)
        rows, predictions = [], []
        for i in range(58 * 4):
            name = f'c{i // 4}_m{i % 4}'
            rows.append({'id': name, 'request': request, 'target': i % 5})
            probabilities = [float(j == i % 5) for j in range(5)]
            predictions.append({'id': name, 'response': response_for(bundle, probabilities)})

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'predictions.jsonl'
            path.write_text(''.join(json.dumps(p) + '\n' for p in reversed(predictions)), encoding='utf-8')
            records, report = rank_livetalk(rows, read_predictions(path))

        self.assertEqual(len(records), 232)
        self.assertEqual(report['conditions'], 58)
        self.assertEqual(report['mae_mos'], 0.0)
        self.assertEqual([row['tiny_mos'] for row in records], sorted(row['human_mos'] for row in records))

    def test_duplicate_ids_on_either_side_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            evaluate(self.rows + self.rows[:1], self.predictions)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            evaluate(self.rows, iter(self.predictions + self.predictions[:1]))
