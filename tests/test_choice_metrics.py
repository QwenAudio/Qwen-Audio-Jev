"""Choice metrics on fixed and per-question label sets."""

import unittest
from unittest.mock import patch

from benchmark.metrics import evaluate
from qwen_audio_jev.protocol import response_for


def score(cases):
    # Keep the actual response construction and validation, without loading audio.
    def bundle(request):
        question = {'criteria': request['criteria'], 'type': 'choice'}
        return {'question_id': 'q', 'request': {'questions': {'q': question}}}

    rows, predictions = [], []
    for i, (labels, target, guess) in enumerate(cases):
        request = {'task': 'choice', 'criteria': labels, 'question_id': 'q'}
        rows.append({'id': str(i), 'request': request, 'target': target})
        probabilities = [float(label == guess) for label in labels]
        response = response_for(bundle(request), probabilities)
        predictions.append({'id': str(i), 'response': response})
    with patch('qwen_audio_jev.protocol.bundle_for', bundle):
        return evaluate(rows, predictions, choice_calibration=True)


class ChoiceMetricsTest(unittest.TestCase):
    def test_macro_includes_unused_labels_and_accepts_reordered_criteria(self):
        result = score([(['a', 'b', 'c'], 'a', 'a'), (['c', 'b', 'a'], 'b', 'a')])
        self.assertAlmostEqual(result['macro_f1'], (2 / 3) / 3)
        self.assertEqual(result['macro_f1_classes'], ['a', 'b', 'c'])
        self.assertEqual(result['gold_class_counts'], {'a': 1, 'b': 1})

    def test_per_question_choices_keep_counts_and_calibration_without_macro(self):
        result = score([(['a', 'b'], 'a', 'b'), (['b', 'd'], 'd', 'd')])
        self.assertIsNone(result['macro_f1'])
        self.assertEqual(result['macro_f1_classes'], ['a', 'b', 'd'])
        self.assertEqual(result['gold_class_counts'], {'a': 1, 'd': 1})
        self.assertEqual(result['accuracy'], .5)
        self.assertEqual(result['choice_calibration']['top_label_ece'], .5)
