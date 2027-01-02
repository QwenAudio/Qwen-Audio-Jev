"""Choice metrics on fixed and per-question label sets."""

from pathlib import Path
import tempfile
import unittest
import wave
from unittest.mock import patch

from benchmark.metrics import evaluate
from qwen_audio_jev.protocol import bundle_for, normalize_request, response_for, stream_response_for


def score(cases, **options):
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
        return evaluate(rows, predictions, choice_calibration=True, **options)


class ChoiceMetricsTest(unittest.TestCase):
    def test_macro_includes_unused_labels_and_accepts_reordered_criteria(self):
        result = score([(['a', 'b', 'c'], 'a', 'a'), (['c', 'b', 'a'], 'b', 'a')])
        self.assertAlmostEqual(result['macro_f1'], (2 / 3) / 3)
        self.assertEqual(result['macro_f1_classes'], ['a', 'b', 'c'])
        self.assertEqual(result['gold_class_counts'], {'a': 1, 'b': 1})

    def test_breakdown_preserves_aggregate_metrics_and_counts_ordered_errors(self):
        labels = ['a', 'b', 'c', 'd']
        cases = [(labels, 'a', 'a'), (labels[::-1], 'a', 'b'), (labels, 'a', 'b'),
                 (labels, 'b', 'a'), (labels, 'b', 'c')]
        plain = score(cases)
        report = score(cases, choice_breakdown=True)
        details = report.pop('choice_breakdown')
        self.assertEqual(report, plain)
        self.assertEqual(details['confusions'], [
            {'target': 'a', 'predicted': 'b', 'count': 2},
            {'target': 'b', 'predicted': 'a', 'count': 1},
            {'target': 'b', 'predicted': 'c', 'count': 1},
        ])
        per_class = details['per_class']
        self.assertEqual(per_class['a'], {'support': 3, 'predicted': 2, 'correct': 1,
                                         'precision': .5, 'recall': 1/3, 'f1': .4})
        self.assertEqual(per_class['c']['precision'], 0)
        self.assertIsNone(per_class['c']['recall'])
        self.assertIsNone(per_class['d']['precision'])
        self.assertEqual(per_class['d']['f1'], 0)
        self.assertEqual(sum(c['f1'] for c in per_class.values()) / 4, report['macro_f1'])

    def test_equal_accuracy_can_hide_a_fix_and_a_regression(self):
        cases = [(['a', 'b'], 'a', 'a'), (['x', 'y'], 'y', 'x')]
        baseline = []
        for index, (labels, _, _) in enumerate(cases):
            question = {'criteria': labels, 'type': 'choice'}
            bundle = {'question_id': 'q', 'request': {'questions': {'q': question}}}
            baseline.append(dict(id=str(index), response=response_for(bundle, [0., 1.])))
        plain = score(cases)
        result = score(cases, choice_baseline=reversed(baseline))
        comparison = result.pop('choice_comparison')
        self.assertEqual(result, plain)
        self.assertEqual(comparison['accuracy_delta'], 0)
        self.assertEqual(comparison['baseline_accuracy'], .5)
        self.assertEqual((comparison['fixed'], comparison['regressed']), (1, 1))
        self.assertEqual(comparison['changes'], [
            dict(id='0', outcome='fixed', target='a', baseline='b', current='a'),
            dict(id='1', outcome='regressed', target='y', baseline='y', current='x'),
        ])
        for incomplete in [baseline[:1], [baseline[0]] * 2]:
            with self.assertRaisesRegex(ValueError, 'IDs'):
                score(cases, choice_baseline=incomplete)

    def test_streaming_breakdown_skips_unsupervised_decisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'stream.wav'
            with wave.open(str(path), 'wb') as wav:
                wav.setparams((1, 2, 16000, 0, 'NONE', ''))
                wav.writeframes(b'\0\0' * 5120)
            request = normalize_request(dict(task='choice', question='Which command?',
                                             criteria={'stop': None, 'go': None},
                                             audio=[str(path)], streaming=True))
            row = dict(id='turn', request=request, target=[-100, 'go'], supervision_mask=[0, 1])
            response = stream_response_for(bundle_for(request), [[0, 1], [1, 0]], 5120)
            previous = stream_response_for(bundle_for(request), [[1, 0], [0, 1]], 5120)
            result = evaluate([row], [dict(id='turn', response=response)], choice_breakdown=True,
                              choice_baseline=[dict(id='turn', response=previous)])
        self.assertEqual(result['choice_comparison']['changes'], [
            dict(id='turn', step_index=1, outcome='regressed', target='go', baseline='go', current='stop')
        ])
        details = result['choice_breakdown']
        self.assertEqual(result['decisions'], 1)
        self.assertEqual(details['per_class']['go']['predicted'], 0)
        self.assertEqual(details['confusions'], [{'target': 'go', 'predicted': 'stop', 'count': 1}])

    def test_breakdown_requires_shared_labels(self):
        with self.assertRaisesRegex(ValueError, 'fixed'):
            score([(['a', 'b'], 'a', 'b'), (['b', 'd'], 'd', 'd')], choice_breakdown=True)

    def test_per_question_choices_keep_counts_and_calibration_without_macro(self):
        result = score([(['a', 'b'], 'a', 'b'), (['b', 'd'], 'd', 'd')])
        self.assertIsNone(result['macro_f1'])
        self.assertEqual(result['macro_f1_classes'], ['a', 'b', 'd'])
        self.assertEqual(result['gold_class_counts'], {'a': 1, 'd': 1})
        self.assertEqual(result['accuracy'], .5)
        self.assertEqual(result['choice_calibration']['top_label_ece'], .5)
