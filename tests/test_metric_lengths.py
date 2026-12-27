"""Direct callers must get an error before a partial batch is scored."""
import unittest

from benchmark.metrics import binary_metrics, choice_reliability, correlation, vote_fraction_metrics


class MetricLengthTests(unittest.TestCase):
    def test_binary_and_correlation_require_paired_inputs(self):
        for metric in (binary_metrics, correlation):
            for left, right in (([0, 1], [0.2]), ([1], [0.2, 0.8])):
                with self.subTest(metric=metric.__name__, length=len(left)):
                    with self.assertRaises(ValueError):
                        metric(left, right)

    def test_choice_checks_each_column(self):
        columns = [['a', 'b'], ['a', 'a'], [{'a': 0.8, 'b': 0.2}] * 2]
        for index in range(3):
            with self.subTest(index=index):
                partial = columns.copy()
                partial[index] = partial[index][:1]
                with self.assertRaises(ValueError):
                    choice_reliability(*partial)

    def test_vote_fraction_uses_all_evaluation_rows(self):
        request = {'task': 'noul', 'question': 'Speech?', 'question_id': 'vad',
                   'criteria': [], 'audio_roles': ['clip']}
        rows = [dict(id=str(i), request=request, target=0.25) for i in range(3)]
        rows[2]['split'] = 'train'
        complete = vote_fraction_metrics(rows[:2], [0.25, 0.75], rows[2:])
        self.assertEqual(complete['vote_fraction_mse'], 0.125)
        with self.assertRaises(ValueError):
            vote_fraction_metrics(rows[:2], [0.25], rows[2:])

    def test_matching_inputs_are_unchanged(self):
        self.assertEqual(binary_metrics([0, 1], [0.2, 0.8])['accuracy'], 1)
        self.assertEqual(correlation([1, 2], [2, 1]), -1)
        self.assertIsNone(correlation([1, 1], [2, 1]))
