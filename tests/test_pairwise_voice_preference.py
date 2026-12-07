import json
from pathlib import Path
import tempfile
import unittest

from examples.pairwise_voice_preference import make_trials, score_pair, read_pairs, summarize


class PairwiseVoicePreferenceTest(unittest.TestCase):
    def scores(self, pairs):
        trials = make_trials("a.wav", "b.wav", "Which voice sounds more natural?")
        responses = []
        for trial, (p0, p1) in zip(trials, pairs, strict=True):
            values = {"audio_0": p0, "audio_1": p1}
            request = trial["request"]
            probs = {name: values[name] for name in request["criteria"]}
            answer = {"type": "choice", "probabilities": probs, "choice": max(probs, key=probs.get)}
            responses.append({"model": "qwen-audio-3.1-jev", "answers": {"voice_preference": answer}})
        return score_pair("pair-1", trials, responses)

    def test_only_the_two_orders_change(self):
        trials = make_trials("a.wav", "b.wav", "Which voice sounds more natural?")
        rows = [t["request"] for t in trials]
        self.assertEqual([r["audio"] for r in rows], [["a.wav", "b.wav"]] * 2 + [["b.wav", "a.wav"]] * 2)
        self.assertEqual([list(r["criteria"]) for r in rows], [["audio_0", "audio_1"], ["audio_1", "audio_0"]] * 2)
        for r in rows:
            self.assertEqual(r["criteria"], {"audio_0": "The first recording.", "audio_1": "The second recording."})
            self.assertEqual(r["question_id"], "voice_preference")
            self.assertEqual(r["audio_roles"], ["input", "input"])
            self.assertEqual(r["question"], "Which voice sounds more natural?")

    def test_maps_back_to_file_before_averaging(self):
        row = self.scores([(.75, .25), (.875, .125), (.25, .75), (.125, .875)])
        self.assertEqual([t["p_a"] for t in row["trials"]], [.75, .875, .75, .875])
        self.assertEqual(row["mean_p_a"], .8125)
        self.assertTrue(row["unanimous"])
        self.assertEqual(row["mean_winner"], "A")
        self.assertEqual(summarize([row])["audio_swap_flips"], 0)

    def test_detects_slot_preference_and_handles_exact_ties(self):
        row = self.scores([(.125, .875)] * 4)
        self.assertEqual(row["mean_p_a"], .5)
        self.assertEqual(row["mean_winner"], "tie")
        self.assertFalse(row["unanimous"])
        totals = summarize([row])
        self.assertEqual((totals["audio_swap_flips"], totals["criteria_swap_flips"]), (2, 0))
        self.assertEqual(totals["comparisons_per_factor"], 2)
        tied = self.scores([(.5, .5)] * 4)
        totals = summarize([tied])
        self.assertEqual((totals["audio_swap_tied"], totals["criteria_swap_tied"]), (2, 2))
        self.assertEqual(totals["slot_ties"], 4)

    def test_criteria_swap_flips_physical_winner_within_each_audio_order(self):
        row = self.scores([(.875, .125), (.125, .875), (.125, .875), (.875, .125)])
        totals = summarize([row])
        self.assertEqual((totals["audio_swap_flips"], totals["criteria_swap_flips"]), (0, 2))
        self.assertEqual(totals["second_slot_wins"], 2)

    def test_second_slot_by_criteria_order_counts_slots_not_physical_voices(self):
        row = self.scores([(.75, .25), (.25, .75), (.5, .5), (.125, .875)])
        totals = summarize([row])
        self.assertEqual((totals["trials"], totals["second_slot_wins"], totals["slot_ties"]), (4, 2, 1))
        self.assertEqual(totals["second_slot_by_criteria_order"], {
            "01": {"trials": 2, "second_slot_wins": 0, "slot_ties": 1},
            "10": {"trials": 2, "second_slot_wins": 2, "slot_ties": 0},
        })

    def test_manifest_resolves_paths_and_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            f = root / "pairs.jsonl"
            line = json.dumps({"id": "p", "audio": ["a.wav", "b.wav"]}) + "\n"
            f.write_text(line)
            self.assertEqual(read_pairs(f), [("p", str(root/"a.wav"), str(root/"b.wav"))])
            f.write_text(line * 2)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_pairs(f)


if __name__ == "__main__":
    unittest.main()
