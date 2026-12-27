import json
from pathlib import Path
import tempfile
import unittest
import wave

from qwen_audio_jev.protocol import (answer_for, bundle_for, criteria_for, make_request,
                                     normalize_request, response_for, validate_response)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        audio = Path(directory.name) / "audio.wav"
        audio.write_bytes(b"placeholder")
        self.audio = str(audio)

        comparison = Path(directory.name) / "comparison.wav"
        comparison.write_bytes(b"placeholder")
        self.comparison = str(comparison)

    def test_choice_preserves_named_option_order(self):
        result = answer_for("choice", {"B": "bird", "A": "dog"}, [0.75, 0.25])
        self.assertEqual(result["choice"], "B")
        self.assertEqual(list(result["probabilities"]), ["B", "A"])

    def test_ordered_choice_records_survive_sorted_object_keys(self):
        options = {"speech": "Clear human speech", "music": None}
        records = [{"name": name, "description": desc} for name, desc in options.items()]
        for streaming in (False, True):
            request = {"task": "choice", "question": "What is audible?", "audio": self.audio,
                       "question_id": "sound", "streaming": streaming}
            canonical = normalize_request({**request, "criteria": options})
            wire = json.dumps({**request, "criteria": records}, sort_keys=True)
            received = normalize_request(json.loads(wire))
            self.assertEqual(list(received["criteria"].items()), list(options.items()))
            self.assertEqual(bundle_for(received)["example"]["messages"],
                             bundle_for(canonical)["example"]["messages"])
            self.assertEqual(response_for(bundle_for(received), [.7, .3])["answers"]["sound"]["choice"],
                             "speech")

    def test_ordered_choice_records_reject_ambiguous_or_invalid_entries(self):
        good = {"name": "bird", "description": None}
        invalid = [good, "dog", {"name": "dog"}, {"description": "an animal"},
                   {"name": "dog", "description": "an animal", "id": 2},
                   {"name": [], "description": None}, {"name": "  ", "description": None},
                   {"name": "dog", "description": False}, {"name": "dog", "description": " "}]
        for entry in invalid:
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                criteria_for("choice", [good, entry])

    def test_null_descriptions_preserved(self):
        criteria = {"bass": None, "brass": None}
        bundle = make_request("choice", "Which instrument?", criteria, [self.audio])
        self.assertEqual(bundle["request"]["questions"]["q1"]["criteria"], criteria)
        self.assertEqual(response_for(bundle, [0, 1])["answers"]["q1"]["choice"], "brass")

    def test_score_is_expected_index_not_argmax_or_normalized(self):
        result = answer_for("score", ["bad", "okay", "good", "great", "best"], [0, 0, .25, .75, 0])
        self.assertEqual(result["score"], 2.75)
        self.assertEqual(result["legend"]["4"], "best")

    def test_score_maps_the_distribution_to_linear_and_uneven_scales(self):
        result = answer_for("score", ["bad", "okay", "good", "great", "best"],
                            [0, 0, .25, .75, 0], score_values=[1, 2, 3, 4, 5])
        self.assertEqual(result["score"], 2.75)
        self.assertEqual(result["mapped_score"], 3.75)
        result = answer_for("score", ["low", "medium", "high"], [.2, .3, .5],
                            score_values=[-2, 0, 10])
        self.assertAlmostEqual(result["mapped_score"], 4.6)
        self.assertEqual(result["score_mapping"]["values"], {"0": -2, "1": 0, "2": 10})

    def test_score_mapping_is_not_inferred_from_label_numbers(self):
        result = answer_for("score", ["Level (1)", "Level (5)"], [.5, .5])
        self.assertEqual(result["score"], .5)
        self.assertNotIn("mapped_score", result)
        self.assertNotIn("score_mapping", result)

    def test_invalid_score_scales_fail_during_request_validation(self):
        base = {"task": "score", "question": "Quality?", "criteria": ["low", "high"],
                "audio": self.audio}
        for values in (None, "[1,2]", [1], [1, 2, 3], [True, 2], [1, "2"],
                       [1, float("inf")], [1, float("nan")], [2, 1], [1, 1], [1, 10**1000]):
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, "score_values"):
                normalize_request({**base, "score_values": values})
        with self.assertRaisesRegex(ValueError, "Score"):
            normalize_request({**base, "task": "choice", "score_values": [1, 2]})

    def test_score_mapping_changes_only_output_and_is_validated(self):
        base = {"task": "score", "question": "Quality?", "criteria": ["low", "medium", "high"],
                "audio": self.audio}
        unmapped = bundle_for(normalize_request(base))
        mapped = bundle_for(normalize_request({**base, "score_values": [-2, 0, 10]}))
        self.assertEqual(mapped["request"], unmapped["request"])
        self.assertEqual(mapped["example"], unmapped["example"])
        response = response_for(mapped, [.2, .3, .5])
        self.assertEqual(validate_response(mapped, response), response)
        for field, value in (("mapped_score", 1.3), ("score_mapping", {})):
            incorrect = json.loads(json.dumps(response))
            incorrect["answers"]["q1"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_response(mapped, incorrect)

    def test_boolean_score_fields_do_not_match_zero_or_one(self):
        request = normalize_request({"task": "score", "question": "Quality?", "audio": self.audio,
                                     "criteria": ["low", "high"], "score_values": [0, 1]})
        bundle = bundle_for(request)
        for level in (0, 1):
            response = response_for(bundle, [1 - level, level])
            self.assertEqual(validate_response(bundle, response), response)
            for field in ("score", "mapped_score", "score_mapping"):
                invalid = json.loads(json.dumps(response))
                answer = invalid["answers"]["q1"]
                if field == "score_mapping":
                    answer[field]["values"][str(level)] = bool(level)
                else:
                    answer[field] = bool(level)
                with self.subTest(level=level, field=field), self.assertRaises(ValueError):
                    validate_response(bundle, invalid)

    def test_noul_is_probability_not_boolean(self):
        self.assertEqual(answer_for("noul", [0, 1], .73), {"type": "noul", "noul": .73})
        with self.assertRaises(ValueError):
            answer_for("noul", [0, 1], True)

    def test_noul_endpoint_meaning_and_audio_roles_preserved(self):
        criteria = {"true": "Same speaker", "false": "Different speakers"}
        bundle = make_request("noul", "Same speaker?", criteria,
                              [self.audio, self.comparison],
                              "verification", ["reference", "comparison"])
        self.assertEqual(bundle["request"]["questions"]["verification"]["criteria"], criteria)
        self.assertEqual([item["role"] for item in bundle["request"]["state"]["audio"]],
                         ["reference", "comparison"])

    def test_invalid_probability_vectors_rejected(self):
        for probabilities in ([.4, .4], [float("nan"), .5], [-.1, 1.1], [1]):
            with self.subTest(probabilities=probabilities), self.assertRaises(ValueError):
                answer_for("choice", {"A": "a", "B": "b"}, probabilities)
        for probability in (float("nan"), float("inf"), -1, 2):
            with self.subTest(probability=probability), self.assertRaises(ValueError):
                answer_for("noul", [0, 1], probability)

    def test_bad_criteria_rejected(self):
        for task, value in [("choice", ["A", "A"]), ("choice", ["A"]),
                            ("choice", {"A": "", "B": "b"}),
                            ("score", ["same", "same"]), ("score", list(map(str, range(11)))),
                            ("noul", [False, True]), ("noul", [1, 5])]:
            with self.subTest(task=task, value=value), self.assertRaises(ValueError):
                criteria_for(task, value)

    def test_separate_attachment_markers(self):
        bundle = make_request("choice", "Compare audio_0 and audio_1", ["same", "different"],
                              [self.audio, self.comparison])
        audios = bundle["request"]["state"]["audio"]
        self.assertEqual([item["id"] for item in audios], ["audio_0", "audio_1"])
        self.assertTrue(all("content" not in audio for audio in audios))
        self.assertEqual(bundle["example"]["messages"][1]["content"],
                         "<|audio_start|><|FUNAUDIO:0|><|audio_end|>"
                         "<|audio_start|><|FUNAUDIO:1|><|audio_end|><decide>")
        result = response_for(bundle, [.2, .8])
        self.assertEqual(set(result), {"model", "answers"})
        self.assertNotIn("checkpoint", json.dumps(result))

    def test_full_wav_duration_is_measured(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audio.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(16000)
                wav.writeframes(b"\0\0" * 1600)
            bundle = make_request("noul", "Speech?", [0, 1], [str(path)])
            audio = bundle["example"]["messages"][1]["audios"]["0"]
            self.assertEqual(audio["start"], 0)
            self.assertEqual(audio["duration"], .1)

    def test_protocol_validation_does_not_claim_decode_success(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "not_really_audio.wav"
            path.write_bytes(b"not an audio codec validation")
            bundle = make_request("noul", "Speech?", [0, 1], [str(path)])
            self.assertEqual(bundle["example"]["messages"][1]["audios"]["0"]["duration"], -1)

    def test_invalid_attachments_rejected(self):
        for audios in ([], [self.audio] * 3, ["/does/not/exist.wav"]):
            with self.subTest(audios=audios), self.assertRaises(ValueError):
                make_request("noul", "Speech?", [0, 1], audios)

    def test_local_request_uses_unlabeled_carrier(self):
        bundle = make_request("noul", "Speech?", [0, 1], [self.audio])
        self.assertEqual(list(bundle["request"]["questions"]["q1"]["criteria"]), ["true", "false"])
        self.assertEqual(bundle["example"]["extra"]["gold_status"], "UNLABELED")

    def test_audio_uris_are_rejected(self):
        for uri in ("https://example.org/audio.wav", "https://example.invalid/other.wav"):
            with self.subTest(uri=uri), self.assertRaisesRegex(ValueError, "local file path"):
                normalize_request({"task": "noul", "question": "Speech?", "audio": uri})

    def test_relative_paths_use_request_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "sample.wav").write_bytes(b"placeholder")
            request = normalize_request({"task": "noul", "question": "Speech?", "audio": "sample.wav"}, root)
            self.assertEqual(request["audio"], [str((root / "sample.wav").resolve())])
            self.assertEqual(request["criteria"], [0, 1])
            self.assertEqual(request["audio_roles"], ["input"])

    def test_aliases_and_conflicting_aliases(self):
        request = normalize_request({"type": "choice", "instructions": "Which?", "range": ["a", "b"],
                                     "audio": self.audio})
        self.assertEqual(request["task"], "choice")
        self.assertEqual(request["criteria"], {"a": "a", "b": "b"})
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            normalize_request({"task": "choice", "type": "score", "question": "Which?",
                               "criteria": ["a", "b"], "audio": self.audio})

    def test_choice_aliases_compare_candidate_sequence_and_descriptions(self):
        options = {"speech": "Spoken words", "music": None}
        records = [{"name": k, "description": v} for k, v in options.items()]
        base = {"task": "choice", "question": "Which?", "audio": self.audio}
        for primary, alias in ((options, records), (records, options), (options, options)):
            with self.subTest(primary=primary, alias=alias):
                normalized = normalize_request({**base, "criteria": primary, "range": alias})
                self.assertEqual(list(normalized["criteria"].items()), list(options.items()))
        for alias in (dict(reversed(list(options.items()))), list(reversed(records)),
                      {"speech": None, "music": None}):
            with self.subTest(alias=alias), self.assertRaisesRegex(ValueError, "Conflicting"):
                normalize_request({**base, "criteria": options, "range": alias})

    def test_noul_alias_object_key_order_remains_irrelevant(self):
        criteria = {"true": "Speech", "false": "Silence"}
        result = normalize_request({"task": "noul", "question": "Speech?", "audio": self.audio,
                                    "criteria": criteria, "range": dict(reversed(list(criteria.items())))})
        self.assertEqual(result["criteria"], criteria)

    def test_unknown_fields_and_empty_roles_rejected(self):
        base = {"task": "noul", "question": "Speech?", "audio": self.audio}
        for extra in ({"criterias": [0, 1]}, {"audio_roles": []}, {"question_id": ""}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                normalize_request({**base, **extra})

    def test_backend_response_validated(self):
        request = normalize_request({"task": "choice", "question": "Which?",
                                     "criteria": ["a", "b"], "audio": self.audio})
        bundle = bundle_for(request)
        correct = response_for(bundle, [.3, .7])
        self.assertEqual(validate_response(bundle, correct), correct)
        incorrect = json.loads(json.dumps(correct))
        incorrect["answers"]["q1"]["choice"] = "a"
        with self.assertRaises(ValueError):
            validate_response(bundle, incorrect)
        incorrect = {"model": "qwen-audio-jev", "answers": {"wrong": {"type": "choice"}}}
        with self.assertRaises(ValueError):
            validate_response(bundle, incorrect)

    def test_backend_response_identifies_checkpoint_variant(self):
        request = normalize_request({"task": "noul", "question": "Speech?",
                                     "audio": self.audio})
        bundle = bundle_for(request)
        self.assertEqual(response_for(bundle, .7)["model"], "qwen-audio-jev")
        names = {"base": "qwen-audio-3.1-jev", "tiny": "qwen-audio-3.1-jev-tiny"}
        for variant, other in (("base", "tiny"), ("tiny", "base")):
            with self.subTest(variant=variant):
                bundle["checkpoint"] = {"variant": variant}
                result = response_for(bundle, .7)
                self.assertEqual(result["model"], names[variant])
                self.assertEqual(validate_response(bundle, result), result)
                bundle["checkpoint"] = {"variant": names[variant]}
                self.assertEqual(response_for(bundle, .7), result)
                with self.assertRaisesRegex(ValueError, "unexpected model"):
                    validate_response(bundle, {**result, "model": names[other]})


if __name__ == "__main__":
    unittest.main()
