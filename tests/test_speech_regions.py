"""Run the speech-region exporter without installing model dependencies."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "examples/speech_regions.py"


class SpeechRegions(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.audio = self.folder / "personal name.wav"
        self.vad = self.folder / "vad.json"
        self.out = self.folder / "output"

    def invoke(self, *options, ok=True):
        args = [] if "--demo" in options else ["--audio", self.audio, "--results", self.vad]
        result = subprocess.run(
            [sys.executable, "-S", SCRIPT, "--output", self.out, *args, *options],
            cwd=self.folder, env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
            capture_output=True, text=True, timeout=12,
        )
        if not ok:
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn("Traceback", result.stderr)
            return result.stderr
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads((self.out / "regions.json").read_text(encoding="utf-8"))
        self.assertEqual(json.loads(result.stdout)["regions"], len(data["regions"]))
        return data

    def fixture(self, scores, samples=None, channels=1):
        count = samples if samples is not None else len(scores) * 2560
        with wave.open(str(self.audio), "wb") as wav:
            wav.setparams((channels, 2, 16000, 0, "NONE", "NONE"))
            wav.writeframes(bytes(2 * channels * count))
        steps = []
        for i, score in enumerate(scores, 1):
            end = min(count, 2560 * i)
            answer = {"type": "noul", "noul": score}
            step = {"step": i, "end_sample": end, "time_seconds": end / 16000,
                    "response": {"model": "qwen-audio-3.1-jev-tiny", "answers": {"vad": answer}}}
            if end < i * 2560:
                step["padded_samples"] = 2560 * i - end
            steps.append(step)
        data = {"sample_rate": 16000, "chunk_samples": 2560, "streaming": True,
                "audio_samples": count, "padded_samples": 2560 * len(steps) - count, "steps": steps}
        self.vad.write_text(json.dumps(data))
        return data

    def test_demo_replays_two_regions_on_the_original_clock(self):
        data = self.invoke("--demo")
        self.assertEqual(data["whisper_clip_timestamps"], "0.80,4.80,6.08,9.51")
        self.assertEqual(data["audio_samples"], 152160)
        self.assertEqual(data["regions"], [{"start_sample": 12800, "end_sample": 76800},
                                           {"start_sample": 97280, "end_sample": 152160}])
        with wave.open(str(self.out / "demo.wav"), "rb") as wav:
            pcm = wav.readframes(wav.getnframes())
        self.assertEqual(hashlib.sha256(pcm).hexdigest(),
                         "45675e8f2497a2528f5cb1a335103650c7cbb46a7924997d553628768a58937a")
        self.assertIn("demo.wav", (self.out / "listen.html").read_text(encoding="utf-8"))

    def test_partial_end_never_seeks_into_padding_or_a_missing_mel_frame(self):
        self.fixture([0, 0.5, 1], 5631)
        data = self.invoke("--pad-ms", "0")
        self.assertEqual(data["regions"], [{"start_sample": 2560, "end_sample": 5631}])
        self.assertEqual(data["whisper_clip_timestamps"], "0.16,0.35")
        self.assertEqual((self.out / "labels.txt").read_text().splitlines(),
                         ["0.1600000\t0.3519375\tSpeech 1"])

    def test_padding_merges_touching_but_not_separated_ranges(self):
        self.fixture([1, 0, 0, 1, 0, 0, 0, 1])
        data = self.invoke()
        self.assertEqual(data["whisper_clip_timestamps"], "0.00,0.80,0.96,1.28")
        self.assertEqual(len(data["regions"]), 2)

    def test_rounding_for_whisper_cannot_make_overlapping_ranges(self):
        self.fixture([0, .9, 0, .7, 0])
        data = self.invoke("--pad-ms", "79", "--threshold", "0.7")
        self.assertEqual(data["whisper_clip_timestamps"], "0.08,0.72")
        self.assertEqual(data["regions"], [{"start_sample": 1296, "end_sample": 6384},
                                           {"start_sample": 6416, "end_sample": 11504}])

    def test_empty_selection_never_requests_whole_file_or_copies_user_audio(self):
        self.fixture([0.1, 0.6])
        data = self.invoke("--threshold", "0.75")
        self.assertEqual(data["regions"], [])
        self.assertIsNone(data["whisper_clip_timestamps"])
        self.assertEqual((self.out / "labels.txt").read_bytes(), b"")
        self.assertEqual({p.name for p in self.out.iterdir()}, {"labels.txt", "regions.json", "listen.html"})
        page = (self.out / "listen.html").read_text(encoding="utf-8")
        self.assertNotIn("personal name", page)
        self.assertNotIn("base64,", page)
        self.assertNotIn("https://", page)

    def test_subframe_tail_is_labelled_without_empty_whisper_pair(self):
        self.fixture([0, 1], 2561)
        data = self.invoke("--pad-ms", "0")
        self.assertEqual(data["regions"], [{"start_sample": 2560, "end_sample": 2561}])
        self.assertIsNone(data["whisper_clip_timestamps"])

    def test_invalid_settings_fail_before_output(self):
        self.fixture([1])
        for args in [("--threshold", "nan"), ("--threshold", "1.01"), ("--threshold", "-1"),
                     ("--pad-ms", "-1"), ("--pad-ms", "1.1"), ("--demo",)]:
            with self.subTest(args=args):
                if args == ("--demo",):
                    args += ("--results", self.vad)
                self.invoke(*args, ok=False)
                self.assertFalse(self.out.exists())

    def test_bad_or_mismatched_results_fail_before_output(self):
        for key, val in [("step", 2), ("end_sample", 2600), ("time_seconds", .2),
                         ("padded_samples", 10), ("response", {}), ("response", None)]:
            with self.subTest(key=key):
                data = self.fixture([0.6, 1])
                data["steps"][0][key] = val
                self.vad.write_text(json.dumps(data))
                self.invoke(ok=False)
                self.assertFalse(self.out.exists())
        for value in [None, -0.01, 1.1, True, float("nan"), "0.2"]:
            with self.subTest(value=value):
                self.fixture([value])
                self.invoke(ok=False)
                self.assertFalse(self.out.exists())
        self.fixture([1])
        self.vad.write_text(self.vad.read_text().replace('"vad"', '"quality"'))
        self.invoke(ok=False)
        self.assertFalse(self.out.exists())

    def test_duplicate_field_and_missing_steps_are_rejected(self):
        data = self.fixture([0, 1])
        self.vad.write_text('{"streaming":false,' + json.dumps(data)[1:])
        self.invoke(ok=False)
        data["steps"].pop()
        self.vad.write_text(json.dumps(data))
        self.invoke(ok=False)
        self.assertFalse(self.out.exists())

    def test_wrong_length_stereo_and_truncation_are_rejected(self):
        original = self.fixture([1])
        self.fixture([0, 1])
        self.vad.write_text(json.dumps(original))
        self.invoke(ok=False)
        self.fixture([1], channels=2)
        self.invoke(ok=False)
        self.fixture([1])
        self.audio.write_bytes(self.audio.read_bytes()[:-2])
        self.invoke(ok=False)
        self.assertFalse(self.out.exists())

    def test_output_must_be_new(self):
        self.fixture([1])
        self.out.mkdir()
        path = self.out / "regions.json"
        path.write_text("original")
        self.invoke(ok=False)
        self.assertEqual(path.read_text(), "original")
        self.assertEqual(list(self.out.iterdir()), [path])

    def captions(self, text, suffix=".srt"):
        path = self.folder / ("private captions" + suffix)
        path.write_text(text, encoding="utf-8")
        return path

    def test_missing_second_reading_is_a_single_gap_with_context(self):
        data = self.invoke("--demo", "--captions", SCRIPT.with_name("speech_regions_partial.srt"))
        self.assertEqual(data["whisper_clip_timestamps"], "6.08,9.51")
        self.assertEqual(data["caption_check"], {
            "format": "srt", "cues_used": 1, "min_gap_ms": 480,
            "gaps": [{"start_sample": 99840, "end_sample": 152160}]})
        self.assertIn("00:00:06.240 --> 00:00:09.510", (self.out / "gaps.vtt").read_text())
        self.assertEqual((self.out / "labels.txt").read_text(), "6.0800000\t9.5100000\tReview 1\n")

    def test_covering_both_readings_gives_no_retranscription(self):
        path = self.captions("WEBVTT\n\n00:00.000 --> 00:05.000\nA\n\n00:06.000 --> 00:09.510\nB", ".vtt")
        data = self.invoke("--demo", "--captions", path)
        self.assertEqual(data["caption_check"]["gaps"], [])
        self.assertEqual(data["regions"], [])
        self.assertIsNone(data["whisper_clip_timestamps"])
        self.assertEqual((self.out / "gaps.vtt").read_text().strip(), "WEBVTT")

    def test_all_json_formats_share_the_same_original_clock(self):
        self.fixture([1] * 10)
        for fmt, key, timing in [
                ("whisper", "segments", {"start": 0.48, "end": 1.12}),
                ("whisper_cpp", "transcription", {"offsets": {"from": 480, "to": 1120}}),
                ("transformers", "chunks", {"timestamp": [0.48, 1.12]}),
                ("funasr", "sentence_info", {"start": 480, "end": 1120})]:
            with self.subTest(fmt=fmt):
                self.out = self.folder / fmt
                obj = {key: [dict(timing, text="PRIVATE</script>", spk="SECRET")]}
                path = self.captions(json.dumps([obj] if fmt == "funasr" else obj), ".json")
                data = self.invoke("--captions", path, "--pad-ms", "0")
                self.assertEqual(data["caption_check"]["format"], fmt)
                self.assertEqual(data["whisper_clip_timestamps"], "0.00,0.48,1.12,1.60")
                for f in self.out.iterdir():
                    for value in ("PRIVATE", "SECRET", "private captions", str(self.folder)):
                        self.assertNotIn(value, f.read_text(encoding="utf-8"))

    def test_unsorted_overlapping_cues_cover_only_their_union(self):
        self.fixture([1] * 10)
        cues = [{"start": a, "end": b, "text": "X"} for a, b in
                [(1400, 1600), (300, 700), (200, 500), (700, 790), (400, 450)]]
        path = self.captions(json.dumps({"sentence_info": cues}), ".json")
        data = self.invoke("--captions", path, "--min-gap-ms", "200", "--pad-ms", "0")
        self.assertEqual(data["whisper_clip_timestamps"], "0.00,0.20,0.79,1.40")

    def test_one_cue_can_cross_multiple_speech_runs(self):
        self.fixture([1, 0, 1, 0, 1, 0, 1])
        path = self.captions("1\n00:00:00,100 --> 00:00:00,700\nTest\n")
        data = self.invoke("--captions", path, "--min-gap-ms", "50", "--pad-ms", "0")
        self.assertEqual(data["whisper_clip_timestamps"], "0.00,0.10,0.70,0.80,0.96,1.12")

    def test_filter_before_padding_and_do_not_merge_over_silence(self):
        self.fixture([1, 1, 0, 1, 1, 0, 1, 1, 1])
        path = self.captions("", ".srt")
        data = self.invoke("--captions", path)
        self.assertEqual(data["caption_check"]["cues_used"], 0)
        self.assertEqual(data["whisper_clip_timestamps"], "0.80,1.44")

    def test_gap_track_preserves_separate_hits_when_context_overlaps(self):
        self.fixture([1] * 8)
        path = self.captions("1\n00:00:00,520 --> 00:00:00,750\nOK")
        data = self.invoke("--captions", path)
        self.assertEqual(len(data["caption_check"]["gaps"]), 2)
        self.assertEqual((self.out / "gaps.vtt").read_text().count("-->"), 2)
        self.assertEqual(data["whisper_clip_timestamps"], "0.00,1.28")

    def test_no_text_and_empty_cues_do_not_cover_speech(self):
        self.fixture([1] * 4, samples=8009)
        path = self.captions('{"segments":[{"start":0,"end":0.49,"text":"   "},'
                             '{"start":0.2,"end":0.2,"text":"x"}]}', ".json")
        data = self.invoke("--captions", path)
        self.assertEqual(data["caption_check"]["cues_used"], 0)
        self.assertEqual(data["caption_check"]["gaps"], [{"start_sample": 0, "end_sample": 8009}])
        self.assertIn("00:00:00.501", (self.out / "gaps.vtt").read_text())
        self.assertEqual(data["whisper_clip_timestamps"], "0.00,0.50")

    def test_invalid_caption_timeline_or_option_is_rejected_before_export(self):
        self.fixture([1] * 5)
        path = self.captions("1\n00:00:00,000 --> 00:00:00,801\nOutside")
        self.assertIn("within this WAV", self.invoke("--captions", path, ok=False))
        for value in ("0", "-50"):
            self.assertIn("--min-gap-ms", self.invoke("--captions", path, "--min-gap-ms", value, ok=False))
        self.assertIn("--captions", self.invoke("--min-gap-ms", "100", ok=False))
        self.assertFalse(self.out.exists())

    def test_batched_ranges_use_seconds_on_the_original_clock(self):
        report = self.invoke("--demo")
        self.assertEqual(report["faster_whisper_clip_timestamps"], [
            {"start": 0.8, "end": 4.8}, {"start": 6.08, "end": 9.51},
        ])
        self.assertFalse((self.out / "transcript.json").exists())

    def test_batched_ranges_can_target_only_the_missing_reading(self):
        data = self.invoke("--demo", "--captions", SCRIPT.with_name("speech_regions_partial.srt"))
        self.assertEqual(data["faster_whisper_clip_timestamps"], [{"start": 6.08, "end": 9.51}])

    def test_long_ranges_are_balanced_and_never_truncated(self):
        self.fixture([1] * 376, 960001)
        clips = self.invoke()["faster_whisper_clip_timestamps"]
        self.assertEqual(len(clips), 3)
        # faster-whisper 1.2.1 converts seconds back to samples using int().
        self.assertEqual([(int(c["start"] * 16000), int(c["end"] * 16000)) for c in clips],
                         [(0, 320000), (320000, 640000), (640000, 960001)])

    def test_sample_round_trip_even_when_float_seconds_round_down(self):
        self.fixture([1] * 7, 16016)
        self.assertLess(int(1.001 * 16000), 16016)
        clips = self.invoke()["faster_whisper_clip_timestamps"]
        self.assertEqual(int(clips[0]["end"] * 16000), 16016)

    def test_empty_plan_skips_import_and_does_not_transcribe_the_whole_wav(self):
        self.fixture([0, 0, 0])
        data = self.invoke("--faster-whisper-model", "unused", "--language", "en")
        self.assertIsNone(data["faster_whisper_clip_timestamps"])
        self.assertEqual(json.loads((self.out / "transcript.json").read_text()), {"segments": []})

    def test_subframe_only_selection_is_not_sent_to_asr(self):
        self.fixture([0, 1], 2561)
        data = self.invoke("--pad-ms", "0", "--faster-whisper-model", "unused", "--language", "en")
        self.assertIsNone(data["faster_whisper_clip_timestamps"])
        self.assertEqual(json.loads((self.out / "transcript.json").read_text()), {"segments": []})

    def test_require_local_checkpoint_and_explicit_language_before_asr(self):
        self.assertIn("--language", self.invoke("--demo", "--faster-whisper-model", "tiny", ok=False))
        self.assertIn("--faster-whisper-model", self.invoke("--demo", "--language", "en", ok=False))
        for name in ("model.bin", "config.json", "tokenizer.json"):
            message = self.invoke("--demo", "--faster-whisper-model", self.folder, "--language", "en", ok=False)
            self.assertIn(name, message)
            (self.folder / name).touch()
        self.assertFalse(self.out.exists())

    def test_batched_decoder_uses_absolute_offsets_and_bounds_rounded_tail(self):
        from examples.speech_regions_faster_whisper import batched_clips, decode
        from types import SimpleNamespace

        batches = []
        def transcribe(audio, **kwargs):
            self.assertIs(audio, original)
            self.assertFalse(kwargs["vad_filter"])
            self.assertEqual(kwargs["language"], "en")
            self.assertTrue(kwargs["without_timestamps"])
            batch = kwargs["clip_timestamps"]
            batches.append(len(batch))
            return (SimpleNamespace(start=round(c["start"], 3), end=round(c["end"], 3),
                                    text=" word") for c in batch), None

        original = object()
        spans = [(i * 16000 + 3200, i * 16000 + 15996) for i in range(17)]
        clips = batched_clips(spans)
        rows = decode(transcribe, original, clips, "en", {})
        self.assertEqual(batches, [8, 8, 1])
        self.assertEqual(rows, [{"start": a / 16000, "end": b / 16000, "text": " word"}
                                for a, b in spans])

    def test_subtitle_readback_stops_at_the_last_partial_millisecond(self):
        from examples.review_transcript import export_captions, segments
        from examples.speech_regions_faster_whisper import batched_clips, decode
        from types import SimpleNamespace

        def transcribe(*args, **kwargs):
            return iter([SimpleNamespace(start=0, end=1, text="last word")]), None

        clips = batched_clips([(0, 15996)])
        rows = decode(transcribe, None, clips, "en", {})
        self.assertEqual(rows[0]["end"], 0.99975)
        track = self.folder / "transcript.json"
        track.write_text(json.dumps({"segments": rows}))
        export_captions(track, self.out, include_text=True)
        for name in ("captions.srt", "captions.vtt"):
            restored = segments(self.out / name, 15996)["segments"]
            self.assertEqual(restored[0]["end_frame"], 15996)
            self.assertEqual(restored[0]["text"], "last word")
            with self.assertRaises(ValueError):
                segments(self.out / name, 15984)

    def test_decoder_blocks_timestamp_tokens_but_keeps_normal_suppression(self):
        from examples.speech_regions_faster_whisper import decode
        from types import SimpleNamespace

        vocab = {"<|0.00|>": 100, "<|30.00|>": 1600, "<|0.02|>": 101,
                 "1.20": 4, "<|en|>": 6, "<|notimestamps|>": 99}

        def transcribe(audio, **kwargs):
            self.assertCountEqual(kwargs["suppress_tokens"], [-1, 100, 101, 1600])
            return iter([SimpleNamespace(start=1, end=2, text="test")]), None

        clip = {"start": 1, "end": 2}
        self.assertEqual(decode(transcribe, None, [clip], "en", vocab), [dict(clip, text="test")])
