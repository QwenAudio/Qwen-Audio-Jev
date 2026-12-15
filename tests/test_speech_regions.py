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
