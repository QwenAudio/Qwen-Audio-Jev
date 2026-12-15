import base64
import io
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest
import wave

from examples.review_transcript import demo, review, render


def answer(score):
    return {"answers": {"speech_quality": {"mapped_score": score, "score": score - 1,
            "probabilities": {str(i): float(i + 1 == score) for i in range(5)}}}}


class TranscriptReviewTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="check captions ")
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.audio = self.root / "clip.wav"
        self.transcript = self.root / "转写.json"
        self.pcm = struct.pack("<48000h", *(i % 10000 for i in range(48000)))
        with wave.open(str(self.audio), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(self.pcm)

    def run_review(self, source, infer=None, previews=0):
        data = source if isinstance(source, str) else json.dumps(source)
        self.transcript.write_text(data, encoding="utf-8-sig")
        return review(self.audio, self.transcript, infer, previews)

    def test_seconds_and_milliseconds_match_without_speaker(self):
        whisper = {"segments": [{"id": 9, "start": 0.001, "end": 1.021, "text": " A"}]}
        funasr = [{"sentence_info": [{"start": 1, "end": 1021, "text": " A"}]}]
        def batch(requests):
            request, = requests
            self.assertEqual(request["score_values"], [1, 2, 3, 4, 5])
            self.assertNotIn("text", request)
            with wave.open(request["audio"][0]) as clip:
                self.assertEqual(clip.readframes(99999), self.pcm[32:32672])
            return [answer(4)]
        a, _ = self.run_review(whisper, batch)
        b, _ = self.run_review(funasr, batch)
        self.assertEqual(a["format"], "whisper")
        self.assertEqual(b["format"], "funasr")
        self.assertEqual(a["segments"], b["segments"])
        self.assertEqual(a["segments"][0]["text"], " A")
        self.assertEqual(a["segments"][0]["quality"], 4)
        self.assertEqual((a["segments"][0]["start_ms"], a["segments"][0]["end_ms"]), (1, 1021))

    def test_sample_boundary_overlap_and_stable_rank(self):
        source = {"segments": [{"start": 0, "end": 1.00001, "text": "first"},
                               {"start": 1.00001, "end": 2.5, "text": "second"},
                               {"start": 1.1, "end": 3.0, "text": "third"}]}
        clips = []
        def batch(requests):
            for request in requests:
                with wave.open(request["audio"][0]) as clip:
                    clips.append(clip.readframes(99999))
            return [answer(5), answer(2), answer(2)]
        report, previews = self.run_review(source, batch, 1)
        self.assertEqual(clips, [self.pcm[:32002], self.pcm[32002:80000], self.pcm[35200:]])
        self.assertEqual([r["rank"] for r in report["segments"]], [3, 1, 2])
        page = render(report, previews)
        self.assertLess(page.index(">second<"), page.index(">third<"))
        encoded, = re.findall('data:audio/wav;base64,([^"]+)', page)
        with wave.open(io.BytesIO(base64.b64decode(encoded))) as wav:
            self.assertEqual(wav.readframes(99999), clips[1])
        self.assertNotIn("data:audio", json.dumps(report))
        self.assertNotIn(str(self.root), page)

    def test_skips_keep_positions_speakers_and_plain_text(self):
        rows = [{"start": 0, "end": 0, "spk": 0, "text": "empty"},
                {"start": 0, "end": 999, "spk": "B", "text": "short"},
                {"start": 1, "end": 1001, "spk": "<img>", "text": "<script>四 & 五</script>"}]
        report, previews = self.run_review({"sentence_info": rows}, lambda req: [answer(3)])
        self.assertEqual(previews, {})
        self.assertEqual([s["status"] for s in report["segments"]], ["empty", "too_short", "scored"])
        self.assertEqual([s["spk"] for s in report["segments"]], [0, "B", "<img>"])
        self.assertNotIn("rank", report["segments"][0])
        page = render(report, previews)
        for part in ("<img>", "<script>", "data:audio/"):
            self.assertNotIn(part, page)
        self.assertIn("&lt;script&gt;四 &amp; 五", page)

    def test_long_short_and_empty_never_reach_worker(self):
        with wave.open(str(self.audio), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(bytes(2 * 16000 * 31))
        for end, status in [(30.0001, "too_long"), (0, "empty"), (0.8, "too_short")]:
            result, _ = self.run_review({"segments": [{"start": 0, "end": end, "text": ""}]},
                                        lambda _: self.fail("unexpected worker"))
            self.assertEqual(result["segments"][0]["status"], status)
        self.assertEqual(self.run_review({"segments": []})[0]["segments"], [])

    def test_last_partial_millisecond(self):
        with wave.open(str(self.audio), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(self.pcm[:-2])
        report, _ = self.run_review({"sentence_info": [{"start": 0, "end": 3000, "text": ""}]})
        row, = report["segments"]
        self.assertEqual((row["end_frame"], row["end_ms"]), (47999, 2999.9375))
        with self.assertRaises(ValueError):
            self.run_review({"segments": [{"start": 0, "end": 3, "text": ""}]})

    def test_bad_input_fails_before_inference(self):
        valid = {"start": 0, "end": 1, "text": "valid"}
        cases = [{"segments": [valid, dict(valid, start=start, end=end)]}
                 for start, end in [(True, 1), (0, None), (-0.0001, 1), (1, 0), (1, 3.001),
                                    (0, float("nan")), (0, "1"), (0, float("inf"))]]
        cases.extend([[], [{}, {}], [{"segments": [valid]}], {"segments": [{}, valid]},
                      {"sentence_info": [dict(valid, start=0.1)]},
                      {"sentence_info": [dict(valid, spk=False)]}, {"segments": [], "sentence_info": []},
                      '{"segments":[{"start":0,"end":1,"end":2,"text":"x"}]}'])
        for item in cases:
            with self.subTest(item=item), self.assertRaises(ValueError):
                self.run_review(item, lambda _: self.fail("invalid row reached worker"))

    def test_rejects_wrong_rate(self):
        with wave.open(str(self.audio), "wb") as wav:
            wav.setparams((1, 2, 8000, 0, "NONE", ""))
            wav.writeframes(self.pcm)
        with self.assertRaisesRegex(ValueError, "16000"):
            self.run_review({"segments": []})

    def test_truncated_audio(self):
        self.audio.write_bytes(self.audio.read_bytes()[:-2])
        with self.assertRaisesRegex(ValueError, "truncated"):
            self.run_review({"segments": [{"start": 0, "end": 1, "text": ""}]})

    def test_incomplete_batch_does_not_make_a_report(self):
        with self.assertRaises(RuntimeError):
            self.run_review({"segments": [{"start": 0, "end": 1, "text": ""}]}, lambda _: [])
        with self.assertRaises(RuntimeError):
            self.run_review({"segments": [{"start": 0, "end": 1, "text": ""}]}, lambda _: [answer(float("nan"))])

    def test_demo_and_cli(self):
        wav, transcript = demo(self.root)
        report, _ = review(wav, transcript, None)
        self.assertEqual([s["status"] for s in report["segments"]], ["ready"] * 3)
        args = [sys.executable, "examples/review_transcript.py", "--demo"]
        result = subprocess.run(args + ["--validate-only"], capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(result.stdout)["ready"], 3)
        for extra in (["--audio", str(wav)], ["--output", str(self.root), "--checkpoint", str(self.root)],
                      ["--validate-only", "--previews", "9"]):
            self.assertNotEqual(subprocess.run(args + extra, capture_output=True).returncode, 0)
        self.assertTrue(wav.is_file() and transcript.is_file())
