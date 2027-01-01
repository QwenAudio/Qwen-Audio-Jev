import base64
import hashlib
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

    def test_sensevoice_text_spacing_tags_and_pcm(self):
        record = {"text": "<|en|><|NEUTRAL|><|Speech|><|withitn|>Pay 50元.  괜찮아",
                  "words": ["Pay", "5", "0", "元", ".", "괜", "찮아"],
                  "timestamp": [[50, 110], [180, 240], [310, 370], [410, 470],
                                [1300, 1360], [2160, 2220], [2350, 2410]]}

        def check(requests):
            request, = requests
            self.assertNotIn("text", request)
            with wave.open(request["audio"][0]) as wav:
                self.assertEqual(wav.readframes(99999), self.pcm[50 * 32:1360 * 32])
            return [answer(3)]

        for source in (record, [record]):
            report, _ = self.run_review(source, check)
            self.assertEqual(report["format"], "sensevoice")
            a, b = report["segments"]
            self.assertEqual((a["text"], b["text"]), ("Pay 50元.", "괜찮아"))
            self.assertEqual((b["start_ms"], b["status"]), (2160, "too_short"))

    def test_sensevoice_empty_sentence_list_and_missing_alignment(self):
        record = {"text": "<|zh|>你好", "words": ["你", "好"], "timestamp": [[80, 140], [200, 260]]}
        report, _ = self.run_review([dict(record, sentence_info=[])])
        self.assertEqual(report["segments"][0]["text"], "你好")
        with self.assertRaisesRegex(ValueError, "output_timestamp=True"):
            self.run_review({"text": record["text"]})

    def test_sensevoice_long_cue_and_caption_privacy(self):
        from examples.review_transcript import export_captions
        data = {"text": "<|zh|>你好。 下次见", "words": ["你", "好", "。", "下次", "见"],
                "timestamp": [[0, 4000], [4200, 7960], [7960, 8000], [8000, 8300], [8400, 9200]]}
        self.transcript.write_text(json.dumps(data), encoding="utf-8")
        for include in (True, False):
            out = self.root / str(include)
            result = export_captions(self.transcript, out, include)
            self.assertEqual(result["cues"], 2)
            name = "captions" if include else "timing"
            for ext in ("vtt", "srt"):
                text = (out / f"{name}.{ext}").read_text(encoding="utf-8")
                self.assertNotIn("<|zh|>", text)
                self.assertIn("你好。" if include else "Cue 1", text)
                self.assertIn("下次见" if include else "Cue 2", text)
                self.assertEqual("你" in text, include)
                self.assertIn("00:00:08", text)

    def test_sensevoice_rejects_bad_alignment_before_inference_or_export(self):
        from examples.review_transcript import export_captions
        good = {"words": ["private", "data"], "timestamp": [[0, 200], [810, 1200]],
                "text": "<|en|>private data"}
        cases = [dict(good, words=["private"]), dict(good, words=["private", ""]),
                 dict(good, text="private"), dict(good, text="private data extra"),
                 dict(good, timestamp=None), dict(good, chunks=[]), [good, good],
                 {"words": [], "timestamp": [], "text": ""}]
        for bad in ([1, 5], [800, 800], [900, 800], [None, 999], [False, 1200],
                    [0.8, 1.2], [810], "bad"):
            cases.append(dict(good, timestamp=[[0, 200], bad]))
        for source in cases:
            with self.subTest(source=source):
                with self.assertRaises(ValueError):
                    self.run_review(source, lambda _: self.fail("bad timestamps reached worker"))
                with self.assertRaises(ValueError) as err:
                    export_captions(self.transcript, self.root / "unused")
                self.assertNotIn("private", str(err.exception))
                self.assertFalse((self.root / "unused").exists())
        with self.assertRaises(ValueError):
            self.run_review(dict(good, timestamp=[[0, 200], [810, 3001]]))

    def test_funasr_sentence_info_takes_precedence_over_word_alignment(self):
        data = {"words": ["x"], "timestamp": [[0, 60]], "text": "x",
                "sentence_info": [{"text": "x", "start": 0, "end": 1200, "spk": 3}]}
        report, _ = self.run_review([data])
        self.assertEqual(report["format"], "funasr")
        row, = report["segments"]
        self.assertEqual((row["spk"], row["end_ms"]), (3, 1200))

    def test_funasr_cli_segments_use_milliseconds_for_review_and_export(self):
        record = {"text": "Hello", "file": "private.wav", "model": "paraformer", "language": "auto",
                  "audio_duration_s": 3, "processing_s": 0.7,
                  "segments": [{"start": 250, "end": 1250, "timestamp": None, "text": "Hello", "speaker": 2}]}
        report, _ = self.run_review(record, lambda requests: [answer(3)])
        row, = report["segments"]
        self.assertEqual((row["start_frame"], row["end_frame"], row["spk"]), (4000, 20000, 2))
        out, _ = self.export(record)
        self.assertEqual((out / "timing.srt").read_bytes(),
                         b"1\n00:00:00,250 --> 00:00:01,250\nCue 1\n\n")
        self.assertEqual((out / "timing.vtt").read_bytes(),
                         b"WEBVTT\n\n00:00:00.250 --> 00:00:01.250\nCue 1\n\n")
        segment, = record["segments"]
        for invalid in (dict(segment, speaker=True), dict(segment, spk=1)):
            with self.assertRaisesRegex(ValueError, "speaker ID"):
                self.run_review(dict(record, segments=[invalid]))
        with self.assertRaisesRegex(ValueError, "Mixed segment"):
            self.run_review(dict(record, segments=[segment, {"start": 1, "end": 2, "text": "test"}]))
        segment["start"] = 0.25
        with self.assertRaisesRegex(ValueError, "integer milliseconds"):
            self.run_review(record)

    def test_funasr_cli_without_segments_suggests_srt(self):
        record = {"text": "Hello", "file": "private.wav", "model": "sensevoice", "language": "auto",
                  "audio_duration_s": None, "processing_s": 0.7}
        with self.assertRaisesRegex(ValueError, "-f srt"):
            self.run_review(record)

    def test_whisper_segments_with_integer_seconds_stay_in_seconds(self):
        record = {"text": "Hello", "language": "en", "model": "whisper-1",
                  "segments": [{"start": 1, "end": 2, "text": "Hello"}]}
        for source in (record, dict(record, file="a.wav", audio_duration_s=3, processing_s=0.5)):
            report, _ = self.run_review(source)
            row, = report["segments"]
            self.assertEqual((row["start_frame"], row["end_frame"]), (16000, 32000))

    def test_transformers_pipeline_seconds_and_cpp_offsets_select_same_pcm(self):
        text = " 英文 & English"
        sources = {
            "transformers": {"text": text, "chunks": [{"text": text, "timestamp": [0.23, 1.25],
                                                       "language": "english"}]},
            "whisper_cpp": {"transcription": [{"text": text, "offsets": {"from": 230, "to": 1250},
                                               "tokens": [{"offsets": {"from": 230, "to": 260}}]}]},
        }

        def check(requests):
            request, = requests
            self.assertNotIn("text", request)
            with wave.open(request["audio"][0]) as wav:
                self.assertEqual(wav.readframes(99999), self.pcm[7360:40000])
            return [answer(3)]

        expected, _ = self.run_review({"segments": [{"text": text, "start": 0.23, "end": 1.25}]}, check)
        for fmt, source in sources.items():
            with self.subTest(fmt=fmt):
                report, _ = self.run_review(source, check)
                self.assertEqual(report["format"], fmt)
                self.assertEqual(report["segments"], expected["segments"])

    def test_pipeline_decimal_boundaries_and_short_words(self):
        chunks = [{"text": "word", "timestamp": [0, 0.000062501]},
                  {"text": "sentence", "timestamp": [0.000062501, 2]},
                  {"text": "empty", "timestamp": [2, 2]}]
        report, _ = self.run_review({"chunks": chunks})
        self.assertEqual([(r["start_frame"], r["end_frame"], r["status"]) for r in report["segments"]],
                         [(0, 2, "too_short"), (2, 32000, "ready"), (32000, 32000, "empty")])
        self.assertEqual(self.run_review({"chunks": []})[0]["segments"], [])
        self.assertEqual(self.run_review({"transcription": []})[0]["segments"], [])

    def test_cpp_speaker_but_not_turn_or_token_data(self):
        base = {"offsets": {"from": 0, "to": 1200}, "text": "<hello>"}
        report, _ = self.run_review({"transcription": [dict(base, speaker="0"),
                                                       dict(base, speaker_turn_next=True)]})
        first, second = report["segments"]
        self.assertEqual(first["spk"], "0")
        self.assertNotIn("spk", second)
        for invalid in [dict(base, speaker=True), dict(base, speaker=[]), dict(base, speaker="A", spk="B")]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.run_review({"transcription": [invalid]})

    def test_bad_pipeline_timestamps_fail_before_worker(self):
        good = {"text": "first", "timestamp": [0, 1]}
        for invalid in [None, [1], [1, 2, 3], [None, 2], [1, None], ["1", "2"], [False, 2],
                        [-1, 2], [2, 1], [0, 3000], [float("inf"), 2], {"from": 1, "to": 2}]:
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, r"chunks\[1\]"):
                self.run_review({"chunks": [good, dict(good, timestamp=invalid)]},
                                lambda _: self.fail("partial transcript was scored"))

    def test_cpp_needs_integer_segment_offsets(self):
        for bad in [None, {}, [0, 1200], {"from": 0, "to": 1.2}, {"from": False, "to": 1200},
                    {"from": 300, "to": 100}, {"from": 0, "to": 3001}, {"from": "0", "to": 1200}]:
            entry = {"text": "A", "offsets": bad, "tokens": [{"offsets": {"from": 0, "to": 1200}}]}
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, r"transcription\[0\]"):
                self.run_review({"transcription": [entry]}, lambda _: self.fail("invalid offset accepted"))

    def test_reject_ambiguous_or_incomplete_transcripts(self):
        keys = ("segments", "sentence_info", "chunks", "transcription")
        for i, key in enumerate(keys):
            for other in keys[i + 1:]:
                with self.subTest(key=key, other=other), self.assertRaises(ValueError):
                    self.run_review({key: [], other: []})
        for bad in [{"chunks": {}}, {"transcription": None}, [{"chunks": []}], {"text": "no timings"},
                    {"transcription": [{"text": "A", "start": 1, "end": 2}]},
                    {"chunks": [{"text": "B", "start": 1, "end": 2}]}]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.run_review(bad)

    def test_cli_rejects_missing_pipeline_end_without_model_or_output(self):
        self.transcript.write_text('{"chunks":[{"text":"private","timestamp":[0,null]}]}', encoding="utf-8")
        output = self.root / "result"
        proc = subprocess.run([sys.executable, "-S", "examples/review_transcript.py",
                               "--audio", str(self.audio), "--transcript", str(self.transcript),
                               "--checkpoint", "unused", "--output", str(output)], capture_output=True)
        self.assertEqual(proc.returncode, 1)
        self.assertIn(b"chunks[0]", proc.stderr)
        self.assertIn(b"timestamp", proc.stderr)
        self.assertNotIn(b"private", proc.stderr)
        self.assertFalse(output.exists())

    def test_demo_inputs_round_trip_without_packages(self):
        out = self.root / "example files"
        cmd = [sys.executable, "-S", "examples/review_transcript.py", "--demo-inputs", str(out)]
        for extra in [["--demo"], ["--validate-only"], ["--checkpoint", "unused"],
                      ["--replay-demo", "other.html"], ["--output", "unused"], ["--quality-track"]]:
            self.assertNotEqual(subprocess.run(cmd + extra, capture_output=True).returncode, 0)
            self.assertFalse(out.exists())
        subprocess.run(cmd, capture_output=True, check=True)
        original = {p.name: p.read_bytes() for p in out.iterdir()}
        self.assertIn(b"CC BY 4.0", original["SOURCE.txt"])
        # Identify the recording by its bytes. The comparison WAV is by
        # the same speaker but belongs to a different chapter.
        examples = Path(__file__).resolve().parents[1] / "examples"
        reference = examples / "audios" / "noul-reference.wav"
        digest = hashlib.sha256(reference.read_bytes()).hexdigest()
        manifest = json.loads((examples / "audio_manifest.json").read_text(encoding="utf-8"))
        sources = {item["source_id"] for item in manifest["audio"].values()
                   if item["sha256"] == digest}
        self.assertEqual(len(sources), 1)
        self.assertIn(sources.pop().encode(), original["SOURCE.txt"])
        with wave.open(str(reference)) as src, wave.open(io.BytesIO(original["demo.wav"])) as clip:
            self.assertEqual(src.readframes(48000), clip.readframes(48000))
        self.assertEqual(len(original), 8)
        audio, transcript = demo(self.root)
        self.assertEqual(original["demo.wav"], audio.read_bytes())
        expected, _ = review(audio, transcript, None)
        for fmt in ("transformers", "whisper_cpp", "whisper", "funasr", "srt", "vtt"):
            filename = fmt + ".json" if fmt not in ("srt", "vtt") else "demo." + fmt
            report, _ = review(out / "demo.wav", out / filename, None)
            self.assertEqual(report, dict(expected, format=fmt))
        self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
        self.assertEqual(original, {p.name: p.read_bytes() for p in out.iterdir()})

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

    def test_whisper_subtitles_crop_the_same_samples_as_json(self):
        expected, _ = self.run_review({"segments": [{"start": 0.001, "end": 1.021, "text": "四\n& <i>五</i>"},
                                                  {"start": 2.0, "end": 3.0, "text": "six"}]})
        srt = "7\r\n00:00:00,001 --> 00:00:01,021\r\n四\r\n& <i>五</i>\r\n\r\n9\r\n00:00:02,000 --> 00:00:03,000\r\nsix"
        vtt = "WEBVTT\n\n00:00.001 --> 00:01.021\n四\n& <i>五</i>\n\nsecond\n00:00:02.000 --> 00:00:03.000\nsix\n"
        for fmt, payload in [("srt", srt), ("vtt", vtt)]:
            with self.subTest(fmt=fmt):
                self.transcript = self.root / ("带空格 A." + fmt.upper())
                self.transcript.write_bytes(payload.encode("utf-8-sig"))
                report, _ = review(self.audio, self.transcript, None)
                self.assertEqual(report["format"], fmt)
                self.assertEqual(report["segments"], expected["segments"])
                self.assertIn("&amp; &lt;i&gt;五&lt;/i&gt;", render(report, {}))
                self.assertNotIn("<i>", render(report, {}))

    def test_bad_subtitle_after_valid_cue_never_reaches_worker(self):
        for fmt, first, bad in [
            ("srt", "1\n00:00:00,000 --> 00:00:01,000\nfirst", [
                "\n\n2\n00:00:01,000 --> 00:00:03,001\nlate",
                "\n\n2\n00:00:02,000 --> 00:00:01,000\nreversed",
                "\n2\n00:00:01,000 --> 00:00:02,000\nmissing blank line",
                "\n\n2\n00:00:01.000 --> 00:00:02.000\ndecimal",
                "\n\n00:00:01,000 --> 00:00:02,000\nno sequence",
                "\n\n2\n00:00:01,1 --> 00:00:02,000\nprecision",
            ]),
            ("vtt", "WEBVTT\n\n00:00.000 --> 00:01.000\nfirst", [
                "\n\n00:01.000 --> 00:02.000 align:start\nsettings",
                "\n\n00:01.000 --> 00:60.000\nbad seconds",
                "\n\n00:01.000 --> 00:02.000\nbad\x00text",
                "\n\nunparsed block",
            ]),
        ]:
            self.transcript = self.root / ("file." + fmt)
            for suffix in bad:
                with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                    self.run_review(first + suffix, lambda _: self.fail("worker started"))
        for header in ["", "WEBVTT\n", "WEBVTT\nX-TIMESTAMP-MAP=LOCAL:00:00:00.000,MPEGTS:900000\n\n"]:
            with self.subTest(header=header), self.assertRaises(ValueError):
                self.run_review(header + "00:00.000 --> 00:01.000\nc")

    def test_track_is_chronological_without_words_or_speakers(self):
        from examples.review_transcript import quality_track
        rows = [{"start": 1200, "end": 2987, "text": "secret", "spk": "private"},
                {"start": 0, "end": 1500, "text": "first"},
                {"start": 10, "end": 30, "text": "short"}]
        report, _ = self.run_review({"sentence_info": rows}, lambda _: [answer(1), answer(4)])
        text = quality_track(report)
        self.assertEqual(text, "WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nClip 2 | 4.00/5 | Replay 2\n\n"
                               "00:00:01.200 --> 00:00:02.987\nClip 1 | 1.00/5 | Replay 1\n\n")
        self.assertEqual([s["index"] for s in report["segments"]], [1, 2, 3])
        self.transcript = self.root / "roundtrip.vtt"
        again, _ = self.run_review(text)
        self.assertEqual([s["start_ms"] for s in again["segments"]], [0, 1200])

    def test_hour_boundary_and_invalid_clock(self):
        from examples.review_transcript import segments, quality_track
        self.transcript = self.root / "long.vtt"
        self.transcript.write_text("WEBVTT\n\n59:59.999 --> 01:00:01.234\nHour", encoding="utf-8")
        report = segments(self.transcript, 3602 * 16000)
        row, = report["segments"]
        self.assertEqual((row["start_ms"], row["end_ms"]), (3599999, 3601234))
        row.update(rank=1, quality=2)
        self.assertIn("00:59:59.999 --> 01:00:01.234", quality_track(report))
        for bad in ["60:00.111", "00:00:60.000", "00:60:00.123", "0:00.000"]:
            self.transcript.write_text(f"WEBVTT\n\n{bad} --> 01:00:01.234\nbad", encoding="utf-8")
            with self.assertRaises(ValueError):
                segments(self.transcript, 3602 * 16000)

    def test_subtitle_cli_and_empty_quality_track(self):
        self.transcript = self.root / "short.srt"
        self.transcript.write_text("1\n00:00:00,100 --> 00:00:00,101\nshort\n", encoding="utf-8")
        cmd = [sys.executable, "examples/review_transcript.py", "--audio", str(self.audio),
               "--transcript", str(self.transcript)]
        check = subprocess.run(cmd + ["--validate-only"], capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(check.stdout), {"total": 1, "ready": 0, "format": "srt"})
        for flags, output in [([], "default"), (["--quality-track"], "track")]:
            dest = self.root / output
            subprocess.run(cmd + ["--checkpoint", str(self.root), "--output", str(dest)] + flags,
                           capture_output=True, check=True)
            track = dest / "quality.vtt"
            if flags:
                self.assertEqual(track.read_bytes(), b"WEBVTT\n\n")
            else:
                self.assertFalse(track.exists())
            self.assertEqual((dest / "player.html").is_file(), bool(flags))

    def test_track_player_keeps_user_audio_and_words_out(self):
        from examples.review_transcript import player_page, quality_track
        rows = [{"start": 0, "end": 2000, "text": "<script>PRIVATE WORDS</script>", "spk": "SECRET"}]
        report, _ = self.run_review({"sentence_info": rows}, lambda _: [answer(4)])
        vtt = quality_track(report)
        player = player_page(vtt)
        self.assertIn(base64.b64encode(vtt.encode()).decode(), player)
        self.assertNotIn("PRIVATE WORDS", player)
        self.assertNotIn("SECRET", player)
        self.assertNotIn("data:audio/wav;base64,", player)
        self.assertIn("connect-src 'none'", player)
        self.assertNotIn("{{", player)
        audio, _ = demo(self.root)
        sample = player_page(vtt, audio)
        self.assertIn(base64.b64encode(audio.read_bytes()).decode(), sample)
        self.assertIn("CC BY 4.0", sample)

    def test_replay_example_needs_no_sdk_and_cannot_use_user_files(self):
        import hashlib
        audio, _ = demo(self.root)
        with wave.open(str(audio)) as wav:
            self.assertEqual(hashlib.sha256(wav.readframes(wav.getnframes())).hexdigest(),
                             "0a8e48e422f94db0429656c11bcf7a629229b42d6848f585ae08b0dc5d5d190e")
        example = self.root / "listen.html"
        cmd = [sys.executable, "-S", "examples/review_transcript.py", "--replay-demo", str(example)]
        for flag in [["--demo"], ["--audio", str(audio)], ["--validate-only"], ["--quality-track"],
                     ["--checkpoint", str(self.root)], ["--output", str(self.root)]]:
            with self.subTest(flag=flag):
                self.assertNotEqual(subprocess.run(cmd + flag, capture_output=True).returncode, 0)
                self.assertFalse(example.exists())
        subprocess.run(cmd, capture_output=True, check=True)
        page = example.read_bytes()
        self.assertIn(b"Precomputed", page)
        track = Path("examples/quality_demo.vtt").read_text(encoding="utf-8")
        self.assertIn(base64.b64encode(track.encode()), page)
        self.assertIn(base64.b64encode(audio.read_bytes()), page)
        self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
        self.assertEqual(example.read_bytes(), page)

    def test_saved_chapters_match_the_bundled_listening_exercise(self):
        from examples.review_transcript import quality_chapters, quality_track
        audio, _ = demo(self.root)
        report, _ = review(audio, None, None, window_seconds=3)
        for row, score, rank in zip(report["segments"], [4.50, 2.12, 3.77], [3, 1, 2], strict=True):
            row.update(quality=score, rank=rank, status="scored")
        for suffix, export in [("vtt", quality_track), ("ffmeta", quality_chapters)]:
            expected = Path("examples", f"quality_demo.{suffix}").read_text(encoding="utf-8")
            self.assertEqual(export(report), expected)

    def test_recording_windows_cover_the_whole_wav_and_replay_the_lowest(self):
        from examples.review_transcript import quality_chapters

        def score(requests):
            pcm = []
            for request in requests:
                with wave.open(request["audio"][0]) as wav:
                    pcm.append(wav.readframes(wav.getnframes()))
            self.assertEqual(b"".join(pcm), self.pcm)
            return [answer(4), answer(2), answer(4)]

        report, clips = review(self.audio, None, score, 1, window_seconds=1)
        self.assertEqual((report["format"], report["window_seconds"]), ("windows", 1))
        rows = report["segments"]
        self.assertEqual([r["rank"] for r in rows], [2, 1, 3])
        self.assertEqual([r["text"] for r in rows], [""] * 3)
        with wave.open(io.BytesIO(base64.b64decode(clips[2]))) as wav:
            self.assertEqual(wav.readframes(16000), self.pcm[32000:64000])
        self.assertIn("Clip 2", render(report, clips))
        self.assertIn("START=16000\nEND=32000\ntitle=Clip 2 | 2.00/5 | Replay 1\n", quality_chapters(report))

    def test_partial_final_second_is_included_once_without_padding(self):
        from examples.review_transcript import windows
        for seconds in (1, 2, 3, 10, 30):
            step = seconds * 16000
            for frames in (16000, 16001, step - 1, step, step + 1, 2 * step + 15999,
                           2 * step + 16000, 3 * step - 1, 3 * step):
                if frames < 16000:
                    continue
                with self.subTest(seconds=seconds, frames=frames):
                    rows = windows(frames, seconds)["segments"]
                    self.assertEqual(rows[0]["start_frame"], 0)
                    self.assertEqual(rows[-1]["end_frame"], frames)
                    self.assertEqual([r["start_frame"] for r in rows[1:]], [r["end_frame"] for r in rows[:-1]])
                    for row in rows:
                        self.assertIn(row["end_frame"] - row["start_frame"], range(16000, 480001))
                        self.assertEqual(row["status"], "ready")
        rows = windows(3 * 16000 + 1, 3)["segments"]
        self.assertEqual([(r["start_frame"], r["end_frame"]) for r in rows], [(0, 32001), (32001, 48001)])
        self.assertEqual(rows[-1]["end_ms"], 3000.0625)

    def test_windows_skip_short_recordings_and_reject_missing_or_conflicting_input(self):
        from examples.review_transcript import quality_chapters
        for frames in (0, 15999):
            with wave.open(str(self.audio), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(self.pcm[:frames * 2])
            report, _ = review(self.audio, None, lambda _: self.fail("unexpected inference"), window_seconds=3)
            self.assertEqual(report["segments"][0]["status"], "too_short" if frames else "empty")
            self.assertEqual(quality_chapters(report), ";FFMETADATA1\n")
        for value in (None, True, 0, -1, 31, 2.5, "3"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                review(self.audio, None, None, window_seconds=value)
        with self.assertRaises(ValueError):
            review(self.audio, self.transcript, None, window_seconds=3)

    def test_chapters_are_sorted_sample_exact_and_omit_private_captions(self):
        from examples.review_transcript import quality_chapters
        rows = [{"start": 1.0000625, "end": 3, "text": "PRIVATE", "spk": "ALICE"},
                {"start": 0, "end": 1.0000625, "text": "secret\n[CHAPTER]"},
                {"start": 0, "end": 0.5, "text": "skipped"}]
        report, _ = self.run_review({"segments": rows}, lambda _: [answer(1), answer(3)])
        self.assertEqual(quality_chapters(report),
                         ";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/16000\nSTART=0\nEND=16001\n"
                         "title=Clip 2 | 3.00/5 | Replay 2\n"
                         "[CHAPTER]\nTIMEBASE=1/16000\nSTART=16001\nEND=48000\n"
                         "title=Clip 1 | 1.00/5 | Replay 1\n")

    def test_overlapping_cues_are_rejected_only_for_chapters_before_scoring(self):
        rows = [{"start": 1, "end": 3, "text": ""}, {"start": 0, "end": 1.5, "text": ""}]
        report, _ = self.run_review({"segments": rows})
        self.assertEqual(len(report["segments"]), 2)
        for infer in (None, lambda _: self.fail("worker started")):
            with self.assertRaisesRegex(ValueError, "overlap"):
                review(self.audio, self.transcript, infer, chapters=True)

    def test_recording_cli_and_exclusive_options_without_sdk(self):
        cmd = [sys.executable, "-S", "examples/review_transcript.py"]
        audio = ["--audio", str(self.audio)]
        check = subprocess.run(cmd + audio + ["--window-seconds", "2", "--validate-only", "--chapters"],
                               capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(check.stdout), {"total": 2, "ready": 2, "format": "windows"})
        for flags in (audio, audio + ["--window-seconds", "31"], audio + ["--window-seconds", "0"],
                      audio + ["--transcript", "x", "--window-seconds", "3"],
                      ["--demo", "--window-seconds", "3"], ["--window-seconds", "2"]):
            with self.subTest(flags=flags):
                self.assertEqual(subprocess.run(cmd + flags + ["--validate-only"], capture_output=True).returncode, 2)
        for flags in (["--chapters"], ["--window-seconds", "2"]):
            result = subprocess.run(cmd + ["--demo-inputs", str(self.root / "demo")] + flags, capture_output=True)
            self.assertEqual(result.returncode, 2)
        with wave.open(str(self.audio), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(self.pcm[:300])
        dest = self.root / "test"
        run = cmd + audio + ["--window-seconds", "3", "--output", str(dest), "--checkpoint", "unused", "--chapters"]
        subprocess.run(run, capture_output=True, check=True)
        self.assertEqual((dest / "quality.ffmeta").read_bytes(), b";FFMETADATA1\n")
        self.assertNotEqual(subprocess.run(run, capture_output=True).returncode, 0)

    def export(self, data, *extra, name="tracks", ok=True):
        source = self.transcript
        source.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8-sig")
        dest = self.root / name
        cmd = [sys.executable, "-S", "examples/review_transcript.py", "--transcript", str(source),
               "--export-captions", str(dest), *extra]
        run = subprocess.run(cmd, capture_output=True)
        if ok:
            self.assertEqual(run.returncode, 0, run.stderr)
            return dest, json.loads(run.stdout)
        self.assertNotEqual(run.returncode, 0)
        self.assertFalse(dest.exists())
        return run.stderr

    def test_export_from_four_asr_formats_without_audio_or_packages(self):
        row = dict(text=" SECRET RECORDING ", spk="hidden-speaker")
        variants = [
            {"segments": [dict(row, start=0.125, end=1.625)]},
            {"chunks": [dict(row, timestamp=[0.125, 1.625])]},
            {"transcription": [dict(row, offsets={"from": 125, "to": 1625})]},
            [{"sentence_info": [dict(row, start=125, end=1625)]}],
        ]
        for i, source in enumerate(variants):
            out, summary = self.export(source, name=str(i))
            self.assertEqual(summary["cues"], 1)
            self.assertFalse(summary["include_text"])
            self.assertEqual({p.name for p in out.iterdir()}, {"timing.srt", "timing.vtt"})
            self.assertEqual((out / "timing.srt").read_bytes(),
                             b"1\n00:00:00,125 --> 00:00:01,625\nCue 1\n\n")
            self.assertEqual((out / "timing.vtt").read_bytes(),
                             b"WEBVTT\n\n00:00:00.125 --> 00:00:01.625\nCue 1\n\n")
            self.assertNotIn("SECRET", str(summary))

    def test_export_text_only_on_request_and_escape_webvtt(self):
        out, summary = self.export({"segments": [
            {"text": "  中文 & English\r\n\n test ", "start": 0, "end": 1, "spk": "private"},
            {"text": "last", "start": 2, "end": 3}
        ]}, "--include-text")
        self.assertTrue(summary["include_text"])
        self.assertEqual({p.name for p in out.iterdir()}, {"captions.srt", "captions.vtt"})
        for ext, text in (("vtt", "中文 &amp; English test"), ("srt", "中文 & English test")):
            file = out / ("captions." + ext)
            parsed, _ = review(self.audio, file, None)
            self.assertEqual([r["text"] for r in parsed["segments"]], [text, "last"])
            self.assertNotIn("private", file.read_text(encoding="utf-8"))

    def test_export_preserves_overlaps_and_rounds_decimal_seconds_once(self):
        data = """{"segments":[
          {"start":3599.9995,"end":3602,"text":"late"},
          {"start":0.00049,"end":2.0005,"text":"first"},
          {"start":1.8,"end":2,"text":"inside"},
          {"start":1.8,"end":3,"text":"tie"},
          {"start":0,"end":5,"text":" "},
          {"start":0,"end":0,"text":"empty"},
          {"start":4.00005,"end":4.0002,"text":"tiny"}]}"""
        out, summary = self.export(data, "--include-text")
        self.assertEqual((summary["cues"], summary["skipped"]), (4, 3))
        self.assertEqual((out / "captions.srt").read_text(encoding="utf-8"),
                         "1\n00:00:00,000 --> 00:00:02,001\nfirst\n\n"
                         "2\n00:00:01,800 --> 00:00:02,000\ninside\n\n"
                         "3\n00:00:01,800 --> 00:00:03,000\ntie\n\n"
                         "4\n01:00:00,000 --> 01:00:02,000\nlate\n\n")

    def test_export_empty_transcript_has_no_cues(self):
        folder, summary = self.export({"sentence_info": []})
        self.assertEqual((summary["cues"], summary["skipped"]), (0, 0))
        self.assertEqual((folder / "timing.vtt").read_bytes(), b"WEBVTT\n\n")
        self.assertEqual((folder / "timing.srt").read_bytes(), b"")

    def test_export_rejects_incomplete_times_and_conflicting_options(self):
        for data in [{"chunks": [{"text": "a", "timestamp": [0, None]}]},
                     {"sentence_info": [{"start": 0, "end": 0.5, "text": "b"}]},
                     {"segments": [{"start": a, "end": b, "text": "c"} for a, b in [(0, 1), (2, 1)]]},
                     {"segments": [{"start": -1, "end": 0, "text": "d"}]},
                     {"segments": [{"start": False, "end": 0, "text": "d"}]},
                     '{"segments":[{"text":"x","start":0,"end":1e10000}]}',
                     '{"segments":[],"segments":[]}', {"chunks": [], "segments": []}]:
            self.export(data, ok=False)
        for extra in (["--audio", str(self.audio)], ["--demo"], ["--demo-inputs", "demo"],
                      ["--quality-track"], ["--checkpoint", "unused"], ["--previews", "2"],
                      ["--output", "review"], ["--validate-only"], ["--chapters"]):
            self.assertIn(b"--export-captions", self.export({"segments": []}, *extra, ok=False))
        for options in (["--include-text", "--demo", "--validate-only"], ["--export-captions", str(self.root / "out")]):
            run = subprocess.run([sys.executable, "-S", "examples/review_transcript.py", *options],
                                 capture_output=True)
            self.assertEqual(run.returncode, 2)
        self.assertFalse((self.root / "out").exists())

    def test_export_rejects_unsafe_plain_text_before_writing(self):
        for text in ("x\x00y", "text --> time", "<b>hello</b>", r"{\an7}position", "x\x1by"):
            data = {"segments": [dict(start=0, end=1, text="first"), dict(start=1, end=2, text=text)]}
            error = self.export(data, "--include-text", ok=False)
            self.assertIn(b"plain text", error)
        path, result = self.export(data)
        self.assertEqual(result["cues"], 2)
        self.assertNotIn(b"position", (path / "timing.srt").read_bytes())

    def test_export_from_existing_subtitles_preserves_timing_and_never_overwrites(self):
        out, _ = self.export({"segments": [{"start": 0.99, "end": 2.01, "text": "secret"}]}, "--include-text")
        for fmt in ("srt", "vtt"):
            dest = self.root / fmt
            cmd = [sys.executable, "-S", "examples/review_transcript.py", "--transcript",
                   str(out / ("captions." + fmt)), "--export-captions", str(dest)]
            subprocess.run(cmd, capture_output=True, check=True)
            self.assertIn(b"00:00:00.990 --> 00:00:02.010\nCue 1", (dest / "timing.vtt").read_bytes())
            (dest / "timing.vtt").write_bytes(b"existing")
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            self.assertEqual((dest / "timing.vtt").read_bytes(), b"existing")

    def test_export_webvtt_escapes_are_decoded_before_plain_text_validation(self):
        file = self.root / "source.vtt"
        dest = self.root / "text"
        cmd = [sys.executable, "-S", "examples/review_transcript.py", "--transcript", str(file),
               "--export-captions", str(dest), "--include-text"]
        timing = "WEBVTT\n\n00:00:00.001 --> 00:00:01.124\n"
        for unsafe in ("&lt;script&gt;", "a --&gt; b"):
            file.write_text(timing + unsafe, encoding="utf-8")
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            self.assertFalse(dest.exists())
        file.write_text(timing + "1 &lt; 2 &amp; 3 &gt; 2", encoding="utf-8")
        subprocess.run(cmd, capture_output=True, check=True)
        self.assertIn("1 < 2 & 3 > 2", (dest / "captions.srt").read_text(encoding="utf-8"))
        self.assertIn("1 &lt; 2 &amp; 3 &gt; 2", (dest / "captions.vtt").read_text(encoding="utf-8"))
