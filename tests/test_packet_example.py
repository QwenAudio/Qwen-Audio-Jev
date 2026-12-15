"""Exercise the published packet example without weights or inference dependencies."""

import base64
import io
import json
import os
import re
import runpy
import sys
import unittest
import wave
from pathlib import Path
from unittest.mock import MagicMock, Mock, call, patch


ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "examples/README.md"


class PacketExampleTest(unittest.TestCase):
    def test_bundled_wav(self):
        with wave.open(str(ROOT / "examples/audios/noul-reference.wav")) as audio:
            self.assertEqual((audio.getframerate(), audio.getnchannels()), (16000, 1))
            self.assertGreater(audio.getnframes(), 0)

    def test_readme_packet_contract(self):
        section = README.read_text(encoding="utf-8").split("### Waveform packets in Python\n", 1)[1]
        section = re.split(r"(?m)^#{1,3} ", section, maxsplit=1)[0]
        (program,) = re.findall(r"(?ms)^```python\n(.*?)^```$", section)
        for rate, channels, frames in [(48000, 1, 5000), (16000, 2, 5000),
                                       (16000, 1, 0), (16000, 1, 2600)]:
            with self.subTest(rate=rate, channels=channels, frames=frames):
                audio = MagicMock(samplerate=rate, channels=channels, frames=frames)
                sf, sdk = MagicMock(), Mock()
                sf.SoundFile.return_value.__enter__.return_value = audio
                chunks = [object(), object()]
                audio.blocks.return_value = iter(chunks)
                session = sdk.JevStreamingSession.return_value
                session.push.return_value = session.finish.return_value = []
                with patch.dict(sys.modules, soundfile=sf, qwen_audio_jev=sdk, torch=Mock()), \
                        patch.dict(os.environ, JEV_WAV="my.wav", JEV_CHECKPOINT="/local/tiny"):
                    if (rate, channels) == (16000, 1) and frames > 0:
                        exec(compile(program, str(README), "exec"), {})
                        audio.blocks.assert_called_once_with(blocksize=2560, dtype="float32")
                        self.assertEqual(session.push.call_args_list, [call(x) for x in chunks])
                        session.finish.assert_called_once_with(pad_final_chunk=True)
                    else:
                        with self.assertRaisesRegex(ValueError, "16 kHz mono"):
                            exec(compile(program, str(README), "exec"), {})
                        sdk.JevProcessor.from_pretrained.assert_not_called()
                        sdk.JevForAudioDecision.from_pretrained.assert_not_called()
                        sdk.JevStreamingSession.assert_not_called()
                        audio.blocks.assert_not_called()
                sf.SoundFile.assert_called_once_with("my.wav")
                sf.SoundFile.return_value.__exit__.assert_called_once()


class LivePacketTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = runpy.run_path(str(ROOT / "examples/flide_live.py"))

    def test_exact_tail_is_final_even_with_short_reads(self):
        class ShortRead(io.BytesIO):
            def read(self, size):
                return super().read(min(size, 101))

        packet = bytes(range(256)) * 20
        for tail in (b"\x00\x01", packet):
            with self.subTest(size=len(tail)):
                self.assertEqual(list(self.client["packets"](ShortRead(packet + tail))),
                                 [(packet, False), (tail, True)])

    def test_empty_or_truncated_input(self):
        for data in (b"", b"\x00", bytes(5121)):
            with self.subTest(size=len(data)), self.assertRaises(ValueError):
                list(self.client["packets"](io.BytesIO(data)))

    def test_audio_order_and_final_time(self):
        audio = bytes(range(256)) * 20 + b"\x01\x02"
        source = io.BytesIO(audio)
        connection = Mock()
        requests = []

        def reply():
            method, route, body, _ = connection.request.call_args.args
            self.assertEqual((method, route), ("POST", "/v1/systemone"))
            payload = json.loads(body)
            requests.append(payload)
            with wave.open(io.BytesIO(base64.b64decode(payload["audio"][0]))) as wav:
                self.assertEqual((wav.getframerate(), wav.getnchannels(), wav.getsampwidth()),
                                 (16000, 1, 2))
                self.assertEqual(wav.readframes(2560), audio[:5120] if len(requests) == 1 else audio[5120:])
            final = len(requests) == 2
            end = 2561 if final else 2560
            step = {"step": len(requests), "end_sample": end, "answer": {"noul": 0.75}}
            stream = {"sample_rate": 16000, "chunk_samples": 2560, "audio_samples": end,
                      "padded_samples": 2559 if final else 0, "steps": [step],
                      "stream_id": payload["stream_id"]}
            return Mock(status=200, read=Mock(return_value=json.dumps({"stream": stream}).encode()))

        connection.getresponse.side_effect = reply
        results = self.client["decisions"](source, "vad", connection)
        self.assertEqual(next(results)["speech_probability"], 0.75)
        self.assertEqual(len(requests), 1)
        self.assertEqual(list(results), [{"step": 2, "seconds": 2561 / 16000, "end_sample": 2561,
                                          "padded_samples": 2559, "speech_probability": 0.75}])
        self.assertEqual([p["pad_final_chunk"] for p in requests], [False, True])
        self.assertEqual(requests[0]["stream_id"], requests[1]["stream_id"])
        self.assertEqual(requests[0]["questions"], requests[1]["questions"])
        self.assertIn("vad", requests[0]["questions"])

    def test_expired_session_is_not_retried(self):
        conn = Mock()
        conn.getresponse.return_value.status = 422
        with self.assertRaisesRegex(ValueError, "422"):
            next(self.client["decisions"](io.BytesIO(bytes(5120)), "snr", conn))
        conn.request.assert_called_once()
        spec = json.loads(conn.request.call_args.args[2])["questions"]["rolling_snr"]
        self.assertEqual(len(spec["criteria"]), 10)

    def test_out_of_order_or_invalid_result(self):
        step = {"step": 1, "end_sample": 2560, "answer": {"score": 6.5}}
        for change in ({"step": 2}, {"end_sample": 0}, {"answer": {"score": 10}},
                       {"answer": {"score": True}}, {"answer": {"score": float("nan")}}):
            def send(_, payload):
                return {"stream_id": payload["stream_id"], "sample_rate": 16000,
                        "chunk_samples": 2560, "audio_samples": 2560, "padded_samples": 0,
                        "steps": [{**step, **change}]}

            run = self.client["decisions"]
            with self.subTest(change=change), patch.dict(run.__globals__, send=send):
                with self.assertRaises(ValueError):
                    next(run(io.BytesIO(bytes(5120)), "snr", Mock()))
