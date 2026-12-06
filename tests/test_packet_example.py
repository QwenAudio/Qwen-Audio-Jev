"""Exercise the published packet example without weights or inference dependencies."""

import os
import re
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
