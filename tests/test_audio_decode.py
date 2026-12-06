"""Check the boundary between FFmpeg and the bundled Jev audio frontend."""
import importlib.util
from pathlib import Path
import struct
import subprocess
import unittest
from unittest.mock import patch


DECODER = (Path(__file__).resolve().parents[1] / "third_party" / "runtime" /
           "FunASR" / "funasr" / "utils" / "load_utils.py")


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
                     "Optional native audio dependencies")
class AudioDecodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("bundled_audio_decoder", DECODER)
        cls.decoder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.decoder)

    def decode(self, status, pcm):
        result = subprocess.CompletedProcess(["ffmpeg"], status, stdout=pcm, stderr=b"")
        with patch.object(self.decoder.subprocess, "run", return_value=result):
            return self.decoder.load_audio("clip.wav", duration=-1)

    def test_nonzero_exit_discards_partial_audio(self):
        with self.assertRaisesRegex(ValueError, "FFmpeg.*7"):
            self.decode(7, struct.pack("<f", 0.25))

    def test_nonzero_exit_without_samples_reports_status(self):
        with self.assertRaisesRegex(ValueError, "FFmpeg.*127"):
            self.decode(127, b"")

    def test_empty_success_is_not_a_process_failure(self):
        with self.assertRaisesRegex(ValueError, "did not decode any audio samples"):
            self.decode(0, b"")

    def test_success_preserves_decoded_samples(self):
        self.assertEqual(self.decode(0, struct.pack("<ff", 0.25, -0.5)).tolist(), [0.25, -0.5])
