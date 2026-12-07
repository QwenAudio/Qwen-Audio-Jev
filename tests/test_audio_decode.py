"""Check the boundary between FFmpeg and the bundled Jev audio frontend."""
import importlib.util
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import wave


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
        with patch.object(shutil, "which", return_value="/local/bin/ffmpeg"), \
             patch.object(self.decoder.subprocess, "run", return_value=result) as run:
            samples = self.decoder.load_audio("clip.wav", duration=-1)
        self.assertEqual(run.call_args.args[0][0], "/local/bin/ffmpeg")
        return samples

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

    @unittest.skipUnless(importlib.util.find_spec("imageio_ffmpeg"), "Optional HF audio dependencies")
    def test_decode_without_ffmpeg_on_path(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "three samples.wav"
            with wave.open(str(path), "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", ""))
                audio.writeframes(struct.pack("<hhh", 8192, -16384, 0))
            with patch.dict(os.environ, {"PATH": directory}):
                os.environ.pop("IMAGEIO_FFMPEG_EXE", None)
                samples = self.decoder.load_audio(str(path), duration=2 / 16000)
        self.assertEqual(samples.tolist(), [0.25, -0.5])
