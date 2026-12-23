# Modified for Qwen-Audio-Jev; see portability_changes.json.
# Local audio decoding adapted from FunASR.
import math
import shutil
import subprocess

import numpy as np
import torch


def load_audio(path, *, duration):
    """Decode the first audio stream to a mono 16 kHz float waveform."""
    rate = 16000
    executable = shutil.which("ffmpeg")
    if executable is None:
        try:
            from imageio_ffmpeg import get_ffmpeg_exe
            executable = get_ffmpeg_exe()
        except (ImportError, RuntimeError) as exc:
            raise ValueError("Audio decoding requires FFmpeg. Install the SDK's [hf] extra "
                             "or put FFmpeg on PATH.") from exc
    cmd = [executable, "-nostdin", "-threads", "1", "-i", path, "-map", "0:a:0"]
    if duration >= 0:
        # Decode past the requested end before trimming the resampled signal.
        cmd += ["-t", str(duration + 1)]
    cmd += ["-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", str(rate), "-"]
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError("Audio decoding failed; check the audio file and FFmpeg installation") from exc
    if result.returncode != 0:
        raise ValueError(f"FFmpeg exited with status {result.returncode}; check that ffmpeg -version "
                         "runs in this environment and the input audio is readable")
    samples = np.frombuffer(result.stdout, dtype=np.float32)
    if duration >= 0:
        # A WAV duration can round-trip to one float below the exact sample count.
        samples = samples[:int(math.nextafter(duration * rate, math.inf))]
    if samples.size == 0:
        raise ValueError("FFmpeg did not decode any audio samples")
    return torch.from_numpy(samples.copy())
