# Modified for Qwen-Audio-Jev; see portability_changes.json.
# Local audio decoding adapted from FunASR.
import subprocess

import numpy as np
import torch


def load_audio(path, *, duration):
    """Decode the first audio stream to a mono 16 kHz float waveform."""
    rate = 16000
    cmd = ["ffmpeg", "-nostdin", "-threads", "1", "-i", path, "-map", "0:a:0"]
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
        samples = samples[:int(duration * rate)]
    if samples.size == 0:
        raise ValueError("FFmpeg did not decode any audio samples")
    return torch.from_numpy(samples.copy())
