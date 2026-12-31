"""Local Jev-Tiny turn completion shared by optional voice integrations."""
import tempfile
import wave
from pathlib import Path


RATE = 16_000


def _turn_request(path):
    return {**_turn_prompt(), "audio": [str(path)]}


def _turn_prompt():
    return {
        "task": "noul",
        "question_id": "turn_completion",
        "question": "Has the speaker finished their current conversational turn by the end of this audio?",
        "criteria": {
            "true": "The speaker has finished their turn.",
            "false": "The speaker has not finished their turn.",
        },
    }


def load_tiny(checkpoint=None):
    """Load a local Tiny checkpoint on CPU and return a callable for paths and score_pcm.

    Pass the checkpoint directory or use JEV_CHECKPOINT with checkpoint=None.
    Call once at startup, before processing any audio for the session.
    """
    from qwen_audio_jev import JevModel, JevProcessor
    from qwen_audio_jev.hf.inference import load_inference_model

    root = JevModel(checkpoint, gpus=0).preflight()["path"]
    processor = JevProcessor.from_pretrained(root)
    model = load_inference_model(root, "cpu")

    return _TinyScorer(processor, model)


class _TinyScorer:
    def __init__(self, processor, model):
        from .protocol import _prompt_bundle

        self.processor = processor
        self.model = model
        prompt = _turn_prompt()
        self.bundle = _prompt_bundle(
            prompt["task"], prompt["question"], prompt["criteria"], prompt["question_id"],
            [{"id": "audio_0", "role": "input"}], {}, ["<|audio_start|><|FUNAUDIO:0|><|audio_end|>"],
        )

    def _predict(self, inputs):
        import torch

        with torch.inference_mode():
            return self.model(**inputs).noul_logits.float().sigmoid().item()

    def __call__(self, path):
        return self._predict(self.processor(_turn_request(path)))

    def _score_pcm(self, pcm):
        import numpy as np
        import torch

        data = memoryview(pcm).cast("B")
        if not data or len(data) % 2:
            raise ValueError("Expected nonempty PCM16 audio with two bytes per sample")
        samples = np.frombuffer(data, dtype="<i2").astype(np.float32)
        waveform = torch.from_numpy(samples).div_(32768.0)
        return self._predict(self.processor._pack(self.bundle, waveforms={"0": waveform}))


def score_pcm(score, pcm):
    """Score 16 kHz mono PCM16LE in memory with load_tiny, or via WAV for path callbacks."""
    if isinstance(score, _TinyScorer):
        probability = score._score_pcm(pcm)
    else:
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "turn.wav")
            with wave.open(path, "wb") as wav:
                wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                wav.writeframes(pcm)
            probability = float(score(path))
    if not 0 <= probability <= 1:
        raise ValueError("Expected a finite completion probability between 0 and 1")
    return probability
