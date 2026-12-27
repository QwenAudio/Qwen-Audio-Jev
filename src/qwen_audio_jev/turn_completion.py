"""Local Jev-Tiny turn completion shared by optional voice integrations."""
import tempfile
import wave
from pathlib import Path


RATE = 16_000


def _turn_request(path):
    """Build the example's turn-completion request without a source checkout."""
    return {
        "task": "noul",
        "question_id": "turn_completion",
        "question": "Has the speaker finished their current conversational turn by the end of this audio?",
        "criteria": {
            "true": "The speaker has finished their turn.",
            "false": "The speaker has not finished their turn.",
        },
        "audio": [str(path)],
    }


def load_tiny(checkpoint=None):
    """Load a local Tiny checkpoint on CPU and return a WAV scoring function.

    Pass the checkpoint directory or use JEV_CHECKPOINT with checkpoint=None.
    Call once at startup, before processing any audio for the session.
    """
    import torch
    from qwen_audio_jev import JevModel, JevProcessor
    from qwen_audio_jev.hf.inference import load_inference_model

    root = JevModel(checkpoint, gpus=0).preflight()["path"]
    processor = JevProcessor.from_pretrained(root)
    model = load_inference_model(root, "cpu")

    def score(path):
        """Return the probability that the speaker has finished."""
        inputs = processor(_turn_request(path))
        with torch.inference_mode():
            return model(**inputs).noul_logits.float().sigmoid().item()

    return score


def score_pcm(score, pcm):
    """Pass 16 kHz mono PCM16 to a local WAV scorer and remove the file on exit."""
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "turn.wav")
        with wave.open(path, "wb") as wav:
            wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            wav.writeframes(pcm)
        probability = float(score(path))
    if not 0 <= probability <= 1:
        raise ValueError("Expected a finite completion probability between 0 and 1")
    return probability
