"""Optional Pipecat turn detection with local Jev-Tiny inference."""
import tempfile
import wave
from pathlib import Path

try:
    from pipecat.audio.turn.smart_turn.base_smart_turn import BaseSmartTurn
except ModuleNotFoundError as exc:
    if exc.name != "pipecat":
        raise
    raise ModuleNotFoundError("Install the optional dependency with python -m pip install pipecat-ai") from exc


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


class JevTurnAnalyzer(BaseSmartTurn):
    """Score a Pipecat speech segment at a VAD stop with Jev-Tiny.

    Use one analyzer per session with 16 kHz mono PCM16 input. Pipecat
    buffers the audio and runs the scorer off the event loop. Its silence
    timeout can still end a turn after an incomplete prediction.

    Args:
        score: Synchronous callable from load_tiny, or another callable that
            takes a local WAV path and returns a completion probability.
        threshold: Mark the turn complete at or above this probability.
    """

    def __init__(self, score, *, threshold=0.5):
        super().__init__()
        if not 0 <= threshold <= 1:
            raise ValueError("Expected a threshold between 0 and 1")
        self.score = score
        self.threshold = threshold

    def set_sample_rate(self, sample_rate):
        """Reject rates that would change the playback speed of the WAV."""
        if sample_rate != RATE:
            raise ValueError("Configure Pipecat for 16 kHz mono PCM16 input")
        super().set_sample_rate(sample_rate)

    def _predict_endpoint(self, audio_array):
        """Score a temporary WAV and return the prediction and probability."""
        # BaseSmartTurn converts PCM16 to float32 by dividing by 32768.
        # The Jev processor accepts local files, so restore the original samples.
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "turn.wav")
            with wave.open(path, "wb") as wav:
                wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                wav.writeframes((audio_array * 32768).astype("<i2").tobytes())
            probability = self.score(path)
        if not 0 <= probability <= 1:
            raise ValueError("Expected a finite completion probability between 0 and 1")
        return {"prediction": int(probability >= self.threshold), "probability": probability}
