"""Optional Pipecat turn detection with local Jev-Tiny inference."""
from .turn_completion import RATE, _turn_request, load_tiny, score_pcm

try:
    from pipecat.audio.turn.smart_turn.base_smart_turn import BaseSmartTurn
except ModuleNotFoundError as exc:
    if exc.name != "pipecat":
        raise
    raise ModuleNotFoundError("Install the optional dependency with python -m pip install pipecat-ai") from exc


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
        probability = score_pcm(self.score, (audio_array * 32768).astype("<i2").tobytes())
        return {"prediction": int(probability >= self.threshold), "probability": probability}
