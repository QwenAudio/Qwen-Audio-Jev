"""Optional audio-only turn detection for LiveKit Agents."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging
import math
import time

from .turn_completion import RATE, load_tiny, score_pcm

try:
    from livekit import rtc
    from livekit.agents.voice.turn import TurnDetectionEvent
except ImportError as exc:
    raise ImportError("Install livekit-agents with streaming turn detection support") from exc


class JevTurnDetector:
    """Score a pause in a LiveKit session using the most recent eight seconds.

    Create one detector per worker and pass it to turn_handling.turn_detection.
    Each stream owns its audio. A single worker thread serializes inference on
    the shared CPU model, including when a previous request was cancelled.
    """

    model = "Qwen-Audio-3.1-Jev-Tiny"
    provider = "local"

    def __init__(self, score, *, threshold=0.5, prediction_timeout=1.0):
        if not 0 <= threshold <= 1:
            raise ValueError("Expected a threshold between 0 and 1")
        if not math.isfinite(prediction_timeout) or prediction_timeout <= 0:
            raise ValueError("Expected a positive finite prediction timeout")
        self.threshold = threshold
        self.prediction_timeout = prediction_timeout
        self._score = score
        self._executor = ThreadPoolExecutor(max_workers=1)

    @classmethod
    def from_pretrained(cls, checkpoint=None, **options):
        """Load Tiny once on CPU from a local directory or JEV_CHECKPOINT."""
        score = load_tiny(checkpoint)
        # Initialize the audio frontend before the first timed prediction.
        score_pcm(score, bytes(2 * RATE))
        return cls(score, **options)

    def stream(self, *, conn_options=None):
        return _TurnStream(self)

    def close(self):
        """Release the worker after closing the sessions that use this detector."""
        self._executor.shutdown(wait=False, cancel_futures=True)


class _TurnStream:
    model = JevTurnDetector.model
    provider = JevTurnDetector.provider
    is_fallback = False

    def __init__(self, detector):
        self._detector = detector
        self.prediction_timeout = detector.prediction_timeout
        self._pcm = bytearray()
        self._rate = None
        self._resampler = None
        self._pending = None
        self._in_turn = False
        self._closed = False

    async def supports_language(self, language):
        # No transcript or language code is required.
        return True

    async def unlikely_threshold(self, language):
        return self._detector.threshold

    async def backchannel_threshold(self, language):
        return None

    def push_audio(self, frame):
        if self._closed:
            return
        if frame.num_channels != 1:
            raise ValueError("Configure LiveKit for mono input audio")
        if frame.sample_rate != self._rate:
            self._rate = frame.sample_rate
            self._resampler = (None if self._rate == RATE else
                               rtc.AudioResampler(input_rate=self._rate, output_rate=RATE))
        frames = self._resampler.push(frame) if self._resampler else [frame]
        for item in frames:
            self._pcm.extend(item.data.cast("B"))
        # VAD announces speech after the first frames have already arrived.
        limit = 2 * RATE * 8 if self._in_turn else RATE  # 500 ms of pre-roll
        del self._pcm[:-limit]

    def on_start_of_user_speech(self, started_at, *, new_turn):
        self.cancel_inference()
        if new_turn:
            del self._pcm[:-RATE]
        self._in_turn = True

    def on_end_of_user_speech(self, ended_at):
        # A pause may be followed by more speech in the same turn.
        pass

    def on_start_of_agent_speech(self, started_at):
        pass

    def on_end_of_agent_speech(self, ended_at):
        pass

    def predict(self, chat_ctx=None):
        """Snapshot audio before yielding. LiveKit applies the timeout and delays."""
        if self._closed:
            raise RuntimeError("The stream is closed")
        self.cancel_inference()
        self._pending = asyncio.create_task(self._predict(bytes(self._pcm), time.time()))
        return self._pending

    async def _predict(self, pcm, started):
        detector = self._detector
        try:
            if not pcm:
                raise ValueError("No buffered audio")
            probability = await asyncio.get_running_loop().run_in_executor(
                detector._executor, score_pcm, detector._score, pcm
            )
        except Exception as exc:
            # LiveKit skips a cancelled prediction and uses its normal VAD delay.
            logging.getLogger(__name__).warning(
                "Jev turn prediction failed (%s), falling back to VAD", type(exc).__name__
            )
            raise asyncio.CancelledError from None
        logging.getLogger(__name__).debug("Jev turn completion: %.3f", probability)
        return TurnDetectionEvent(type="eot_prediction", end_of_turn_probability=probability,
                                  last_speaking_time=started, detection_delay=time.time() - started)

    def cancel_inference(self, *, timed_out=False):
        if self._pending is not None:
            self._pending.cancel()
            self._pending = None

    def flush(self, reason=None):
        self.cancel_inference()
        self._pcm.clear()
        self._resampler = self._rate = None
        self._in_turn = False

    def end_input(self):
        self.flush()
        self._closed = True

    async def aclose(self):
        self.end_input()
