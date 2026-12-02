"""Run local Jev requests through the FunASR AutoModelVLLM engine."""

import os
from threading import Lock

from .hf_runner import inspect_hf_checkpoint
from .protocol import normalize_request
from .variants import JEV_TINY, normalize_variant


class JevVLLMModel:
    """Reuse one FunASR engine for single and batched audio decisions."""

    def __init__(self, checkpoint=None, *, variant=None, seq_length=2048, **engine_kwargs):
        self.checkpoint = str(checkpoint or os.environ.get("JEV_CHECKPOINT", ""))
        self.variant = normalize_variant(variant) if variant is not None else None
        if isinstance(seq_length, bool) or not isinstance(seq_length, int) or seq_length < 1:
            raise ValueError("seq_length must be a positive integer")
        self.seq_length = seq_length
        self.engine_kwargs = engine_kwargs
        self._checkpoint_info = None
        self._engine = None
        self._engine_lock = Lock()

    def infer(self, request, *, base_dir=None):
        """Return the official response for one request."""
        return self.infer_batch([request], base_dir=base_dir)[0]

    def infer_batch(self, requests, *, base_dir=None):
        """Submit an ordered batch to the model-specific FunASR engine."""
        if isinstance(requests, dict):
            raise ValueError("infer_batch expects a sequence of request objects")
        requests = [normalize_request(request, base_dir) for request in requests]
        if not requests:
            return []

        with self._engine_lock:
            self._load_engine(streaming=any(r.get("streaming") for r in requests))
            rows = self._engine.generate(inputs=requests)
        return [row["decision"] for row in rows]

    def _load_engine(self, *, streaming):
        if self._checkpoint_info is None:
            self._checkpoint_info = inspect_hf_checkpoint(self.checkpoint, variant=self.variant)
        if self._checkpoint_info["variant"] != JEV_TINY and streaming:
            raise ValueError("Streaming requires the Qwen-Audio-3.1-Jev-Tiny checkpoint")
        if self._engine is None:
            try:
                from funasr.auto.auto_model_vllm import AutoModelVLLM
            except ModuleNotFoundError as exc:
                if (exc.name or "").split(".")[0] != "funasr":
                    raise
                raise ImportError("Install FunASR with Jev support as described in docs/vllm.md") from exc
            self._engine = AutoModelVLLM(
                model=self._checkpoint_info["path"], max_model_len=self.seq_length, **self.engine_kwargs
            )

    def streaming_session(self, **question):
        """Open a resident Jev-Tiny native vLLM session for incoming waveform packets."""
        if self.engine_kwargs.get("jev_precision", "reference") != "native":
            raise ValueError("Live vLLM sessions require jev_precision='native'")
        with self._engine_lock:
            self._load_engine(streaming=True)
            if not hasattr(self._engine, "streaming_session"):
                raise RuntimeError("Install FunASR with Jev-Tiny live vLLM session support")
            return self._engine.streaming_session(**question)
