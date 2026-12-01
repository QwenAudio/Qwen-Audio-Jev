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
            if self._checkpoint_info is None:
                self._checkpoint_info = inspect_hf_checkpoint(self.checkpoint, variant=self.variant)
            if self._checkpoint_info["variant"] != JEV_TINY and any(r.get("streaming") for r in requests):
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
            rows = self._engine.generate(inputs=requests)
        return [row["decision"] for row in rows]
