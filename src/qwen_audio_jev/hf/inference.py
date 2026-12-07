"""Device selection and model loading for native inference."""
import torch

from .modeling_jev import JevForAudioDecision
from ..variants import JEV_TINY


def inference_device(gpus, variant):
    if gpus not in (0, 1) or torch.distributed.is_initialized():
        raise RuntimeError("HF inference requires a single process with zero or one GPU")
    if gpus == 0:
        if variant != JEV_TINY:
            raise ValueError("CPU inference requires a Jev-Tiny checkpoint")
        return "cpu"
    if torch.cuda.device_count() != 1 or not torch.cuda.is_available():
        raise RuntimeError("HF Jev GPU inference requires one visible GPU")
    return "cuda:0"


def load_inference_model(checkpoint, device, *, decision_head=None):
    if decision_head is not None:
        from ..decision_head import verified_tensors
        tensors = verified_tensors(checkpoint, decision_head)
    model = JevForAudioDecision.from_pretrained(
        checkpoint, dtype=torch.float32 if device == "cpu" else torch.bfloat16,
        device_map={"": device}, local_files_only=True, attn_implementation="sdpa",
    )
    if decision_head is not None:
        getattr(model.jev_decision_head, decision_head["task"]).load_state_dict(tensors, strict=True)
    return model
