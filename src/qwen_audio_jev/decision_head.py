"""Apply a two-tensor Jev head to the exact HF export used during training."""
import hashlib
import json
import math
from pathlib import Path
import re


def read_descriptor(path):
    """Resolve a portable JSON descriptor without importing the inference runtime."""
    path = Path(path).expanduser().absolute()
    spec = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or set(spec) != {"task", "weights", "sha256", "base_receipt_sha256"}:
        raise ValueError("Expected task, weights, sha256 and base_receipt_sha256 in decision head descriptor")
    if spec["task"] not in ("choice", "noul", "score"):
        raise ValueError("Unknown decision head task")
    name = spec["weights"]
    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9._-]+\.safetensors", name):
        raise ValueError("Decision head weights must name a sibling .safetensors file")
    for key in ("sha256", "base_receipt_sha256"):
        if not isinstance(spec[key], str) or not re.fullmatch(r"[a-f0-9]{64}", spec[key]):
            raise ValueError("Invalid decision head SHA-256 for " + key)
    weights = path.with_name(name)
    # A project alias may point to a Hub snapshot that links both siblings
    # to content-addressed blobs. Check each directory before following its link.
    seen = set()
    while path.is_symlink() and not (weights.exists() or weights.is_symlink()):
        link = path.parent.resolve() / path.name
        if link in seen or len(seen) >= 64:
            raise ValueError("Decision head descriptor symlink chain is cyclic or too long")
        seen.add(link)
        path = path.parent / path.readlink()
        weights = path.with_name(name)
    spec["weights"] = str(weights)
    return spec


def verified_tensors(checkpoint, spec):
    """Return both parameters only after verifying the base, bytes, keys, shapes and dtypes."""
    from safetensors import safe_open
    from safetensors.torch import load
    import torch
    from .hf_runner import verify_export_receipt

    checkpoint = Path(checkpoint)
    index = checkpoint / "model.safetensors.index.json"
    if index.exists() and (checkpoint / "model.safetensors").exists():
        raise ValueError("Base contains both single-file and sharded safetensors layouts")
    mapping = json.loads(index.read_bytes())["weight_map"] if index.exists() else None
    shards = {"model.safetensors"} if mapping is None else {index.name, *mapping.values()}
    required = {"config.json", "mel_filters.npz", "tokenizer.json", "tokenizer_config.json", *shards}
    for name in ("vocab.json", "merges.txt", "added_tokens.json", "special_tokens_map.json"):
        if (checkpoint / name).exists():
            required.add(name)
    verify_export_receipt(checkpoint, required_files=required, expected_sha256=spec["base_receipt_sha256"])

    prefix = "jev_decision_head." + spec["task"] + "."
    expected = {}
    for suffix in ("weight", "bias"):
        key = prefix + suffix
        shard = mapping[key] if mapping is not None else "model.safetensors"
        with safe_open(checkpoint / shard, framework="pt", device="cpu") as archive:
            saved = archive.get_slice(key)
            expected[suffix] = (saved.get_shape(), saved.get_dtype())
    # A normal header is a few hundred bytes. Bound the read before deserialization.
    limit = (1 << 20) + sum(math.prod(shape) * 8 for shape, _ in expected.values())
    with Path(spec["weights"]).open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit or hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError("Decision head size or SHA-256 mismatch")
    tensors = load(data)
    if set(tensors) == {prefix + suffix for suffix in expected}:
        tensors = {suffix: tensors[prefix + suffix] for suffix in expected}
    if set(tensors) != set(expected):
        raise ValueError("Expected exactly the selected decision head's weight and bias")
    dtypes = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64}
    for suffix, (shape, dtype) in expected.items():
        tensor = tensors[suffix]
        if list(tensor.shape) != shape or tensor.dtype != dtypes.get(dtype) or not tensor.isfinite().all():
            raise ValueError("Incompatible decision head shape, dtype or values for " + suffix)
    return tensors
