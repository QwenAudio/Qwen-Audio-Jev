"""Single-process HF inference. Checkpoints and model libraries load only on demand."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from .decision_head import read_descriptor
from .protocol import (bundle_for, normalize_request, validate_response, validation_report,
                       validate_stream_response)
from .variants import JEV, JEV_TINY, normalize_variant

PACKAGE_PARENT = Path(__file__).resolve().parents[1]
MODES = {"infer", "validate-only", "prepare-only", "check-inputs", "dry-run"}


def atomic_json(path, value):
    """Atomically write private run state, retaining previous versions if any."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name("." + path.name + ".lock").open("a") as lock:
        # Linux is the GPU target; leave CPU protocol/CLI import usable elsewhere.
        try:
            import fcntl
        except ImportError:
            fcntl = None
        if fcntl is not None:
            fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            backups = path.parent / "backups"
            backups.mkdir(exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            shutil.copy2(path, backups / (path.name + "." + stamp))
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".tmp.", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_export_receipt(checkpoint, *, required_files=None, expected_sha256=None):
    """Verify the optional v1 receipt, or a named subset of required files."""
    receipt = checkpoint / "HF_EXPORT_COMPLETE.json"
    if not receipt.exists():
        if expected_sha256 is not None:
            raise ValueError("Decision head requires its original base export receipt")
        return False
    raw = receipt.read_bytes()
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Decision head requires its original base export receipt")
    manifest = json.loads(raw)
    if manifest.get("status") != "PASS" or manifest.get("format") != "huggingface_qwen_audio_jev_v1":
        raise ValueError("Incomplete HF export")

    def verify(record):
        name = record["file"]
        if name == "README.md":
            return
        path = checkpoint / name
        if Path(name).name != name or path.stat().st_size != record["bytes"] or digest_file(path) != record["sha256"]:
            raise ValueError("HF export integrity check failed: " + name)

    records = manifest["files"]
    if required_files is not None:
        records = [record for record in records if record["file"] in required_files]
        missing = required_files - {record["file"] for record in records}
        if missing:
            raise ValueError("Base receipt does not cover " + ", ".join(sorted(missing)))
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(verify, records))
    return True


def inspect_hf_checkpoint(path, *, variant=None):
    if not path:
        raise ValueError("Provide --checkpoint/--ckpt or set JEV_CHECKPOINT to a HF Jev export")
    root = Path(path).expanduser().resolve()
    config_path = root / "config.json"
    if not config_path.is_file():
        raise ValueError("Provide a complete HF Jev directory containing config.json and safetensors")
    config = json.loads(config_path.read_bytes())
    if config.get("model_type") != "qwen_audio_jev":
        raise ValueError("This checkpoint is not a complete HF Jev model")
    actual_variant = normalize_variant(config.get("variant", "base"))
    if variant is not None and normalize_variant(variant) != actual_variant:
        raise ValueError(f"Requested Jev variant {variant}, but the checkpoint is {actual_variant}")
    text_config = config["text_config"]
    expected_type = "qwen3_5_moe_text" if actual_variant == JEV else "qwen3_5_text"
    if text_config.get("model_type", expected_type) != expected_type:
        raise ValueError(f"Incompatible language model configuration for Jev {actual_variant}")
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        mapping = json.loads(index_path.read_bytes())["weight_map"]
        files = sorted(set(mapping.values()))
    else:
        mapping, files = None, ["model.safetensors"]
    headers, stats = {}, []
    for name in files:
        file = root / name
        if Path(name).name != name or not name.endswith(".safetensors") or not file.is_file():
            raise ValueError("Incomplete HF checkpoint shard set")
        with file.open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            if not 0 < size <= 16 * 1024 * 1024 or size + 8 > file.stat().st_size:
                raise ValueError("Invalid safetensors header")
            header = json.loads(stream.read(size))
        for key, value in header.items():
            if key != "__metadata__":
                if key in headers or mapping is not None and mapping.get(key) != name:
                    raise ValueError("Inconsistent HF weight index")
                headers[key] = value
        stats.append((name, file.stat().st_size, file.stat().st_mtime_ns))
    if mapping is not None and set(mapping) != set(headers):
        raise ValueError("HF index contains missing parameters")
    if any("lm_head" in name.split(".") or name.startswith(("output_layer.", "language_model.output_layer."))
           for name in headers):
        raise ValueError("Jev requires a decision-only HF checkpoint without an AR output head")
    hidden = text_config["hidden_size"]
    for name, width in (("choice", config.get("max_choice_options", 64)), ("noul", 1),
                        ("score", config.get("max_score_levels", 10))):
        for suffix, shape in (("weight", [width, hidden]), ("bias", [width])):
            tensor = headers.get(f"jev_decision_head.{name}.{suffix}", {})
            if tensor.get("shape") != shape:
                raise ValueError("HF checkpoint has missing or incompatible decision heads")
    if not any(key.startswith("audio_encoder.") for key in headers):
        raise ValueError("HF checkpoint is missing the audio encoder")
    for file in [config_path, index_path, root / "HF_EXPORT_COMPLETE.json"]:
        if file.exists():
            stats.append((file.name, file.stat().st_size, file.stat().st_mtime_ns))
    return {"path": str(root), "format": "huggingface-safetensors", "shards": len(files),
            "variant": actual_variant, "tensors": len(headers),
            "stat_sha256": hashlib.sha256(repr(stats).encode()).hexdigest()}


class JevModel:
    """HF-only runner with isolated single-request and resident batch workers."""
    def __init__(self, checkpoint=None, *, variant=None, work_dir=None, gpus=1, seq_length=2048, decision_head=None):
        if gpus not in (0, 1):
            raise ValueError("Use gpus=0 for Tiny CPU inference or gpus=1 for single-GPU inference")
        if seq_length not in (2048, 4096, 8192):
            raise ValueError("Unsupported sequence length")
        self.checkpoint = str(checkpoint or os.environ.get("JEV_CHECKPOINT", ""))
        self.decision_head = decision_head
        self.variant = normalize_variant(variant) if variant is not None else None
        work_dir = work_dir or os.environ.get("JEV_WORK_DIR")
        if work_dir is None:
            checkout = PACKAGE_PARENT.parent
            if PACKAGE_PARENT.name == "src" and (checkout / "pyproject.toml").is_file():
                work_dir = checkout / "runs"
            else:
                work_dir = tempfile.gettempdir()
        self.work_dir = Path(work_dir)
        self.gpus, self.seq_length = gpus, seq_length

    def preflight(self, mode="infer"):
        if mode == "validate-only":
            return None
        checkpoint = inspect_hf_checkpoint(self.checkpoint, variant=self.variant)
        if self.gpus == 0 and checkpoint["variant"] != JEV_TINY:
            raise ValueError("CPU inference requires a Jev-Tiny checkpoint")
        if self.decision_head is not None:
            checkpoint["decision_head"] = read_descriptor(self.decision_head)
        return checkpoint

    def infer(self, request, *, base_dir=None, mode="infer"):
        return self.run_request(normalize_request(request, base_dir), mode=mode)

    def predict(self, *, audio, question, task, criteria=None, question_id="q1", audio_roles=None,
                score_values=None, mode="infer", streaming=False, pad_final_chunk=False):
        request = {"audio": audio, "question": question, "task": task, "question_id": question_id}
        request.update(streaming=streaming, pad_final_chunk=pad_final_chunk)
        for name, value in (("criteria", criteria), ("audio_roles", audio_roles), ("score_values", score_values)):
            if value is not None:
                request[name] = value
        return self.infer(request, mode=mode)

    def prepare(self, request, *, checkpoint=None):
        if checkpoint is None:
            checkpoint = self.preflight()
        if request.get("streaming") and checkpoint["variant"] != JEV_TINY:
            raise ValueError("Streaming requires Qwen-Audio-3.1-Jev-Tiny trained with <decide_streaming>")
        data = bundle_for(request)
        data.update(simple_request=request, checkpoint=checkpoint, max_length=self.seq_length, gpus=self.gpus)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        run = Path(tempfile.mkdtemp(prefix="request_", dir=self.work_dir)).resolve()
        os.chmod(run, 0o700)
        atomic_json(run / "request.json", data)
        return run, data

    def run_request(self, request, *, mode="infer"):
        if mode not in MODES:
            raise ValueError("Unknown execution mode: " + str(mode))
        request = normalize_request(request)
        if mode == "validate-only":
            return validation_report(request)
        run, data = self.prepare(request)
        if mode == "prepare-only":
            return {"status": "PREPARED", "backend": "huggingface", "run_dir": str(run),
                    "variant": data["checkpoint"]["variant"],
                    "task": request["task"], "question_id": request["question_id"],
                    "audio_count": len(request["audio"]), "checkpoint_format": data["checkpoint"]["format"]}
        if mode == "dry-run":
            return {"status": "DRY_RUN_PASS", "backend": "huggingface", "run_dir": str(run),
                    "variant": data["checkpoint"]["variant"],
                    "checks": {"single_gpu_only": self.gpus == 1, "native_hf_model": True, "distributed_launcher": False}}
        env = self._worker_env(inference=mode == "infer")
        command = [sys.executable, "-m", "qwen_audio_jev.hf.worker", "--bundle", str(run / "request.json"),
                   "--mode", mode]
        with (run / "runtime.log").open("w") as log:
            result = subprocess.run(command, cwd=run, env=env, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"HF backend exited with code {result.returncode}; inspect {run / 'runtime.log'}")
        if mode == "check-inputs":
            return json.loads((run / "input_check.json").read_bytes())
        validate = validate_stream_response if request.get("streaming") else validate_response
        return validate(data, json.loads((run / "response.json").read_bytes()))

    def _worker_env(self, *, inference):
        if inference and self.gpus == 1:
            import torch
            if torch.cuda.device_count() != 1:
                raise ValueError("Expected exactly 1 visible GPU; set CUDA_VISIBLE_DEVICES")
        env = dict(os.environ)
        if self.gpus == 0:
            env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONPATH"] = str(PACKAGE_PARENT)
        env["HF_HUB_OFFLINE"] = env["TRANSFORMERS_OFFLINE"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"
        return env

    def infer_batch(self, requests, *, base_dir=None):
        """Run an ordered sequence of requests with one HF model and processor."""
        if isinstance(requests, dict):
            raise ValueError("infer_batch expects a sequence of request objects")
        normalized = [normalize_request(request, base_dir) for request in requests]
        if not normalized:
            return []
        return list(self._batch_responses(normalized, self.preflight()))

    def _batch_responses(self, requests, checkpoint):
        """Yield validated responses in order, keeping model state in one child."""
        env = self._worker_env(inference=True)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        batch = Path(tempfile.mkdtemp(prefix="batch_", dir=self.work_dir)).resolve()
        command = [sys.executable, "-m", "qwen_audio_jev.hf.worker", "--batch"]
        with (batch / "runtime.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=batch, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=log, text=True, encoding="utf-8")
            try:
                for request in requests:
                    run, data = self.prepare(request, checkpoint=checkpoint)
                    try:
                        process.stdin.write(json.dumps(str(run / "request.json")) + "\n")
                        process.stdin.flush()
                    except BrokenPipeError:
                        pass
                    for message in process.stdout:
                        if message.rstrip() == "JEV_BATCH_RECORD_DONE":
                            break
                        log.write(message)
                    else:
                        raise RuntimeError(f"HF batch worker exited with code {process.wait()}; "
                                           f"inspect {run / 'runtime.log'} and {batch / 'runtime.log'}")
                    validate = validate_stream_response if request.get("streaming") else validate_response
                    yield validate(data, json.loads((run / "response.json").read_bytes()))
            finally:
                if sys.exc_info()[0] is not None and process.poll() is None:
                    process.terminate()
                with suppress(BrokenPipeError):
                    process.stdin.close()
                process.stdout.close()
                process.wait()
