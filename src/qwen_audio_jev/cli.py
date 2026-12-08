"""Single-request and sequential JSONL inference command line interface."""

import argparse
import codecs
from contextlib import closing, nullcontext
import json
import os
from pathlib import Path
import sys

from .protocol import normalize_request
from .hf_runner import JevModel
from .variants import VARIANTS, normalize_variant
from .vllm_runner import JevVLLMModel


def parser():
    result = argparse.ArgumentParser(
        description="Qwen-Audio-Jev audio decisions: Choice / Noul / Score.",
        epilog="HF and vLLM batches process requests in order with one resident model.")
    source = result.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="One simple request JSON; audio paths are relative to this file")
    source.add_argument("--batch", type=Path, help="JSONL requests; requires --output")
    result.add_argument("--backend", choices=["hf", "vllm"], default="hf", help="Inference backend (default: hf)")
    result.add_argument("--vllm-precision", choices=["reference", "native"],
                        help="Use release-compatible arithmetic (default) or optimized vLLM kernels")
    result.add_argument("--gpu-memory-utilization", type=float,
                        help="Fraction of GPU memory available to the vLLM engine (0 < value <= 1)")
    result.add_argument("--task", choices=["choice", "noul", "score"])
    result.add_argument("--question", help="Natural-language question; refer to audio_0/audio_1 when necessary")
    result.add_argument("--criteria", "--range", dest="criteria", help="JSON options/ordered levels; Noul defaults to [0,1]")
    result.add_argument("--score-values", help="JSON numerical values for Score levels, e.g. [1,2,3,4,5]; adds mapped_score")
    result.add_argument("--audio", nargs="+", help="1–2 local audio file paths")
    result.add_argument("--audio-roles", nargs="+", choices=["input", "reference", "comparison"])
    result.add_argument("--question-id", help="Response question ID; defaults to q1")
    result.add_argument("--streaming", action="store_true", default=None,
                        help="Qwen-Audio-3.1-Jev-Tiny streaming: one decision per 160 ms audio chunk")
    result.add_argument("--pad-final-chunk", action="store_true", default=None,
                        help="Explicitly zero-pad a final partial streaming chunk")
    result.add_argument("--checkpoint", "--ckpt", type=Path,
                        help="Complete HF Jev weight directory; alternatively set JEV_CHECKPOINT")
    result.add_argument("--decision-head", type=Path, help="Apply a local head descriptor to its exact HF base export")
    result.add_argument("--variant", type=normalize_variant, choices=VARIANTS,
                        help="Expected Jev variant; defaults to the checkpoint configuration")
    result.add_argument("--work-dir", type=Path, help="Private run artifacts; defaults to JEV_WORK_DIR, checkout/runs, or the system temporary directory")
    result.add_argument("--gpus", type=int, choices=[0, 1], default=1,
                        help="0: HF Jev-Tiny on CPU (float32); 1: one visible CUDA GPU (default)")
    result.add_argument("--seq-length", type=int, choices=[2048, 4096, 8192], default=2048)
    result.add_argument("--output", type=Path, help="New JSON/JSONL output; existing files are never overwritten")
    mode = result.add_mutually_exclusive_group()
    mode.add_argument("--validate-only", action="store_true",
                      help="Protocol/local-path check only; no checkpoint, runtime, torch or GPU required")
    mode.add_argument("--prepare-only", action="store_true", help="Validate trusted checkpoint and prepare runtime files; no GPU worker")
    mode.add_argument("--check-inputs", action="store_true", help="Check actual tokenizer/audio frontend on CPU; runtime required")
    mode.add_argument("--dry-run", action="store_true", help="Check assembled backend arguments; no GPU worker")
    return result


def _unique_json_object(pairs):
    """Reject duplicate fields before dict construction loses a candidate or request value."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def load_request(path):
    path = Path(path).expanduser().resolve()
    try:
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_json_object)
        return normalize_request(value, path.parent)
    except Exception as error:
        raise ValueError(f"{path}: {error}") from error


def load_batch(path):
    """Read/validate the whole file before any worker or output file is created."""
    path = Path(path).expanduser().resolve()
    requests = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line, object_pairs_hook=_unique_json_object)
                request = normalize_request(value, path.parent)
            except Exception as error:
                qid = value.get("question_id", "q1") if "value" in locals() and isinstance(value, dict) else "?"
                raise ValueError(f"{path}: line {number} (question_id={qid!r}): {error}") from error
            requests.append((number, request))
            # Do not carry an earlier record's ID into a JSON parse error.
            del value
    if not requests:
        raise ValueError(f"{path}: batch contains no requests")
    return requests


def _mode(args):
    for name in ["validate_only", "prepare_only", "check_inputs", "dry_run"]:
        if getattr(args, name):
            return name.replace("_", "-")
    return "infer"


def _ensure_new_output(path, checkpoint=None):
    if path is None:
        return None
    path = path.expanduser().resolve()
    if path.exists():
        raise ValueError(f"--output already exists; choose a new file: {path}")
    if checkpoint:
        source = Path(checkpoint).expanduser().resolve()
        if path == source or source in path.parents:
            raise ValueError("--output must not write inside the source checkpoint directory")
    return path


def _write_result(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    # O_EXCL protects both existing output and racing concurrent invocations.
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _print_json(value, *, indent=None):
    # Escape non-ASCII text for legacy pipes and redirected consoles.
    encoding = getattr(sys.stdout, "encoding", None)
    ascii_only = bool(encoding and codecs.lookup(encoding).name != "utf-8")
    print(json.dumps(value, ensure_ascii=ascii_only, indent=indent, allow_nan=False))


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        direct = any(value is not None for value in
                     [args.task, args.question, args.criteria, args.audio, args.audio_roles, args.question_id,
                      args.score_values, args.streaming, args.pad_final_chunk])
        if (args.input or args.batch) and direct:
            raise ValueError("Use --input/--batch OR request flags, not both")
        if args.batch and args.output is None:
            raise ValueError("--batch requires --output with a new JSONL filename")
        mode = _mode(args)
        if args.gpus == 0 and args.backend == "vllm":
            raise ValueError("CPU inference requires the HF backend")
        if args.decision_head and args.backend != "hf":
            raise ValueError("--decision-head requires --backend hf")
        use_vllm = args.backend == "vllm" and mode == "infer"
        if args.backend == "vllm" and mode not in ("infer", "validate-only"):
            raise ValueError("The vLLM backend supports inference and --validate-only")
        if use_vllm and args.work_dir is not None:
            raise ValueError("--work-dir selects the HF worker directory; use --output with vLLM")
        engine_args = {}
        if args.vllm_precision is not None:
            if args.backend != "vllm":
                raise ValueError("--vllm-precision requires --backend vllm")
            engine_args["jev_precision"] = args.vllm_precision
        if args.gpu_memory_utilization is not None:
            if args.backend != "vllm" or not 0 < args.gpu_memory_utilization <= 1:
                raise ValueError("--gpu-memory-utilization requires --backend vllm and a value in (0, 1]")
            engine_args["gpu_memory_utilization"] = args.gpu_memory_utilization
        if use_vllm:
            model = JevVLLMModel(args.checkpoint, variant=args.variant, seq_length=args.seq_length, **engine_args)
        else:
            model = JevModel(args.checkpoint, variant=args.variant, work_dir=args.work_dir,
                             gpus=args.gpus, seq_length=args.seq_length, decision_head=args.decision_head)
        output = _ensure_new_output(args.output, model.checkpoint)
        if args.batch:
            requests = load_batch(args.batch)
            rows = [request for _, request in requests]
            if use_vllm:
                results = nullcontext(iter(model.infer_batch(rows)))
            else:
                checkpoint = model.preflight(mode)
                if mode == "infer":
                    results = closing(model._batch_responses(rows, checkpoint))
                else:
                    results = closing(model.run_request(request, mode=mode) for request in rows)
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("x", encoding="utf-8") as stream, results as responses:
                for number, request in requests:
                    try:
                        response = next(responses)
                    except Exception as error:
                        raise RuntimeError(f"Batch line {number} "
                                           f"(question_id={request['question_id']!r}): {error}. "
                                           f"Completed records, if any: {output}") from error
                    record = {"line": number, "question_id": request["question_id"], "response": response}
                    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
            _print_json({"status": "BATCH_COMPLETE", "mode": mode,
                         "requests": len(requests), "output": str(output)})
            return 0
        if args.input:
            request = load_request(args.input)
        else:
            if args.task is None or args.question is None or args.audio is None:
                raise ValueError("Provide --input FILE, --batch FILE, or --task/--question/--audio; see --help")
            data = {"task": args.task, "question": args.question, "audio": args.audio,
                    "question_id": args.question_id or "q1"}
            if args.streaming is not None:
                data["streaming"] = args.streaming
            if args.pad_final_chunk is not None:
                data["pad_final_chunk"] = args.pad_final_chunk
            if args.criteria is not None:
                try:
                    data["criteria"] = json.loads(args.criteria, object_pairs_hook=_unique_json_object)
                except json.JSONDecodeError as error:
                    raise ValueError("--criteria/--range must be valid JSON") from error
            if args.audio_roles is not None:
                data["audio_roles"] = args.audio_roles
            if args.score_values is not None:
                try:
                    data["score_values"] = json.loads(args.score_values)
                except json.JSONDecodeError as error:
                    raise ValueError("--score-values must be valid JSON") from error
            request = normalize_request(data)
        result = model.infer(request) if use_vllm else model.run_request(request, mode=mode)
        if output is not None:
            _write_result(output, result)
        _print_json(result, indent=2)
        return 0
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
