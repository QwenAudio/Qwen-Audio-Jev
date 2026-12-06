"""Run one native HF Jev inference request."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

import torch
import transformers

from qwen_audio_jev.hf import JevForAudioDecision
from qwen_audio_jev.hf.processing_jev import JevProcessor
from qwen_audio_jev.hf_runner import atomic_json, digest_file, inspect_hf_checkpoint
from qwen_audio_jev.protocol import response_for, stream_response_for
from qwen_audio_jev.variants import JEV_TINY


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--mode", choices=["infer", "check-inputs"], default="infer")
    args = parser.parse_args()
    data = json.loads(args.bundle.read_text())
    checkpoint = Path(data["checkpoint"]["path"])
    inspected = inspect_hf_checkpoint(checkpoint, variant=data["checkpoint"].get("variant"))
    if inspected["stat_sha256"] != data["checkpoint"]["stat_sha256"]:
        raise ValueError("HF checkpoint changed during request preparation")
    processor = JevProcessor.from_pretrained(checkpoint, max_length=data["max_length"])
    streaming = data["simple_request"].get("streaming", False)
    samples = None
    if streaming:
        if inspected["variant"] != JEV_TINY:
            raise ValueError("Streaming requires a Qwen-Audio-3.1-Jev-Tiny checkpoint trained for streaming")
        from .streaming_jev import streaming_inputs
        inputs, samples = streaming_inputs(processor, data["simple_request"],
                                          pad_final_chunk=data["simple_request"].get("pad_final_chunk", False))
    else:
        inputs = processor(data["simple_request"])
    question = data["request"]["questions"][data["question_id"]]
    if args.mode == "check-inputs":
        atomic_json(args.bundle.parent / "input_check.json", {
            "status": "INPUT_CHECK_PASS", "backend": "huggingface", "task": question["type"],
            "variant": inspected["variant"],
            "audio_count": len(inputs["speech"]), "sequence_tokens": inputs["input_ids"].numel(),
            "streaming": streaming,
            "decision_position": inputs.get("decision_position"),
            "decision_positions": inputs.get("decision_positions"),
            "audio_feature_shapes": [list(value.shape) for value in inputs["speech"]]})
        return
    gpus = data.get("gpus", 1)
    if gpus not in (0, 1) or torch.distributed.is_initialized():
        raise RuntimeError("HF inference requires a single process with zero or one GPU")
    if gpus == 0 and inspected["variant"] != JEV_TINY:
        raise ValueError("CPU inference requires a Jev-Tiny checkpoint")
    if gpus == 1 and (torch.cuda.device_count() != 1 or not torch.cuda.is_available()):
        raise RuntimeError("HF Jev GPU inference requires one visible GPU")
    device = "cuda:0" if gpus else "cpu"
    receipt = checkpoint / "HF_EXPORT_COMPLETE.json"
    if receipt.exists():
        manifest = json.loads(receipt.read_text())
        if manifest.get("status") != "PASS" or manifest.get("format") != "huggingface_qwen_audio_jev_v1":
            raise ValueError("Incomplete HF export")
        def verify(record):
            path = checkpoint / record["file"]
            if Path(record["file"]).name != record["file"] or path.stat().st_size != record["bytes"] or digest_file(path) != record["sha256"]:
                raise ValueError("HF export integrity check failed: " + record["file"])
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(verify, manifest["files"]))
        print("JEV_HF_EXPORT_SHA256_VERIFIED", flush=True)
    started = time.monotonic()
    model = JevForAudioDecision.from_pretrained(checkpoint, dtype=torch.bfloat16 if gpus else torch.float32,
                                               device_map={"": device}, local_files_only=True,
                                               attn_implementation="sdpa")
    print("JEV_HF_MODEL_LOADED", type(model).__name__, "transformers=" + transformers.__version__,
          "parameters=" + str(sum(p.numel() for p in model.parameters())), flush=True)
    with torch.inference_mode():
        output = model(**inputs.to(device))
    if streaming:
        from .streaming_jev import probabilities_for
        probabilities = probabilities_for(output, question["type"], len(question["criteria"]), streaming=True)
    elif question["type"] == "noul":
        probabilities = output.noul_logits[0].float().sigmoid().item()
    else:
        logits = output.choice_logits if question["type"] == "choice" else output.score_logits
        probabilities = logits[0, :len(question["criteria"])].float().softmax(-1).tolist()
    forbidden = [name for name in sys.modules if name.split(".")[0] in {"megatron", "transformer_engine"}]
    if forbidden or torch.distributed.is_initialized():
        raise RuntimeError("HF inference imported a legacy model runtime: " + str(forbidden))
    response = stream_response_for(data, probabilities, samples) if streaming else response_for(data, probabilities)
    atomic_json(args.bundle.parent / "response.json", response)
    print(json.dumps({"status": "HF_INFERENCE_PASS", "backend": "huggingface", "gpu_count": gpus,
                      "distributed_initialized": False, "legacy_model_imports": forbidden,
                      "elapsed_seconds": round(time.monotonic() - started, 3),
                      "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3) if gpus else 0,
                      "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3) if gpus else 0}), flush=True)


if __name__ == "__main__":
    main()
