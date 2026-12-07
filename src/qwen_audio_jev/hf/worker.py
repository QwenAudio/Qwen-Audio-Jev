"""Run native HF Jev requests in an isolated process."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import json
from pathlib import Path
import sys
import time
import traceback

import torch
import transformers

from qwen_audio_jev.hf.inference import inference_device, load_inference_model
from qwen_audio_jev.hf.processing_jev import JevProcessor
from qwen_audio_jev.hf.streaming_jev import probabilities_for, streaming_inputs
from qwen_audio_jev.hf_runner import atomic_json, inspect_hf_checkpoint, verify_export_receipt
from qwen_audio_jev.protocol import response_for, stream_response_for
from qwen_audio_jev.variants import JEV_TINY


class InferenceWorker:
    def __init__(self, data):
        self.checkpoint = Path(data["checkpoint"]["path"])
        self.inspected = inspect_hf_checkpoint(self.checkpoint, variant=data["checkpoint"].get("variant"))
        if self.inspected["stat_sha256"] != data["checkpoint"]["stat_sha256"]:
            raise ValueError("HF checkpoint changed during request preparation")
        self.head = data["checkpoint"].get("decision_head")
        self.gpus = data.get("gpus", 1)
        self.processor = JevProcessor.from_pretrained(self.checkpoint, max_length=data["max_length"])
        self.model = None

    def run(self, data, directory, mode):
        request = data["simple_request"]
        streaming = request.get("streaming", False)
        samples = None
        if streaming:
            if self.inspected["variant"] != JEV_TINY:
                raise ValueError("Streaming requires a Qwen-Audio-3.1-Jev-Tiny checkpoint trained for streaming")
            inputs, samples = streaming_inputs(self.processor, request,
                                              pad_final_chunk=request.get("pad_final_chunk", False))
        else:
            inputs = self.processor(request)
        question = data["request"]["questions"][data["question_id"]]
        if mode == "check-inputs":
            if self.head is not None:
                from ..decision_head import verified_tensors
                verified_tensors(self.checkpoint, self.head)
            atomic_json(directory / "input_check.json", {
                "status": "INPUT_CHECK_PASS", "backend": "huggingface", "task": question["type"],
                "variant": self.inspected["variant"], "audio_count": len(inputs["speech"]),
                "sequence_tokens": inputs["input_ids"].numel(), "streaming": streaming,
                "decision_position": inputs.get("decision_position"),
                "decision_positions": inputs.get("decision_positions"),
                "audio_feature_shapes": [list(value.shape) for value in inputs["speech"]]})
            return
        started = time.monotonic()
        if self.model is None:
            self.device = inference_device(self.gpus, self.inspected["variant"])
            if self.head is None and verify_export_receipt(self.checkpoint):
                print("JEV_HF_EXPORT_SHA256_VERIFIED", flush=True)
            self.model = load_inference_model(self.checkpoint, self.device, decision_head=self.head)
            print("JEV_HF_MODEL_LOADED", type(self.model).__name__, "transformers=" + transformers.__version__,
                  "parameters=" + str(sum(p.numel() for p in self.model.parameters())), flush=True)
        with torch.inference_mode():
            output = self.model(**inputs.to(self.device))
        probabilities = probabilities_for(output, question["type"], len(question["criteria"]), streaming=streaming)
        forbidden = [name for name in sys.modules if name.split(".")[0] in {"megatron", "transformer_engine"}]
        if forbidden or torch.distributed.is_initialized():
            raise RuntimeError("HF inference imported a legacy model runtime: " + str(forbidden))
        response = stream_response_for(data, probabilities, samples) if streaming else response_for(data, probabilities)
        atomic_json(directory / "response.json", response)
        print(json.dumps({"status": "HF_INFERENCE_PASS", "backend": "huggingface", "gpu_count": self.gpus,
                          "distributed_initialized": False, "legacy_model_imports": forbidden,
                          "elapsed_seconds": round(time.monotonic() - started, 3),
                          "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3) if self.gpus else 0,
                          "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3) if self.gpus else 0}),
              flush=True)


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--bundle", type=Path)
    source.add_argument("--batch", action="store_true")
    parser.add_argument("--mode", choices=["infer", "check-inputs"], default="infer")
    args = parser.parse_args()
    if args.bundle:
        data = json.loads(args.bundle.read_bytes())
        InferenceWorker(data).run(data, args.bundle.parent, args.mode)
        return
    worker = None
    for line in sys.stdin:
        bundle = Path(json.loads(line))
        with (bundle.parent / "runtime.log").open("w", encoding="utf-8") as log, redirect_stdout(log), redirect_stderr(log):
            try:
                data = json.loads(bundle.read_bytes())
                if worker is None:
                    worker = InferenceWorker(data)
                worker.run(data, bundle.parent, args.mode)
            except Exception:
                traceback.print_exc(file=log)
                return 1
        print("JEV_BATCH_RECORD_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
