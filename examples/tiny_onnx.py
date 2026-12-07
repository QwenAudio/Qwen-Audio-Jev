"""Run a Jev audio decision with the community Tiny ONNX runtime."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from qwen_audio_jev.hf_runner import digest_file
from qwen_audio_jev.protocol import bundle_for, normalize_request, response_for, stream_response_for


# Original Tiny HF exports 63057b78 and 7f2287fa share weights, tokenizer and mel filters.
TINY_BASE_RECEIPT = "06272070fb934bd781090aa51eb609f36605557d20a7a0ff9f4a4bd1129ee520"
TINY_PIPELINE_BASE_RECEIPT = "2e5551871de4fec145dc4a8c6782492d2b4afcf875c867e13f8b17957f62b530"
# All inference assets of community INT8 revision cd8c9050.
ONNX_ASSETS = {
    "decoder/decoder.onnx": "a6da4e0f5debe8bf90540807987268d4414ab3c836da8f30141aa90af8ef7145",
    "frontend/frontend.onnx": "92fb8bb11a9f2b439c30f2ab726f5e2c45743e007aab6ce7af1a94103222ffb2",
    "frontend/frontend.onnx.data": "25bb3666fa5cf9c8ecfa3817e093d1768719d8be0ff06743115acaffebe61f4d",
    "audio/audio.onnx": "8f4b04d49217827f75be3281fe05f6ea0bf1cd714e452aadba85da1f1881331f",
    "tokenizer.json": "9be6569ee3ccf50bee3b0eec9efa1dda36067cd03e49ab0cf07aad35e28f5574",
}
# ONNX MatMul uses hidden @ weight.T, followed by Add(heads.<task>.bias).
HEAD_LAYOUT = {"choice": ("val_2726", 64), "noul": ("val_2728", 1), "score": ("val_2730", 10)}


def verify_onnx_assets(model_dir):
    for name, expected in ONNX_ASSETS.items():
        if digest_file(model_dir / name) != expected:
            raise ValueError(f"The {Path(name).stem} does not match the pinned Tiny ONNX revision: {name}")


def head_initializers(spec):
    """Read the complete BF16 weight and bias from a native Tiny compact export."""
    import numpy as np
    from safetensors import SafetensorError, deserialize

    if spec["base_receipt_sha256"] not in (TINY_BASE_RECEIPT, TINY_PIPELINE_BASE_RECEIPT):
        raise ValueError("Decision head base receipt does not match the original Tiny ONNX source.")
    task = spec["task"]
    weight_name, rows = HEAD_LAYOUT[task]
    # Two BF16 tensors plus room for a normal safetensors header.
    limit = (1 << 20) + 2 * rows * (1024 + 1)
    with Path(spec["weights"]).open("rb") as stream:
        payload = stream.read(limit + 1)
    if len(payload) > limit or hashlib.sha256(payload).hexdigest() != spec["sha256"]:
        raise ValueError("Decision head size or SHA-256 mismatch.")
    try:
        tensors = dict(deserialize(payload))
    except SafetensorError as exc:
        raise ValueError("Invalid decision head safetensors file.") from exc
    prefix = f"jev_decision_head.{task}."
    if set(tensors) == {prefix + "weight", prefix + "bias"}:
        tensors = {key[len(prefix):]: tensor for key, tensor in tensors.items()}
    if set(tensors) != {"weight", "bias"}:
        raise ValueError("Expected exactly the selected decision head's weight and bias.")

    result = {}
    for suffix, shape, name in (("weight", [rows, 1024], weight_name),
                                ("bias", [rows], f"heads.{task}.bias")):
        tensor = tensors[suffix]
        if tensor["shape"] != shape or tensor["dtype"] != "BF16":
            raise ValueError(f"Incompatible decision head shape or dtype for {suffix}.")
        # BF16 is the upper 16 bits of IEEE float32. Safetensors stores little-endian bytes.
        bits = np.frombuffer(tensor["data"], dtype="<u2").astype(np.uint32) << 16
        values = bits.view(np.float32).reshape(shape)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite decision head {suffix}.")
        result[name] = np.ascontiguousarray(values.T)
    return result


def pipeline_with_initializers(model_dir, threads, arrays):
    import onnxruntime as ort
    from jev_onnx.onnx_session import AudioRunner, DecoderRunner, FrontendRunner, create_session
    from jev_onnx.pipeline import JevOnnxPipeline

    class AdaptedPipeline(JevOnnxPipeline):
        def __init__(self):
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            # ORT borrows these CPU buffers for the lifetime of the decoder.
            self.head_initializers = {k: ort.OrtValue.ortvalue_from_numpy(v) for k, v in arrays.items()}
            for name, value in self.head_initializers.items():
                options.add_initializer(name, value)
            self.frontend = FrontendRunner(create_session(model_dir / "frontend/frontend.onnx", threads))
            self.audio = AudioRunner(create_session(model_dir / "audio/audio.onnx", threads))
            session = ort.InferenceSession(str(model_dir / "decoder/decoder.onnx"), options,
                                           providers=["CPUExecutionProvider"])
            self.decoder = DecoderRunner(session)
            self.hidden_size = session.get_inputs()[1].shape[-1]

    return AdaptedPipeline()


def load_pipeline(model_dir, threads=4, decision_head=None):
    """Load the original or head-adapted CPU pipeline once for one or more requests."""
    if threads < 0:
        raise ValueError("--threads must be zero (runtime default) or a positive count.")
    if decision_head is None:
        from jev_onnx.pipeline import JevOnnxPipeline
        return JevOnnxPipeline(model_dir, threads=threads)
    from qwen_audio_jev.decision_head import read_descriptor

    arrays = head_initializers(read_descriptor(decision_head))
    verify_onnx_assets(model_dir)
    return pipeline_with_initializers(model_dir, threads, arrays)


def offline_tokens(bundle, lengths, encode, max_tokens):
    """Expand each numbered audio slot in the SDK prompt into its acoustic tokens."""
    system, user, _ = bundle["example"]["messages"]
    ids = encode(f"<|im_start|>system\n{system['content']}<|im_end|>\n")
    ids.extend(encode("<|im_start|>user\n"))
    content = user["content"]
    starts = []
    for index, length in enumerate(lengths):
        text, content = content.split(f"<|FUNAUDIO:{index}|>", 1)
        ids.extend(encode(text))
        starts.append(len(ids))
        ids.extend([0] * length)
    ids.extend(encode(content))
    if len(ids) > max_tokens:
        raise ValueError(f"The question and recordings exceed the {max_tokens}-token context.")
    return ids, starts


def predict_offline(pipeline, request, waveforms, model_dir):
    import numpy as np
    from jev_onnx.packing import run_blocks, splice_audio
    from jev_onnx.pipeline import MAX_TOKENS, probabilities
    from tokenizers import Tokenizer

    bundle = bundle_for(request)
    bundle["checkpoint"] = {"variant": "qwen-audio-3.1-jev-tiny"}
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    acoustic = [pipeline.encode(waveform) for waveform in waveforms]
    counts = [len(embedding) for embedding in acoustic]
    ids, starts = offline_tokens(bundle, counts, encode, MAX_TOKENS)
    input_ids = np.asarray([ids], dtype=np.int64)
    embeds, mask = splice_audio(input_ids, acoustic, starts, counts, pipeline.hidden_size)
    choice, noul, score, _ = run_blocks(pipeline.decoder, input_ids, embeds, mask,
                                        pipeline.decoder.empty_state())
    probs = probabilities(request["task"], len(request["criteria"]), choice[0, -1],
                          noul[0, -1], score[0, -1])
    return response_for(bundle, probs)


def run(request_file, model_dir, threads, decision_head=None):
    request = normalize_request(json.loads(request_file.read_text(encoding="utf-8")), request_file.parent)
    streaming = request.get("streaming", False)
    if streaming and request["audio_roles"] != ["input"]:
        raise ValueError("ONNX streaming accepts one recording with the input role.")
    if threads < 0:
        raise ValueError("--threads must be zero (runtime default) or a positive count.")

    from jev_onnx.pipeline import CHUNK_SAMPLES, load_waveform

    waveforms = []
    for path in request["audio"]:
        waveform = load_waveform(Path(path))
        if not len(waveform):
            raise ValueError(f"The recording contains no audio samples: {path}")
        # The pinned frontend reflect-pads each end of each recording by 200 samples.
        if not streaming and len(waveform) <= 200:
            raise ValueError(f"Whole-clip inference needs at least 201 samples at 16 kHz: {path}")
        waveforms.append(waveform)
    if not streaming:
        return predict_offline(load_pipeline(model_dir, threads, decision_head), request, waveforms, model_dir)

    from jev_onnx.questions import build_question_pack

    waveform = waveforms[0]
    if len(waveform) % CHUNK_SAMPLES and not request.get("pad_final_chunk"):
        raise ValueError("Partial 160 ms window at EOF. Set pad_final_chunk to true to include it.")
    pack = build_question_pack(
        request["task"], request["question"], request["criteria"],
        question_id=request["question_id"], score_values=request.get("score_values"), model_dir=model_dir,
    )
    pipeline = load_pipeline(model_dir, threads, decision_head)
    session = pipeline.stream(pack)
    probabilities = []
    for start in range(0, len(waveform), CHUNK_SAMPLES):
        probabilities.extend(session.push(waveform[start:start + CHUNK_SAMPLES]))
    probabilities.extend(session.finish())
    return stream_response_for(pack.bundle["streaming"], probabilities, len(waveform))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path, help="Jev request JSON with one or two local recordings")
    parser.add_argument("--model-dir", required=True, type=Path, help="Downloaded Tiny INT8 ONNX model")
    parser.add_argument("--threads", type=int, default=4, help="CPU inference threads (default: 4)")
    parser.add_argument("--decision-head", type=Path, help="FunASR or SDK compact decision-head.json")
    args = parser.parse_args()
    try:
        result = run(args.request, args.model_dir, args.threads, args.decision_head)
    except (ImportError, OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
