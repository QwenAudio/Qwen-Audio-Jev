"""Run a Jev audio decision with the community Tiny ONNX runtime."""

import argparse
import json
from pathlib import Path
import subprocess

from qwen_audio_jev.protocol import bundle_for, normalize_request, response_for, stream_response_for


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


def run(request_file, model_dir, threads):
    request = normalize_request(json.loads(request_file.read_text(encoding="utf-8")), request_file.parent)
    streaming = request.get("streaming", False)
    if streaming and request["audio_roles"] != ["input"]:
        raise ValueError("ONNX streaming accepts one recording with the input role.")
    if threads < 0:
        raise ValueError("--threads must be zero (runtime default) or a positive count.")

    from jev_onnx.pipeline import CHUNK_SAMPLES, JevOnnxPipeline, load_waveform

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
        return predict_offline(JevOnnxPipeline(model_dir, threads=threads), request, waveforms, model_dir)

    from jev_onnx.questions import build_question_pack

    waveform = waveforms[0]
    if len(waveform) % CHUNK_SAMPLES and not request.get("pad_final_chunk"):
        raise ValueError("Partial 160 ms window at EOF. Set pad_final_chunk to true to include it.")
    pack = build_question_pack(
        request["task"], request["question"], request["criteria"],
        question_id=request["question_id"], score_values=request.get("score_values"), model_dir=model_dir,
    )
    pipeline = JevOnnxPipeline(model_dir, threads=threads)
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
    args = parser.parse_args()
    try:
        result = run(args.request, args.model_dir, args.threads)
    except (ImportError, OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
