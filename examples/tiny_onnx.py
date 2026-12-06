"""Run a single-recording Jev request with the community Tiny ONNX runtime."""

import argparse
import json
from pathlib import Path
import subprocess

from qwen_audio_jev.protocol import normalize_request, response_for, stream_response_for


def run(request_file, model_dir, threads):
    request = normalize_request(json.loads(request_file.read_text(encoding="utf-8")), request_file.parent)
    if request["audio_roles"] != ["input"]:
        raise ValueError("The ONNX runtime accepts one recording with the input role.")
    if threads < 0:
        raise ValueError("--threads must be zero (runtime default) or a positive count.")

    from jev_onnx.pipeline import CHUNK_SAMPLES, JevOnnxPipeline, load_waveform
    from jev_onnx.questions import build_question_pack

    waveform = load_waveform(Path(request["audio"][0]))
    if not len(waveform):
        raise ValueError("The recording contains no audio samples.")
    streaming = request.get("streaming", False)
    # The pinned frontend reflect-pads each end by 200 samples.
    if not streaming and len(waveform) <= 200:
        raise ValueError("Whole-clip inference needs at least 201 samples at 16 kHz.")
    if streaming and len(waveform) % CHUNK_SAMPLES and not request.get("pad_final_chunk"):
        raise ValueError("Partial 160 ms window at EOF. Set pad_final_chunk to true to include it.")

    pack = build_question_pack(
        request["task"], request["question"], request["criteria"],
        question_id=request["question_id"], score_values=request.get("score_values"), model_dir=model_dir,
    )
    pipeline = JevOnnxPipeline(model_dir, threads=threads)
    if not streaming:
        return response_for(pack.bundle["single"], pipeline.predict(waveform, pack))

    session = pipeline.stream(pack)
    probabilities = []
    for start in range(0, len(waveform), CHUNK_SAMPLES):
        probabilities.extend(session.push(waveform[start:start + CHUNK_SAMPLES]))
    probabilities.extend(session.finish())
    return stream_response_for(pack.bundle["streaming"], probabilities, len(waveform))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path, help="Jev request JSON with a local audio file")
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
