"""Classify a recording with the Speech Commands specialist on the Tiny INT8 CPU graphs."""

import argparse
import json
from pathlib import Path
import subprocess

from qwen_audio_jev.hf_runner import digest_file
from qwen_audio_jev.protocol import response_for

DECODER_SHA256 = "a6da4e0f5debe8bf90540807987268d4414ab3c836da8f30141aa90af8ef7145"
HEAD_SHA256 = "a5ed38e2cd6f3763c26a1537a42bcbcd0974fb9f78460fd36cc18251bfc9c7e7"
REQUEST = Path(__file__).parent / "tasks" / "speech_command" / "demo.json"


def load_classifier(model_dir, head_file, threads=4):
    """Load the specialist once and return a callable accepting a 16 kHz mono waveform."""
    if threads < 0:
        raise ValueError("Use zero (runtime default) or a positive CPU thread count.")
    decoder = model_dir / "decoder" / "decoder.onnx"
    if digest_file(decoder) != DECODER_SHA256:
        raise ValueError("The decoder does not match the Tiny community INT8 revision in docs/tiny-onnx.md.")
    if digest_file(head_file) != HEAD_SHA256:
        raise ValueError("The Choice head does not match the Speech Commands adapter in docs/tiny-onnx.md.")

    import ml_dtypes  # Register bfloat16 with NumPy for the safetensors loader.
    import numpy as np
    import onnxruntime as ort
    from safetensors.numpy import load_file

    from jev_onnx.onnx_session import AudioRunner, DecoderRunner, FrontendRunner, create_session
    from jev_onnx.pipeline import JevOnnxPipeline
    from jev_onnx.questions import build_question_pack

    class Specialist(JevOnnxPipeline):
        def __init__(self):
            weights = load_file(str(head_file))
            # The pinned decoder computes choice_logits = hidden @ val_2726 + heads.choice.bias.
            # ONNX Runtime borrows these CPU buffers for the lifetime of the session.
            self.choice_initializers = {
                "val_2726": ort.OrtValue.ortvalue_from_numpy(
                    np.ascontiguousarray(weights["weight"].T, dtype=np.float32)
                ),
                "heads.choice.bias": ort.OrtValue.ortvalue_from_numpy(
                    np.ascontiguousarray(weights["bias"], dtype=np.float32)
                ),
            }
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            for name, value in self.choice_initializers.items():
                options.add_initializer(name, value)
            self.frontend = FrontendRunner(create_session(model_dir / "frontend" / "frontend.onnx", threads))
            self.audio = AudioRunner(create_session(model_dir / "audio" / "audio.onnx", threads))
            session = ort.InferenceSession(str(decoder), options, providers=["CPUExecutionProvider"])
            self.decoder = DecoderRunner(session)
            self.hidden_size = session.get_inputs()[1].shape[-1]

    request = json.loads(REQUEST.read_text(encoding="utf-8"))
    question = build_question_pack(
        request["task"], request["question"], request["criteria"],
        question_id=request["question_id"], model_dir=model_dir,
    )
    # Stock benchmark manifests use the generic Jev protocol model ID.
    response_bundle = question.bundle["single"].copy()
    response_bundle.pop("checkpoint")
    pipeline = Specialist()

    def classify(waveform):
        if len(waveform) <= 200:
            raise ValueError("Whole-clip inference needs at least 201 samples at 16 kHz.")
        return response_for(response_bundle, pipeline.predict(waveform, question))

    return classify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="A recording decodable by FFmpeg")
    parser.add_argument("--model-dir", type=Path, required=True, help="Original Tiny INT8 ONNX directory")
    parser.add_argument("--head", type=Path, required=True, help="Specialist adapters/choice.safetensors")
    parser.add_argument("--threads", type=int, default=4, help="CPU inference threads (default: 4)")
    args = parser.parse_args()
    try:
        from jev_onnx.pipeline import load_waveform

        waveform = load_waveform(args.audio)
        classify = load_classifier(args.model_dir, args.head, args.threads)
        result = classify(waveform)
    except (ImportError, OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
