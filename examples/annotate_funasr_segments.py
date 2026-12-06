"""Add independent emotion and Chinese speech variety decisions to FunASR speaker segments."""

import argparse
import json
import tempfile
import wave
from pathlib import Path


QUESTIONS = (
    ("emotion", "Which emotion is most apparent in the speaker's delivery in audio_0?",
     ["anger", "disgust", "fear", "joy", "neutral", "sadness"]),
    ("variety", "Which Chinese speech variety is spoken in audio_0?",
     ["Mandarin Chinese", "Cantonese"]),
)
JEV_SAMPLE_RATE = 16000
WHISPER_REFLECT_PAD = 200


def segment_rows(transcript, duration_ms):
    if isinstance(transcript, list) and len(transcript) == 1:
        transcript = transcript[0]
    if not isinstance(transcript, dict) or not isinstance(transcript.get("sentence_info"), list):
        raise ValueError("Expected exactly one FunASR recording with sentence_info")
    rows = []
    for i, segment in enumerate(transcript["sentence_info"]):
        if not isinstance(segment, dict):
            raise ValueError(f"sentence_info[{i}] must be an object")
        start, end = segment.get("start"), segment.get("end")
        if type(start) is not int or type(end) is not int or not 0 <= start <= end <= duration_ms:
            raise ValueError(f"sentence_info[{i}] needs integer millisecond bounds within the original WAV")
        if type(segment.get("spk")) not in (int, str) or not isinstance(segment.get("text"), str):
            raise ValueError(f"sentence_info[{i}] needs a speaker ID (spk) and transcript (text)")
        rows.append({key: segment[key] for key in ("start", "end", "spk", "text")})
    return rows


def annotate(audio_path, transcript, classify):
    """Return segment annotations in original order, including any skipped spans."""
    with wave.open(str(audio_path), "rb") as source, tempfile.TemporaryDirectory() as directory:
        rate, frames = source.getframerate(), source.getnframes()
        rows = segment_rows(transcript, (frames * 1000 + rate - 1) // rate)
        crop = Path(directory) / "segment.wav"
        for row in rows:
            start, end = row["start"], row["end"]
            # First frame at or after each boundary, clipped only at the physical EOF.
            first = min(frames, (start * rate + 999) // 1000)
            after = min(frames, (end * rate + 999) // 1000)
            # The centered 400-sample Whisper STFT needs more than 200 decoded samples.
            if (after - first) * JEV_SAMPLE_RATE // rate <= WHISPER_REFLECT_PAD:
                row["status"] = "empty" if first == after else "too_short"
                continue
            source.setpos(first)
            pcm = source.readframes(after - first)
            if len(pcm) != (after - first) * source.getnchannels() * source.getsampwidth():
                raise ValueError("Original WAV is shorter than its header declares")
            with wave.open(str(crop), "wb") as target:
                target.setparams(source.getparams())
                target.writeframes(pcm)
            for key, question, labels in QUESTIONS:
                row[key] = classify({"task": "choice", "question_id": key, "question": question,
                                     "criteria": labels, "audio": [str(crop)]})
            row["status"] = "ok"
        return rows


def tiny_classifier(checkpoint):
    import torch

    from qwen_audio_jev.hf.inference import load_inference_model
    from qwen_audio_jev.hf.processing_jev import JevProcessor
    from qwen_audio_jev.hf.streaming_jev import probabilities_for
    from qwen_audio_jev.hf_runner import inspect_hf_checkpoint
    from qwen_audio_jev.protocol import bundle_for, normalize_request, response_for
    from qwen_audio_jev.variants import JEV_TINY

    if inspect_hf_checkpoint(checkpoint)["variant"] != JEV_TINY:
        raise ValueError("The CPU example requires a Jev-Tiny checkpoint")
    processor = JevProcessor.from_pretrained(checkpoint)
    model = load_inference_model(checkpoint, "cpu")

    @torch.inference_mode()
    def classify(raw_request):
        request = normalize_request(raw_request)
        output = model(**processor(request).to("cpu"))
        scores = probabilities_for(output, "choice", len(request["criteria"]))
        return response_for(bundle_for(request), scores)["answers"][request["question_id"]]

    return classify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True, help="Original PCM WAV passed to FunASR")
    parser.add_argument("--transcript", type=Path, required=True, help="FunASR JSON for that recording")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local native HF Jev-Tiny checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file for segment annotations")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    classifier = None

    def classify(request):
        nonlocal classifier
        if classifier is None:
            classifier = tiny_classifier(args.checkpoint)
        return classifier(request)

    try:
        transcript = json.loads(args.transcript.read_text(encoding="utf-8"))
        rows = annotate(args.audio, transcript, classify)
        data = json.dumps({"segments": rows}, ensure_ascii=False, indent=2, allow_nan=False)
        with args.output.open("x", encoding="utf-8") as target:
            target.write(data + "\n")
    except (OSError, ValueError, wave.Error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
