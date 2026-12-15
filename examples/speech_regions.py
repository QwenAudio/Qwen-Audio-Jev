"""Turn Jev-Tiny streaming VAD output into local listening and transcription ranges."""
import argparse
import hashlib
import json
from pathlib import Path
import wave

from qwen_audio_jev.protocol import make_request, stream_response_for, validate_stream_response

HERE = Path(__file__).resolve().parent
RATE = 16000
STEP = 2560
HOP = 160  # Whisper seeks on a 10 ms grid.


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON field in VAD results")
    return result


def wav_samples(path):
    with wave.open(str(path), "rb") as wav:
        if wav.getparams()[:3] != (1, 2, RATE) or not wav.getnframes():
            raise ValueError("Use a nonempty mono 16 kHz PCM16 WAV")
        count = wav.getnframes()
        wav.setpos(count - 1)
        if len(wav.readframes(1)) != 2:
            raise ValueError("Truncated WAV")
    return count


def load(audio, results):
    demo = audio is None
    if demo:
        audio = HERE / "audios/noul-reference.wav"
    count = wav_samples(audio)
    bundle = make_request("noul", "Is human speech active now?", [0, 1], [str(audio)],
                          qid="vad", streaming=True)
    bundle["checkpoint"] = {"variant": "tiny"}
    pcm = None
    if demo:
        saved = json.loads((HERE / "speech_regions_demo.json").read_text(encoding="utf-8"))
        with wave.open(str(audio), "rb") as wav:
            clip = wav.readframes(count)
        pcm = bytes(RATE) + clip + bytes(RATE * 4) + clip
        if hashlib.sha256(pcm).hexdigest() != saved["pcm_sha256"]:
            raise ValueError("The demo WAV does not match the saved predictions")
        count = len(pcm) // 2
        data = stream_response_for(bundle, saved["probabilities"], count)
    else:
        data = json.loads(results.read_text(encoding="utf-8"), object_pairs_hook=unique)
    try:
        validate_stream_response(bundle, data)
    except (TypeError, KeyError, IndexError, AttributeError, OverflowError, ValueError) as exc:
        raise ValueError("Expected one complete Jev-Tiny streaming Noul result with question ID vad") from exc
    if data["audio_samples"] != count:
        raise ValueError("VAD length differs from WAV length. Use the same recording for both.")
    return count, [s["response"]["answers"]["vad"]["noul"] for s in data["steps"]], pcm


def merge(pairs):
    """Combine touching or overlapping half-open intervals in chronological order."""
    spans = []
    for start, end in pairs:
        if start >= end:
            continue
        if spans and start <= spans[-1][1]:
            spans[-1][1] = max(end, spans[-1][1])
        else:
            spans.append([start, end])
    return spans


def select(count, scores, threshold, pad_ms):
    pad = pad_ms * (RATE // 1000)
    spans = merge((max(0, i * STEP - pad), min(count, (i + 1) * STEP + pad))
                  for i, score in enumerate(scores) if score >= threshold)
    # Whisper rounds seconds to frames. Do not seek beyond its last complete
    # frame, even when the true recording ends a few samples later.
    frames = merge((start // HOP, min(count // HOP, (end + HOP - 1) // HOP))
                   for start, end in spans)
    # An empty list or string makes Whisper process the entire recording.
    timestamps = ",".join(f"{n / 100:.2f}" for pair in frames for n in pair) or None
    return {"sample_rate": RATE, "audio_samples": count, "threshold": threshold, "pad_ms": pad_ms,
            "regions": [{"start_sample": a, "end_sample": b} for a, b in spans],
            "whisper_clip_timestamps": timestamps}


def export(folder, report, scores, pcm):
    labels = "".join(
        f"{r['start_sample']/RATE:.7f}\t{r['end_sample']/RATE:.7f}\tSpeech {i}\n"
        for i, r in enumerate(report["regions"], 1)
    )
    page = (HERE / "speech_regions.html").read_text(encoding="utf-8")
    # Only numeric data, derived timestamps and a fixed demo filename enter HTML.
    payload = dict(report, scores=scores, demo="demo.wav" if pcm is not None else None)
    page = page.replace("/*REPORT*/null", json.dumps(payload, allow_nan=False))
    folder.mkdir(mode=0o700, parents=True)
    if pcm is not None:
        with wave.open(str(folder / "demo.wav"), "wb") as wav:
            wav.setparams((1, 2, RATE, 0, "NONE", "NONE"))
            wav.writeframes(pcm)
    (folder / "regions.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (folder / "labels.txt").write_bytes(labels.encode("utf-8"))
    (folder / "listen.html").write_text(page, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Reuse saved Tiny scores and bundled audio")
    parser.add_argument("--audio", type=Path, help="Matching mono 16 kHz PCM16 WAV")
    parser.add_argument("--results", type=Path, help="One Jev-Tiny streaming VAD JSON result")
    parser.add_argument("--output", required=True, type=Path, help="New directory")
    parser.add_argument("--threshold", type=float, default=0.5, help="Keep probabilities at or above this value")
    parser.add_argument("--pad-ms", type=int, default=160, help="Context on each side, in milliseconds")
    args = parser.parse_args()
    if args.demo and (args.audio or args.results) or not args.demo and not (args.audio and args.results):
        parser.error("Choose --demo or supply both --audio and --results")
    if not 0 <= args.threshold <= 1 or args.pad_ms < 0:
        parser.error("Use a threshold in [0, 1] and nonnegative padding")
    try:
        count, scores, pcm = load(args.audio, args.results)
        report = select(count, scores, args.threshold, args.pad_ms)
        export(args.output, report, scores, pcm)
    except (OSError, EOFError, ValueError, wave.Error) as exc:
        parser.exit(1, f"Speech export failed: {exc}\n")
    print(json.dumps({"regions": len(report["regions"]),
                      "whisper_clip_timestamps": report["whisper_clip_timestamps"]}))


if __name__ == "__main__":
    main()
