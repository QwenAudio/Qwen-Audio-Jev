"""Rank Whisper or FunASR speech segments for listening with Jev-Tiny on CPU."""

import argparse
import base64
from decimal import Decimal, ROUND_CEILING
from html import escape
import json
import math
from pathlib import Path
import random
import struct
import tempfile
import wave

HERE = Path(__file__).resolve().parent
RATE = 16000


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field in transcript")
    return obj


def segments(path, frames):
    data = json.loads(path.read_text(encoding="utf-8-sig"), parse_float=Decimal, object_pairs_hook=unique)
    if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict) and "sentence_info" in data[0]:
        data = data[0]
    if not isinstance(data, dict) or ("segments" in data) == ("sentence_info" in data):
        raise ValueError("Expected one Whisper object with segments or one FunASR record with sentence_info")
    whisper = "segments" in data
    key = "segments" if whisper else "sentence_info"
    if not isinstance(data[key], list):
        raise ValueError(f"{key} must be a list")
    rows = []
    for i, item in enumerate(data[key]):
        field = f"{key}[{i}]"
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            raise ValueError(f"{field} needs string text")
        start, end = item.get("start"), item.get("end")
        if whisper:
            # Keep decimal seconds exact until selecting the first sample at or after each boundary.
            if not all(type(t) in (int, Decimal) and Decimal(t).is_finite() for t in (start, end)):
                raise ValueError(f"{field} needs numeric seconds")
            if not 0 <= start <= end <= Decimal(frames) / RATE:
                raise ValueError(f"{field} needs ordered seconds within this WAV")
            first, after = (int((Decimal(t) * RATE).to_integral_value(ROUND_CEILING)) for t in (start, end))
        else:
            if type(start) is not int or type(end) is not int or not 0 <= start <= end <= (frames + 15) // 16:
                raise ValueError(f"{field} needs ordered integer milliseconds within this WAV")
            # A final integer millisecond can extend past the last partial millisecond.
            first, after = (min(t * 16, frames) for t in (start, end))
        n = after - first
        status = "ready"
        if n < RATE:
            status = "empty" if n == 0 else "too_short"
        elif n > 30 * RATE:
            status = "too_long"
        row = dict(index=i + 1, start_frame=first, end_frame=after, text=item["text"], status=status)
        row["start_ms"], row["end_ms"] = first / 16, after / 16
        if "spk" in item:
            if type(item["spk"]) not in (int, str):
                raise ValueError(f"{field} needs a string or integer spk")
            row["spk"] = item["spk"]
        rows.append(row)
    return {"format": "whisper" if whisper else "funasr", "sample_rate": RATE, "segments": rows}


def write_wav(path, pcm):
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", ""))
        out.writeframes(pcm)


def demo(work):
    """Build a timed listening exercise. The text labels describe the edits."""
    with wave.open(str(HERE / "audios/noul-reference.wav")) as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, RATE)
        clean = wav.readframes(3 * RATE)
    rng = random.Random(42)
    noise = [rng.randint(-6000, 6000) for _ in range(3 * RATE)]
    samples = struct.unpack("<48000h", clean)

    def mix(divisor):
        values = (min(32767, max(-32768, x + y // divisor)) for x, y in zip(samples, noise))
        return struct.pack("<48000h", *values)

    audio, transcript = work / "demo.wav", work / "demo.json"
    write_wav(audio, clean + mix(1) + mix(8))
    labels = ["Original reading", "Same reading with more noise", "Same reading with less noise"]
    rows = [dict(start=i * 3, end=(i + 1) * 3, text=label) for i, label in enumerate(labels)]
    transcript.write_text(json.dumps({"segments": rows}), encoding="utf-8")
    return audio, transcript


def review(audio, transcript, infer, previews=0):
    """Validate the entire transcript first. Only the cropped audio enters the model."""
    with tempfile.TemporaryDirectory() as folder, wave.open(str(audio), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, RATE):
            raise ValueError("Supply the matching 16000 Hz mono PCM16 WAV")
        frames = wav.getnframes()
        report = segments(transcript, frames)
        if frames:
            wav.setpos(frames - 1)
            if len(wav.readframes(1)) != 2:
                raise ValueError("WAV is truncated")
        active = [r for r in report["segments"] if r["status"] == "ready"]
        if infer is None or not active:
            return report, {}
        template = json.loads((HERE / "score.json").read_text(encoding="utf-8"))
        clips, requests = {}, []
        for row in active:
            wav.setpos(row["start_frame"])
            count = row["end_frame"] - row["start_frame"]
            pcm = wav.readframes(count)
            if len(pcm) != 2 * count:
                raise ValueError("WAV is truncated")
            clip = Path(folder) / f'{row["index"]}.wav'
            write_wav(clip, pcm)
            clips[row["index"]] = clip
            requests.append(dict(template, audio=[str(clip)]))

        answers = infer(requests)
        if len(answers) != len(active):
            raise RuntimeError("Incomplete score batch")
        for row, response in zip(active, answers):
            answer = response["answers"][template["question_id"]]
            if not math.isfinite(answer["mapped_score"]):
                raise RuntimeError("Non-finite quality estimate")
            row.update(status="scored", quality=answer["mapped_score"], probabilities=answer["probabilities"])
        active.sort(key=lambda r: r["quality"])
        embedded = {}
        for rank, row in enumerate(active, 1):
            row["rank"] = rank
            if rank <= previews:
                embedded[row["index"]] = base64.b64encode(clips[row["index"]].read_bytes()).decode("ascii")
        report["question"] = {k: v for k, v in template.items() if k != "audio"}
        return report, embedded


def clock(frame):
    minutes, ms = divmod(round(frame * 1000 / RATE), 60000)
    return f"{minutes:02d}:{ms // 1000:02d}.{ms % 1000:03d}"


def render(report, previews):
    rows = report["segments"]
    ordered = sorted(rows, key=lambda row: row.get("rank", len(rows) + 1))
    count = sum("rank" in row for row in rows)
    parts = ["""<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; media-src data:; style-src 'unsafe-inline'">
<title>Speech quality review · Jev-Tiny</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f4f2;color:#153c39;font:16px/1.5 system-ui,sans-serif}
main{max-width:850px;margin:auto;padding:32px 16px}h1{margin:6px 0;font-size:clamp(26px,5vw,38px);letter-spacing:-.04em}
p{margin:4px 0 10px}header{margin-bottom:24px}small{color:#42625e;font-weight:600}
article{display:grid;grid-template-columns:130px 1fr;gap:20px;background:white;padding:20px;
margin:12px 0;border:1px solid #d0ddd9;border-radius:16px;break-inside:avoid}
section{min-width:0;overflow-wrap:anywhere}strong{font-size:34px;line-height:1.4}
aside{color:#14665f}article:first-of-type aside{color:#9d4717}
.bar{margin-top:8px;height:6px;border-radius:4px;background:#e3ebe9}
.bar span{display:block;border-radius:4px;height:100%;background:currentColor}
audio{width:100%;max-width:470px;height:42px;display:block}
footer{font-size:14px;color:#42625e;margin:18px 0}
@media(max-width:560px){article{grid-template-columns:1fr;gap:8px;padding:16px}
aside{display:flex;align-items:baseline;gap:6px}.bar{flex:1}strong{font-size:26px}main{padding:20px 12px}}
</style><main><header><small>QWEN-AUDIO-JEV &nbsp; / &nbsp; TINY</small>
<h1>Which clips should I replay?</h1>
<p>Lowest estimated speech quality first. Listen before deciding what to edit.</p>""",
             f"<small>{count} scored &nbsp; · &nbsp; {len(rows) - count} skipped &nbsp; · &nbsp; "
             f"{len(previews)} audio previews</small></header>"]
    for row in ordered:
        i = row["index"]
        parts.append("<article><aside>")
        if "rank" in row:
            score = row["quality"]
            parts.append(f'<strong>{score:.2f}</strong> / 5<div class="bar">'
                         f'<span style="width:{score * 20:.2f}%"></span></div>')
        else:
            parts.append(escape(row["status"].replace("_", " ")))
        speaker = " · " + escape(str(row["spk"])) if "spk" in row else ""
        parts.append(f'</aside><section><small>Clip {i} · {clock(row["start_frame"])} – '
                     f'{clock(row["end_frame"])}{speaker}</small><p dir="auto">{escape(row["text"])}</p>')
        if i in previews:
            parts.append(f'<audio controls preload="metadata" aria-label="Clip {i}" '
                         f'src="data:audio/wav;base64,{previews[i]}"></audio>')
        parts.append("</section></article>")
    parts.append("<footer>1 = very poor · 5 = excellent. These ratings do not measure transcription accuracy. "
                 "Only clips from 1 to 30 seconds are scored. Keep this report private.</footer>")
    if "source" in report:
        parts.append("<footer>" + escape(report["source"]) + "</footer>")
    return "\n".join(parts) + "</main></html>\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audio", type=Path, help="Original 16000 Hz mono PCM16 WAV")
    p.add_argument("--transcript", type=Path, help="Whisper JSON (seconds) or FunASR JSON (ms)")
    p.add_argument("--demo", action="store_true", help="Use the bundled reading and two noisy copies")
    p.add_argument("--checkpoint", type=Path, help="Local Jev-Tiny directory")
    p.add_argument("--output", type=Path, help="New directory for review.json and review.html")
    p.add_argument("--previews", type=int, default=0, choices=range(9),
                   help="Embed audio for this many lowest-rated clips in the HTML (default 0)")
    p.add_argument("--validate-only", action="store_true", help="Check inputs without inference or reports")
    args = p.parse_args()
    if args.demo and (args.audio or args.transcript):
        p.error("Use --demo alone or supply --audio and --transcript")
    if not args.demo and not (args.audio and args.transcript):
        p.error("Supply both --audio and --transcript")
    if not args.validate_only:
        if not args.checkpoint or not args.output:
            p.error("Scoring needs --checkpoint and --output")
        if args.output.exists():
            p.error("Choose a new output directory")

    try:
        with tempfile.TemporaryDirectory() as work:
            audio, transcript = demo(Path(work)) if args.demo else (args.audio, args.transcript)

            def infer(requests):
                from qwen_audio_jev import JevModel

                try:
                    return JevModel(args.checkpoint, gpus=0, work_dir=work).infer_batch(requests)
                except RuntimeError as exc:
                    # The worker's log paths are temporary and disappear on exit.
                    reason = str(exc).split("; inspect ")[0]
                    raise RuntimeError(f"{reason}. Check the CPU installation, Tiny snapshot and free memory.") from exc

            report, clips = review(audio, transcript, None if args.validate_only else infer, args.previews)
            rows = report["segments"]
            if args.validate_only:
                print(json.dumps({"total": len(rows), "ready": sum(r["status"] == "ready" for r in rows),
                                  "format": report["format"]}))
                return
            if args.demo:
                report["source"] = ("LibriSpeech 6930-76324-0000 · Vassil Panayotov, Guoguo Chen, Daniel Povey "
                                    "and Sanjeev Khudanpur · https://www.openslr.org/12/ · CC BY 4.0 "
                                    "https://creativecommons.org/licenses/by/4.0/ · First three seconds, "
                                    "original and two copies with added noise. Labels describe edits.")
            data = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
            page = render(report, clips)
            args.output.mkdir(mode=0o700, parents=True)
            (args.output / "review.json").write_text(data + "\n", encoding="utf-8")
            (args.output / "review.html").write_text(page, encoding="utf-8")
            print(json.dumps({"total": len(rows), "scored": sum("rank" in r for r in rows), "previews": len(clips)}))
    except (OSError, EOFError, ImportError, ValueError, wave.Error, RuntimeError) as exc:
        p.exit(1, f"Review failed: {exc}\n")


if __name__ == "__main__":
    main()
