"""Rank audio with Jev-Tiny on CPU or export subtitle tracks from existing ASR results."""

import argparse
import base64
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_HALF_UP
from html import escape
import json
import math
from pathlib import Path
import random
import re
import struct
import tempfile
import unicodedata
import wave

HERE = Path(__file__).resolve().parent
RATE = 16000
JSON_KEYS = {"whisper": "segments", "funasr": "sentence_info",
             "transformers": "chunks", "whisper_cpp": "transcription"}
DEMO_SOURCE = ("LibriSpeech 6930-75918-0000 · Vassil Panayotov, Guoguo Chen, Daniel Povey "
               "and Sanjeev Khudanpur · https://www.openslr.org/12/ · CC BY 4.0 "
               "https://creativecommons.org/licenses/by/4.0/ · First three seconds, "
               "original and two copies with added noise. Labels describe edits.")


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field in transcript")
    return obj


def subtitle_rows(content, fmt):
    """Read plain Whisper-style subtitles without interpreting caption markup."""
    vtt = fmt == "vtt"
    if "\x00" in content:
        raise ValueError("Expected UTF-8 subtitles without NUL bytes")
    blocks = re.split(r"\n(?:[ \t]*\n)+", content.strip("\n")) if content.strip() else []
    if vtt:
        if not blocks or blocks.pop(0).strip() != "WEBVTT":
            raise ValueError("Expected WEBVTT followed by a blank line, without timing offsets or metadata")
    pattern = r"(?:([0-9]{2,}):)?([0-5][0-9]):([0-5][0-9])\.([0-9]{3})" if vtt else (
        r"([0-9]{2,}):([0-5][0-9]):([0-5][0-9]),([0-9]{3})"
    )
    clock_pattern = re.compile(pattern)

    def milliseconds(value, field):
        match = clock_pattern.fullmatch(value)
        if not match:
            raise ValueError(f"{field} needs plain timestamps with three millisecond digits")
        hours, minutes, seconds, ms = map(int, match.groups("0"))
        return ((hours * 60 + minutes) * 60 + seconds) * 1000 + ms

    for number, block in enumerate(blocks, 1):
        field = f"{fmt.upper()} cue {number}"
        lines = block.split("\n")
        if not vtt:
            if not re.fullmatch(r"[0-9]+", lines[0].strip()):
                raise ValueError(f"{field} needs a numeric cue identifier")
            lines.pop(0)
        elif "-->" not in lines[0]:
            lines.pop(0)  # optional WebVTT cue identifier
        if len(lines) < 2 or any("-->" in line for line in lines[1:]):
            raise ValueError(f"{field} needs timing and text, with a blank line between cues")
        timing = lines[0].split()
        if len(timing) != 3 or timing[1] != "-->":
            raise ValueError(f"{field} needs a plain start --> end line without settings")
        yield {"start": milliseconds(timing[0], field), "end": milliseconds(timing[2], field),
               "text": "\n".join(lines[1:])}


def sensevoice_rows(data):
    """Group aligned SenseVoice tokens into readable cues without guessing spaces."""
    text, words, times = (data.get(k) for k in ("text", "words", "timestamp"))
    if (not isinstance(text, str) or not isinstance(words, list) or not words
            or not isinstance(times, list) or len(words) != len(times)):
        raise ValueError("SenseVoice needs raw text and matching nonempty words and timestamp lists")
    # Use the original spelling for each span, including spaces between Korean
    # words and no separator between the digits of a number.
    text = re.sub(r"^(?:<\|[^|<>]+\|>)+", "", text).strip()
    cursor = first = previous_end = 0
    start = None
    for i, (word, pair) in enumerate(zip(words, times)):
        if (not isinstance(pair, list) or len(pair) != 2 or any(type(t) is not int for t in pair)
                or not previous_end <= pair[0] < pair[1]):
            raise ValueError(f"timestamp[{i}] needs non-overlapping start and end in integer milliseconds")
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if not isinstance(word, str) or not word.strip() or not text.startswith(word, cursor):
            raise ValueError(f"words[{i}] does not match the raw SenseVoice text")
        # CTC can place a final period well after the last spoken word.
        # Keep that punctuation on the preceding cue even across a pause.
        punctuation = all(unicodedata.category(c).startswith("P") for c in word)
        if start is None:
            start = pair[0]
        elif not punctuation and (pair[0] - previous_end >= 800 or pair[1] - start > 8000):
            yield {"start": start, "end": previous_end, "text": text[first:cursor].rstrip()}
            start, first = pair[0], cursor
        cursor += len(word)
        previous_end = pair[1]
    if cursor != len(text):
        raise ValueError("SenseVoice words do not cover the full transcript")
    yield {"start": start, "end": previous_end, "text": text[first:]}


def read_transcript(path):
    content = path.read_text(encoding="utf-8-sig")
    fmt = path.suffix.lower().lstrip(".")
    if fmt in ("srt", "vtt"):
        return fmt, subtitle_rows(content, fmt)
    data = json.loads(content, parse_float=Decimal, object_pairs_hook=unique)
    if (isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict)
            and ("sentence_info" in data[0] or {"words", "timestamp"} <= data[0].keys())):
        data = data[0]
    formats = [fmt for fmt, key in JSON_KEYS.items() if isinstance(data, dict) and key in data]
    if isinstance(data, dict) and {"words", "timestamp"} <= data.keys():
        if not formats or (formats == ["funasr"] and data["sentence_info"] == []):
            return "sensevoice", sensevoice_rows(data)
        if formats != ["funasr"]:
            raise ValueError("Ambiguous transcript with both SenseVoice and other timing fields")
    if not formats and isinstance(data, dict) and str(data.get("text", "")).startswith("<|"):
        raise ValueError("Missing SenseVoice word times. Run with output_timestamp=True and check alignment.")
    cli_fields = {"file", "model", "language", "audio_duration_s", "processing_s"}
    cli = isinstance(data, dict) and cli_fields <= data.keys()
    if cli and not formats:
        raise ValueError("FunASR CLI JSON has no timed segments. Export SRT with -f srt and use that file.")
    if len(formats) != 1:
        raise ValueError("Expected a single record with exactly one of " + ", ".join(JSON_KEYS.values())
                         + " or SenseVoice words and timestamp")
    fmt = formats[0]
    key = JSON_KEYS[fmt]
    if not isinstance(data[key], list):
        raise ValueError(f"{key} must be a list")
    # The FunASR CLI also uses segments, but start/end are integer milliseconds.
    # Use the export structure, never the size of a timestamp or the model name.
    if cli and key == "segments":
        tagged = sum(isinstance(s, dict) and "timestamp" in s for s in data[key])
        if tagged:
            if tagged != len(data[key]):
                raise ValueError("Mixed segment formats. Supply the complete FunASR CLI export.")
            fmt = "funasr_cli"
    return fmt, data[key]


def boundaries(item, fmt, field):
    if fmt == "transformers":
        pair = item.get("timestamp")
        if not isinstance(pair, list) or len(pair) != 2 or None in pair:
            raise ValueError(f"{field}.timestamp needs both start and end seconds. Check the ASR export.")
        return pair
    if fmt == "whisper_cpp":
        # Use the segment offsets even when --output-json-full includes token timings.
        offsets = item.get("offsets")
        if not isinstance(offsets, dict):
            raise ValueError(f"{field}.offsets needs from and to in integer milliseconds")
        return offsets.get("from"), offsets.get("to")
    return item.get("start"), item.get("end")


def clip_row(index, first, after, text):
    n = after - first
    status = "ready"
    if n < RATE:
        status = "empty" if n == 0 else "too_short"
    elif n > 30 * RATE:
        status = "too_long"
    row = dict(index=index, start_frame=first, end_frame=after, text=text, status=status)
    row["start_ms"], row["end_ms"] = first / 16, after / 16
    return row


def windows(frames, seconds):
    """Cover the WAV once, keeping a subsecond tail with enough context to score it."""
    if type(seconds) is not int or not 1 <= seconds <= 30:
        raise ValueError("Choose a window of 1 to 30 whole seconds")
    rows = []
    first = 0
    while first < frames or not rows:
        after = min(first + seconds * RATE, frames)
        if 0 < frames - after < RATE:
            # Shift the last split back to leave one second. A one-second
            # window cannot give up samples, so extend it instead.
            after = frames if seconds == 1 else frames - RATE
        rows.append(clip_row(len(rows) + 1, first, after, ""))
        first = after
    return {"format": "windows", "window_seconds": seconds, "sample_rate": RATE, "segments": rows}


def timed_rows(fmt, items, frames=None):
    """Validate in the source time base. Only the scoring path has a WAV length."""
    key = "segments" if fmt == "funasr_cli" else JSON_KEYS.get(fmt)
    bound = " within this WAV" if frames is not None else ""
    for i, item in enumerate(items):
        field = f"{key}[{i}]" if key else f"{fmt.upper()} cue {i + 1}"
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            raise ValueError(f"{field} needs string text")
        start, end = boundaries(item, fmt, field)
        if fmt in ("whisper", "transformers"):
            if not all(type(t) in (int, Decimal) and Decimal(t).is_finite() for t in (start, end)):
                raise ValueError(f"{field} needs numeric seconds")
            if not 0 <= start <= end or (frames is not None and end > Decimal(frames) / RATE):
                raise ValueError(f"{field} needs ordered seconds{bound}")
        elif (type(start) is not int or type(end) is not int or not 0 <= start <= end
              or (frames is not None and end > (frames + 15) // 16)):
            raise ValueError(f"{field} needs ordered integer milliseconds{bound}")
        speaker = None
        for name in (("spk", "speaker") if fmt in ("whisper_cpp", "funasr_cli") else ("spk",)):
            if name in item:
                if type(item[name]) not in (int, str) or (speaker is not None and speaker != item[name]):
                    raise ValueError(f"{field} needs an unambiguous string or integer speaker ID")
                speaker = item[name]
        yield i + 1, start, end, item["text"], speaker


def segments(path, frames):
    fmt, items = read_transcript(path)
    rows = []
    for index, start, end, text, speaker in timed_rows(fmt, items, frames):
        if fmt in ("whisper", "transformers"):
            # Keep decimal seconds exact until selecting the first sample at or after each boundary.
            first, after = (int((Decimal(t) * RATE).to_integral_value(ROUND_CEILING)) for t in (start, end))
        else:
            # A final integer millisecond can extend past the last partial millisecond.
            first, after = (min(t * 16, frames) for t in (start, end))
        row = clip_row(index, first, after, text)
        if speaker is not None:
            row["spk"] = speaker
        rows.append(row)
    return {"format": fmt, "sample_rate": RATE, "segments": rows}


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


def review(audio, transcript, infer, previews=0, *, window_seconds=None, chapters=False):
    """Validate all intervals first. Only the cropped audio enters the model."""
    if (transcript is None) == (window_seconds is None):
        raise ValueError("Choose either a transcript or a window length")
    with tempfile.TemporaryDirectory() as folder, wave.open(str(audio), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, RATE):
            raise ValueError("Supply the matching 16000 Hz mono PCM16 WAV")
        frames = wav.getnframes()
        if frames:
            wav.setpos(frames - 1)
            if len(wav.readframes(1)) != 2:
                raise ValueError("WAV is truncated")
        report = windows(frames, window_seconds) if transcript is None else segments(transcript, frames)
        active = [r for r in report["segments"] if r["status"] == "ready"]
        if chapters:
            chapter_order(active)  # Fail before opening the checkpoint.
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


def timestamp(frame, separator="."):
    return timestamp_ms((frame + 8) // 16, separator)


def timestamp_ms(ms, separator="."):
    seconds, ms = divmod(ms, 1000)
    hours, seconds = divmod(seconds, 3600)
    return f"{hours:02d}:{seconds // 60:02d}:{seconds % 60:02d}{separator}{ms:03d}"


def caption_tracks(cues):
    """Render plain text on the original millisecond clock."""
    srt, vtt = [], ["WEBVTT\n\n"]
    for number, (start, end, words) in enumerate(cues, 1):
        text = words if words is not None else f"Cue {number}"
        srt.append(f"{number}\n{timestamp_ms(start, ',')} --> {timestamp_ms(end, ',')}\n{text}\n\n")
        vtt.append(f"{timestamp_ms(start)} --> {timestamp_ms(end)}\n{escape(text, quote=False)}\n\n")
    return "".join(srt).encode("utf-8"), "".join(vtt).encode("utf-8")


def export_captions(transcript, folder, include_text=False):
    """Export cue timing without opening the recording or loading any model."""
    fmt, items = read_transcript(transcript)
    seconds = fmt in ("whisper", "transformers")
    # Bound before decimal conversion. Browser timestamps use exact integer milliseconds.
    latest = Decimal("9007199254740.991") if seconds else 2**53 - 1
    cues = []
    skipped = 0
    for index, start, end, text, _ in timed_rows(fmt, items):
        if end > latest:
            raise ValueError(f"Cue {index} exceeds the browser timestamp range")
        if seconds:
            # Round directly, without taking a detour through the 16 kHz sample grid.
            start, end = (int(Decimal(t).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP) * 1000)
                          for t in (start, end))
        if start == end or not text.strip():
            skipped += 1
            continue
        words = None
        if include_text:
            words = " ".join(text.split())
            if fmt == "vtt":
                # Decode the three escapes written by caption_tracks before converting to SRT.
                words = words.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
            if re.search(r"[\x00-\x1f\x7f-\x9f]|-->|<[/!?a-zA-Z]|\{\\", words):
                raise ValueError(f"Cue {index} needs plain text without markup, controls or timing arrows")
        cues.append((start, end, words))
    cues.sort(key=lambda cue: cue[0])
    srt, vtt = caption_tracks(cues)
    name = "captions" if include_text else "timing"
    folder.mkdir(mode=0o700, parents=True)
    (folder / f"{name}.srt").write_bytes(srt)
    (folder / f"{name}.vtt").write_bytes(vtt)
    return dict(format=fmt, cues=len(cues), skipped=skipped, include_text=include_text)


def demo_inputs(folder):
    """Write six minimal transcripts for the same edit points, without ASR."""
    folder.mkdir(mode=0o700, parents=True)
    _, transcript = demo(folder)
    rows = json.loads(transcript.read_text(encoding="utf-8"))["segments"]
    transcript.rename(folder / "whisper.json")
    chunks, transcription, sentences = [], [], []
    for row in rows:
        start, end, text = row["start"], row["end"], row["text"]
        chunks.append({"timestamp": [start, end], "text": text})
        transcription.append({"offsets": {"from": start * 1000, "to": end * 1000}, "text": text})
        sentences.append({"start": start * 1000, "end": end * 1000, "text": text})
    for fmt, items in (("transformers", chunks), ("whisper_cpp", transcription), ("funasr", sentences)):
        data = json.dumps({JSON_KEYS[fmt]: items}, indent=2)
        (folder / f"{fmt}.json").write_text(data + "\n", encoding="utf-8")
    srt, vtt = caption_tracks((r["start"] * 1000, r["end"] * 1000, r["text"]) for r in rows)
    (folder / "demo.srt").write_bytes(srt)
    (folder / "demo.vtt").write_bytes(vtt)
    (folder / "SOURCE.txt").write_text(DEMO_SOURCE + "\n", encoding="utf-8")


def chapter_order(rows):
    ordered = sorted(rows, key=lambda r: r["start_frame"])
    for left, right in zip(ordered, ordered[1:]):
        if right["start_frame"] < left["end_frame"]:
            raise ValueError(f'Clips {left["index"]} and {right["index"]} overlap. '
                             "Omit --chapters and use --quality-track for overlapping cues.")
    return ordered


def clip_title(row):
    return f'Clip {row["index"]} | {row["quality"]:.2f}/5 | Replay {row["rank"]}'


def quality_chapters(report):
    """FFmetadata chapter titles contain only numbers and fixed text."""
    lines = [";FFMETADATA1"]
    for row in chapter_order(r for r in report["segments"] if "rank" in r):
        lines.extend(("[CHAPTER]", f"TIMEBASE=1/{RATE}", f'START={row["start_frame"]}',
                      f'END={row["end_frame"]}', f"title={clip_title(row)}"))
    return "\n".join(lines) + "\n"


def quality_track(report):
    """A separate WebVTT track with ratings only, in playback order."""

    cues = ["WEBVTT\n\n"]
    scored = (row for row in report["segments"] if "rank" in row)
    for row in sorted(scored, key=lambda r: r["start_frame"]):
        cues.append(f'{timestamp(row["start_frame"])} --> {timestamp(row["end_frame"])}\n'
                    f"{clip_title(row)}\n\n")
    return "".join(cues)


def player_page(track, demo_audio=None, *, precomputed=False):
    """Only the bundled exercise includes audio. Never insert transcript strings."""
    template = (HERE / "quality_player.html").read_text(encoding="utf-8")
    encoded = base64.b64encode(track.encode("utf-8")).decode("ascii")
    demo_url = credit = ""
    if demo_audio is not None:
        demo_url = "data:audio/wav;base64," + base64.b64encode(demo_audio.read_bytes()).decode("ascii")
        credit = escape(DEMO_SOURCE)
    note = "Precomputed demo ratings. " if precomputed else ""
    return (template.replace("{{track}}", encoded).replace("{{demo}}", demo_url)
            .replace("{{credit}}", credit).replace("{{note}}", note))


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
    timing = p.add_mutually_exclusive_group()
    timing.add_argument("--window-seconds", type=int, choices=range(1, 31), metavar="N",
                        help="Review a WAV without a transcript in 1–30 second windows")
    timing.add_argument("--transcript", type=Path, help="SRT, WebVTT or JSON from Whisper, Transformers ASR, whisper.cpp, FunASR or SenseVoice")
    p.add_argument("--demo", action="store_true", help="Use the bundled reading and two noisy copies")
    p.add_argument("--checkpoint", type=Path, help="Local Jev-Tiny directory")
    p.add_argument("--output", type=Path, help="New directory for review.json and review.html")
    p.add_argument("--previews", type=int, default=0, choices=range(9),
                   help="Embed audio for this many lowest-rated clips in the HTML (default 0)")
    p.add_argument("--chapters", action="store_true",
                   help="Write quality.ffmeta for FFmpeg (non-overlapping scored clips)")
    p.add_argument("--quality-track", action="store_true",
                   help="Write quality.vtt and a local player (includes audio only with --demo)")
    p.add_argument("--validate-only", action="store_true", help="Check inputs without inference or reports")
    p.add_argument("--replay-demo", type=Path, metavar="FILE.html",
                   help="Build the bundled listening demo from saved ratings using only Python")
    p.add_argument("--demo-inputs", type=Path, metavar="DIR",
                   help="Write a demo WAV and six matching transcripts to a new directory using only Python")
    p.add_argument("--export-captions", type=Path, metavar="DIR",
                   help="Convert --transcript to timing.srt and timing.vtt without audio, words or model")
    p.add_argument("--include-text", action="store_true",
                   help="Include transcript words in captions.srt and captions.vtt with --export-captions")
    args = p.parse_args()
    if args.export_captions:
        if not args.transcript or any((args.demo, args.audio, args.checkpoint, args.output, args.validate_only,
                                      args.quality_track, args.chapters, args.previews, args.replay_demo,
                                      args.demo_inputs)):
            p.error("Use --export-captions with --transcript and optionally --include-text")
        try:
            print(json.dumps(export_captions(args.transcript, args.export_captions, args.include_text)))
        except (OSError, ValueError, InvalidOperation) as exc:
            p.exit(1, f"Caption export failed: {exc}\n")
        return
    if args.include_text:
        p.error("--include-text requires --export-captions")
    if args.replay_demo or args.demo_inputs:
        if any((args.demo, args.audio, args.transcript, args.checkpoint, args.output,
                args.validate_only, args.quality_track, args.chapters, args.window_seconds,
                args.previews, args.replay_demo and args.demo_inputs)):
            p.error("Use --replay-demo or --demo-inputs on its own")
        if args.demo_inputs:
            try:
                demo_inputs(args.demo_inputs)
            except (OSError, EOFError, ValueError, wave.Error) as exc:
                p.exit(1, f"Demo inputs failed: {exc}\n")
            print("Wrote demo.wav and six matching transcripts with edit labels. No model was run.")
            return
        if args.replay_demo.suffix.lower() != ".html":
            p.error("Choose a new .html file for the player")
        try:
            with tempfile.TemporaryDirectory() as folder:
                audio, _ = demo(Path(folder))
                track = (HERE / "quality_demo.vtt").read_text(encoding="utf-8")
                page = player_page(track, audio, precomputed=True)
                with args.replay_demo.open("x", encoding="utf-8") as out:
                    out.write(page)
        except (OSError, EOFError, ValueError, wave.Error) as exc:
            p.exit(1, f"Demo failed: {exc}\n")
        print("Wrote the listening demo with precomputed ratings. No model was run.")
        return
    if args.demo and (args.audio or args.transcript or args.window_seconds):
        p.error("Use --demo without --audio, --transcript or --window-seconds")
    if not args.demo and not (args.audio and (args.transcript or args.window_seconds)):
        p.error("Supply --audio and either --transcript or --window-seconds")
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

            report, clips = review(audio, transcript, None if args.validate_only else infer, args.previews,
                                   window_seconds=args.window_seconds, chapters=args.chapters)
            rows = report["segments"]
            if args.validate_only:
                print(json.dumps({"total": len(rows), "ready": sum(r["status"] == "ready" for r in rows),
                                  "format": report["format"]}))
                return
            if args.demo:
                report["source"] = DEMO_SOURCE
            data = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
            page = render(report, clips)
            if args.quality_track:
                track = quality_track(report)
                player = player_page(track, audio if args.demo else None)
            if args.chapters:
                metadata = quality_chapters(report)
            args.output.mkdir(mode=0o700, parents=True)
            (args.output / "review.json").write_text(data + "\n", encoding="utf-8")
            (args.output / "review.html").write_text(page, encoding="utf-8")
            if args.quality_track:
                (args.output / "quality.vtt").write_bytes(track.encode("utf-8"))
                (args.output / "player.html").write_text(player, encoding="utf-8")
            if args.chapters:
                (args.output / "quality.ffmeta").write_bytes(metadata.encode("utf-8"))
            print(json.dumps({"total": len(rows), "scored": sum("rank" in r for r in rows), "previews": len(clips)}))
    except (OSError, EOFError, ImportError, ValueError, wave.Error, RuntimeError) as exc:
        p.exit(1, f"Review failed: {exc}\n")


if __name__ == "__main__":
    main()
