"""Optional local transcription of Jev speech regions with faster-whisper 1.2.1."""
import math
import re
import wave


RATE = 16000
MAX_SAMPLES = 30 * RATE
BATCH = 8


def seconds(sample):
    # The batched pipeline uses int(seconds * sampling_rate), not round().
    value = sample / RATE
    if int(value * RATE) < sample:
        value = math.nextafter(value, math.inf)
    return value


def batched_clips(spans):
    """Keep the WAV clock and split long intervals without losing the tail."""
    clips = []
    for start, end in spans:
        length = end - start
        if length < RATE // 100:  # No complete 10 ms feature frame.
            continue
        # Equal parts avoid sending e.g. a lone sample after a 30 s clip.
        parts = (length + MAX_SAMPLES - 1) // MAX_SAMPLES
        left = start
        for i in range(1, parts + 1):
            right = start + length * i // parts
            clips.append({"start": seconds(left), "end": seconds(right)})
            left = right
    # Both None and [] can make faster-whisper process the entire file.
    # The caller must skip the decoder when the plan is empty.
    return clips or None


def decode(transcribe, audio, clips, language, vocab):
    """Request one text per clip. Recover exact times before millisecond rounding."""
    # without_timestamps sets the prompt. The decoder can still emit timestamp
    # tokens, which would split a clip or change its duration. Keep the normal
    # non-speech suppression (-1) and use this model's own timestamp IDs.
    suppress = [-1] + [idx for token, idx in vocab.items()
                       if re.fullmatch(r"<\|[0-9]{1,2}\.[0-9]{2}\|>", token)]
    rows = []
    for i in range(0, len(clips), BATCH):
        # 1.2.1 builds all features before decoding the first batch.
        batch = clips[i:i + BATCH]
        segments, _ = transcribe(audio, language=language, clip_timestamps=batch, batch_size=BATCH,
                                 vad_filter=False, without_timestamps=True, suppress_tokens=suppress)
        for clip, segment in zip(batch, segments, strict=True):
            # Do not silently attach text to another region if the API changes.
            start, end = (int(clip[key] * RATE) / RATE for key in ("start", "end"))
            if abs(segment.start - start) > 0.001 or abs(segment.end - end) > 0.001:
                raise ValueError("Unexpected faster-whisper timestamps. Use faster-whisper 1.2.1.")
            rows.append({"start": start, "end": end, "text": segment.text})
    return rows


def transcribe_local(model_dir, language, clips, path, pcm, count):
    if not clips:
        return []
    # A missing tokenizer can otherwise cause a second download at model load.
    for filename in ("model.bin", "config.json", "tokenizer.json"):
        if not (model_dir / filename).is_file():
            raise ValueError(f"Supply a local faster-whisper model directory containing {filename}")
    try:
        import numpy as np
        from faster_whisper import BatchedInferencePipeline, WhisperModel
    except ImportError as exc:
        raise ValueError("Install faster-whisper==1.2.1 for local transcription") from exc

    if pcm is None:
        with wave.open(str(path), "rb") as wav:
            if wav.getparams()[:4] != (1, 2, RATE, count):
                raise ValueError("WAV changed before transcription")
            pcm = wav.readframes(count)
    if len(pcm) != count * 2:
        raise ValueError("Truncated WAV")
    audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    try:
        model = WhisperModel(str(model_dir.resolve()), device="cpu", compute_type="int8",
                             local_files_only=True)
    except Exception as exc:
        # Tokenizers can raise a plain Exception on truncated JSON or an LFS pointer.
        raise ValueError(f"Cannot load the local faster-whisper model and tokenizer: {exc}") from exc
    if language not in model.supported_languages:
        raise ValueError("Choose a language code supported by this faster-whisper model")
    pipeline = BatchedInferencePipeline(model=model)
    return decode(pipeline.transcribe, audio, clips, language, model.hf_tokenizer.get_vocab())
