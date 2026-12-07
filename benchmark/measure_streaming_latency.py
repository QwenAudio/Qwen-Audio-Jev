"""Measure native Tiny VAD with independently paced 20 ms PCM16 packets."""
import argparse
import csv
import queue
import threading
import time
import wave
from pathlib import Path

import numpy as np
import torch
from qwen_audio_jev import JevProcessor, JevStreamingSession
from qwen_audio_jev.hf.inference import load_inference_model

SAMPLE_RATE = 16000
PACKET_SAMPLES = 320
WINDOW_SAMPLES = 2560
PACKET_SECONDS = PACKET_SAMPLES / SAMPLE_RATE


def read_audio(path, max_windows):
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ValueError(f"{path}: expected a mono 16 kHz PCM16 WAV")
        windows = wav.getnframes() // WINDOW_SAMPLES
        if max_windows is not None:
            windows = min(windows, max_windows)
        if windows < 1:
            raise ValueError(f"{path}: at least 160 ms of audio is required")
        payload = wav.readframes(windows * WINDOW_SAMPLES)
    if len(payload) != windows * WINDOW_SAMPLES * 2:
        raise ValueError(f"{path}: truncated WAV")
    return np.frombuffer(payload, dtype="<i2").astype(np.int16, copy=True)


def vad_session(model, processor, use_cache=False):
    options = {"use_cache": True} if use_cache else {}  # Support earlier SDKs for baseline runs.
    return JevStreamingSession(model, processor, task="noul", question_id="vad",
                               question="Is human speech active now?", **options)


def measure(model, processor, audio, *, use_cache=False):
    session = vad_session(model, processor, use_cache)
    arrivals = queue.Queue()
    stop = threading.Event()
    packet_count = len(audio) // PACKET_SAMPLES
    start = time.perf_counter()

    def capture():
        # Release PCM on the source clock, including while inference is busy.
        for index in range(1, packet_count + 1):
            due = start + index * PACKET_SECONDS
            if stop.wait(max(0.0, due - time.perf_counter())):
                return
            arrivals.put(time.perf_counter())

    producer = threading.Thread(target=capture)
    producer.start()
    rows = []
    try:
        max_late = 0.0
        for index in range(1, packet_count + 1):
            arrived = arrivals.get()
            scheduled = index * PACKET_SECONDS
            max_late = max(max_late, arrived - start - scheduled)
            end = index * PACKET_SAMPLES
            began = time.perf_counter()
            output = session.push(audio[end - PACKET_SAMPLES:end])
            if end % WINDOW_SAMPLES:
                if output:
                    raise RuntimeError("Received a decision before the end of a window")
                continue
            if len(output) != 1 or output[0]["end_sample"] != end:
                raise RuntimeError(f"Missing or misaligned decision at sample {end}")
            probability = float(output[0]["response"]["answers"]["vad"]["noul"])
            ready = time.perf_counter()  # the probability is now available to the caller
            rows.append(dict(
                window=end // WINDOW_SAMPLES, audio_end_ms=end * 1000 // SAMPLE_RATE,
                last_packet_arrival_ms=(arrived - start) * 1000,
                max_packet_lateness_ms=max_late * 1000,
                last_push_start_ms=(began - start) * 1000,
                result_ready_ms=(ready - start) * 1000,
                result_lag_ms=(ready - start - scheduled) * 1000,
                speech_probability=probability,
            ))
            max_late = 0.0
        if session.finish():
            raise RuntimeError("Unexpected decision after the last complete window")
    finally:
        stop.set()
        producer.join()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="local Tiny checkpoint directory")
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    parser.add_argument("--decoder-cache", action="store_true", help="use the incremental native decoder (SDK 0.6+)")
    parser.add_argument("--threads", type=int, default=4, help="PyTorch intra-op CPU threads")
    parser.add_argument("--max-windows", type=int, help="limit each WAV to this many 160 ms windows")
    parser.add_argument("--warmup-windows", type=int, default=0, metavar="N",
                        help="run N silent windows in a separate session before timing")
    parser.add_argument("--output", type=Path, required=True, help="new CSV file")
    parser.add_argument("wav", nargs="+", type=Path)
    args = parser.parse_args()
    if args.threads < 1 or (args.max_windows is not None and args.max_windows < 1):
        parser.error("--threads and --max-windows must be positive")
    if args.warmup_windows < 0:
        parser.error("--warmup-windows must be nonnegative")
    if args.output.exists():
        parser.error(f"{args.output} already exists")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    before = time.perf_counter()
    processor = JevProcessor.from_pretrained(args.model, max_length=2048)
    model = load_inference_model(args.model, args.device).eval()
    print(f"Model and processor load: {time.perf_counter() - before:.3f} s", flush=True)
    if args.warmup_windows:
        before = time.perf_counter()
        session = vad_session(model, processor, args.decoder_cache)
        silence = np.zeros(WINDOW_SAMPLES, dtype=np.int16)
        for _ in range(args.warmup_windows):
            if len(session.push(silence)) != 1:
                raise RuntimeError("Missing warm-up decision")
        if session.finish():
            raise RuntimeError("Unexpected partial warm-up window")
        print(f"Warm-up on silence: {time.perf_counter() - before:.3f} s", flush=True)

    all_rows = []
    for run, wav in enumerate(args.wav, start=1):
        audio = read_audio(wav, args.max_windows)
        rows = measure(model, processor, audio, use_cache=args.decoder_cache)
        all_rows.extend(dict(run=run, wav=wav.name, **row) for row in rows)
        lag = np.array([r["result_lag_ms"] for r in rows])
        print(f"{wav.name}: {len(lag)} windows, median lag {np.median(lag):.1f} ms, "
              f"p95 {np.percentile(lag, 95):.1f} ms, {sum(lag <= 160)}/{len(lag)} "
              f"ready within the following 160 ms", flush=True)
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=all_rows[0])
        writer.writeheader()
        writer.writerows(all_rows)


if __name__ == "__main__":
    main()
