"""Send 16 kHz mono PCM16LE from stdin to a local Flide Jev-Tiny server."""

import argparse
import base64
import http.client
import io
import json
from pathlib import Path
import sys
import uuid
import wave


RATE = 16_000
CHUNK = 2_560


def packets(source):
    """Read one sample ahead so an exact multiple can close on its last packet."""
    size = 2 * CHUNK
    pending = bytearray()
    while True:
        block = source.read(size + 2 - len(pending))
        if not block:
            if not pending:
                raise ValueError("empty PCM input")
            if len(pending) % 2:
                raise ValueError("incomplete 16-bit sample at end of input")
            yield bytes(pending), True
            return
        pending.extend(block)
        if len(pending) >= size + 2:
            yield bytes(pending[:size]), False
            del pending[:size]


def encode(pcm):
    data = io.BytesIO()
    with wave.open(data, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(pcm)
    return base64.b64encode(data.getvalue()).decode("ascii")


def send(connection, payload):
    connection.request("POST", "/v1/systemone", json.dumps(payload),
                       {"Content-Type": "application/json"})
    response = connection.getresponse()
    body = response.read()
    if response.status != 200:
        raise ValueError(f"Flide returned HTTP {response.status}. Start a new stream.")
    return json.loads(body)["stream"]


def decisions(source, task, connection):
    spec = json.loads(Path(__file__).with_name(f"streaming_{task}.json").read_bytes())
    question = {"type": spec["task"], "instructions": spec["question"]}
    if "criteria" in spec:
        question["criteria"] = spec["criteria"]
    stream_id = uuid.uuid4().hex
    samples = 0
    for number, (pcm, final) in enumerate(packets(source), 1):
        samples += len(pcm) // 2
        stream = send(connection, {
            "stream_id": stream_id,
            "streaming": True,
            "pad_final_chunk": final,
            "questions": {spec["question_id"]: question},
            "audio": [encode(pcm)],
        })
        # An expired or restarted session must not silently reset the timeline.
        if (stream["stream_id"] != stream_id or stream["sample_rate"] != RATE
                or stream["chunk_samples"] != CHUNK or stream["audio_samples"] != samples
                or stream["padded_samples"] != -samples % CHUNK or len(stream["steps"]) != 1):
            raise ValueError("unexpected stream or audio length")
        step = stream["steps"][0]
        if step["step"] != number or step["end_sample"] != samples:
            raise ValueError("out-of-order step or incorrect end sample")
        key = spec["task"]
        value = step["answer"][key]
        upper = 1 if task == "vad" else len(question["criteria"]) - 1
        if type(value) not in (int, float) or not 0 <= value <= upper:
            raise ValueError(f"invalid {key} result")
        field = "speech_probability" if task == "vad" else "expected_snr_level"
        yield {"step": number, "end_sample": samples, "seconds": samples / RATE,
               "padded_samples": stream["padded_samples"], field: value}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("vad", "snr"))
    args = parser.parse_args()
    connection = http.client.HTTPConnection("127.0.0.1", 8000, timeout=60)
    try:
        for row in decisions(sys.stdin.buffer, args.task, connection):
            print(json.dumps(row), flush=True)
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Live stream stopped: {exc}\n")
    finally:
        connection.close()


if __name__ == "__main__":
    main()
