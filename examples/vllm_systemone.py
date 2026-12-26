"""Send one trusted local Jev WAV request to a loopback vLLM server."""

import argparse
import base64
import json
from pathlib import Path
from urllib.request import Request, urlopen
import wave

from qwen_audio_jev.protocol import normalize_request


def wav_url(filename):
    with wave.open(filename, "rb") as audio:
        if not 0 < audio.getnframes() <= 600 * audio.getframerate():
            raise ValueError("Use a nonempty WAV of at most 600 seconds")
    return "data:audio/wav;base64," + base64.b64encode(Path(filename).read_bytes()).decode("ascii")


def payload_for(path):
    data = normalize_request(json.loads(path.read_text(encoding="utf-8")), base_dir=path.parent)
    if data.get("streaming"):
        raise ValueError("This vLLM endpoint accepts complete recordings only")
    question = {"type": data["task"], "instructions": data["question"]}
    # Jev's numeric Noul default means to use the server's built-in descriptions.
    if data["task"] != "noul" or data["criteria"] != [0, 1]:
        question["criteria"] = data["criteria"]
    roles = [{"id": f"audio_{i}", "role": role} for i, role in enumerate(data["audio_roles"])]
    return {
        "state": {"audio": roles},
        "questions": {data["question_id"]: question},
        "audio": [wav_url(name) for name in data["audio"]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path, help="Local SDK JSON request with one or two PCM WAVs")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    payload = payload_for(args.request)
    request = Request(
        f"http://127.0.0.1:{args.port}/v1/systemone",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=120) as response:
        result = json.load(response)
    if result["answers"].keys() != payload["questions"].keys():
        raise ValueError("Unexpected question IDs in vLLM response")
    print(json.dumps(result["answers"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
