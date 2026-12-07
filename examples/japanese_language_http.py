"""Ask a local Jev-Tiny HTTP server about the language of two WAV files."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Barrier
from urllib.request import Request, urlopen

QUESTION = "audio_0 で話されている言語は何ですか？"
LABELS = ("日本語", "英語")


def request_for(path, question_id, url):
    audio = base64.b64encode(path.read_bytes()).decode("ascii")
    question = {"type": "choice", "instructions": QUESTION, "criteria": dict.fromkeys(LABELS)}
    payload = {"questions": {question_id: question}, "audio": ["data:audio/wav;base64," + audio],
               "audio_roles": ["input"]}
    return Request(url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                   headers={"Content-Type": "application/json"})


def decide(question_id, request, barrier=None):
    if barrier is not None:
        barrier.wait(timeout=10)
    with urlopen(request, timeout=120) as response:
        answers = json.load(response)["answers"]
    if set(answers) != {question_id}:
        raise ValueError(f"Unexpected question IDs for {question_id}: {list(answers)}")
    answer = answers[question_id]
    if answer["type"] != "choice" or set(answer["probabilities"]) != set(LABELS):
        raise ValueError(f"Unexpected choice response for {question_id}: {answer}")
    return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path, nargs=2, help="two local WAV files")
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1/systemone")
    args = parser.parse_args()
    requests = [(qid, request_for(path, qid, args.url))
                for qid, path in zip(("clip_1", "clip_2"), args.wav)]
    sequential = [decide(qid, request) for qid, request in requests]
    barrier = Barrier(len(requests))
    with ThreadPoolExecutor(max_workers=len(requests)) as pool:
        pending = [pool.submit(decide, qid, request, barrier) for qid, request in requests]
        concurrent = [future.result() for future in pending]
    for (qid, _), path, first, second in zip(requests, args.wav, sequential, concurrent):
        print(json.dumps({"question_id": qid, "wav": str(path), "sequential": first,
                          "concurrent": second}, ensure_ascii=False))


if __name__ == "__main__":
    main()
