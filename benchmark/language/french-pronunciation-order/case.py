"""Prepare the French word recordings or score a native SDK batch."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


CASE = json.loads(Path(__file__).with_name("case.json").read_text(encoding="utf-8"))


def download(clip):
    request = Request(clip["original"], headers={
        "User-Agent": "QwenAudioJev/1.0 (https://github.com/QwenAudio/Qwen-Audio-Jev)"
    })
    for attempt in range(3):
        try:
            with urlopen(request, timeout=30) as response:
                return response.read(clip["bytes"] + 1)
        except HTTPError as error:
            wait = error.headers.get("Retry-After", "15")
            if error.code != 429 or attempt == 2 or not wait.isdecimal() or int(wait) > 120:
                raise
            time.sleep(max(1, int(wait)))


def prepare(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        target = output if output.exists() else Path(temporary) / "input"
        if target != output:
            (target / "audio").mkdir(parents=True)
        requests = []
        for number, clip in enumerate(CASE["recordings"], 1):
            name = f"audio/call-{number:02}.wav"
            path = target / name
            if target == output:
                audio = path.read_bytes()
            else:
                audio = download(clip)
            if len(audio) != clip["bytes"] or hashlib.sha256(audio).hexdigest() != clip["sha256"]:
                raise ValueError(f"Audio size or SHA-256 mismatch for {name}")
            if target != output:
                path.write_bytes(audio)
            for order in CASE["orders"]:
                requests.append(dict(task="choice", question_id=CASE["question_id"],
                                     question=CASE["question"],
                                     criteria={key: CASE["criteria"][key] for key in order},
                                     audio=[name]))
        data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in requests).encode("utf-8")
        manifest = target / "requests.jsonl"
        if target == output:
            if manifest.read_bytes() != data:
                raise ValueError(f"Requests differ in existing directory {output}")
        else:
            manifest.write_bytes(data)
            target.rename(output)
    print(output / "requests.jsonl")


def score(path):
    results = [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()]
    if len(results) != 2 * len(CASE["recordings"]):
        raise ValueError("Expected two decisions for every recording")
    models = {row["response"]["model"] for row in results}
    if len(models) != 1:
        raise ValueError("Expected one model per results file")
    groups = defaultdict(list)
    for index, clip in enumerate(CASE["recordings"]):
        votes = []
        for offset, order in enumerate(CASE["orders"]):
            line = 2 * index + offset + 1
            row = results[line - 1]
            qid = CASE["question_id"]
            if row["line"] != line or row["question_id"] != qid:
                raise ValueError(f"Unexpected line number or question ID at line {line}")
            answer = row["response"]["answers"][qid]
            probs = answer["probabilities"]
            if answer["type"] != "choice" or list(probs) != order:
                raise ValueError(f"Unexpected response type or candidate order at line {line}")
            if not all(math.isfinite(p) and 0 <= p <= 1 for p in probs.values()) or not math.isclose(
                    sum(probs.values()), 1.0, abs_tol=0.005):
                raise ValueError(f"Invalid probabilities at line {line}")
            if probs.get(answer["choice"]) != max(probs.values()):
                raise ValueError(f"Choice does not match the highest probability at line {line}")
            votes.append(answer)
        groups[clip["word"]].append((clip["reference"], votes))

    def counts(pairs):
        correct = [0, 0]
        changed = mean_correct = mean_ties = 0
        for reference, (first, second) in pairs:
            for i, answer in enumerate((first, second)):
                correct[i] += answer["choice"] == reference
            changed += first["choice"] != second["choice"]
            ca, fr = ((first["probabilities"][key] + second["probabilities"][key]) / 2
                      for key in ("fr_CA", "fr_FR"))
            if ca == fr:
                mean_ties += 1
            else:
                mean_correct += reference == ("fr_CA" if ca > fr else "fr_FR")
        return dict(recordings=len(pairs), correct_by_order=correct, changed_on_reversal=changed,
                    aligned_mean_correct=mean_correct, aligned_mean_ties=mean_ties)

    return {"model": models.pop(), "all": counts([p for pairs in groups.values() for p in pairs]),
            "by_word": {word: counts(pairs) for word, pairs in groups.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare", help="download or verify the eight source WAVs").add_argument("directory", type=Path)
    sub.add_parser("score", help="summarize a 16-line native SDK response").add_argument("results", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.directory)
    else:
        print(json.dumps(score(args.results), indent=2, ensure_ascii=False))
