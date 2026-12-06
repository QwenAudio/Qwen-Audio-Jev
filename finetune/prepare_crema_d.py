"""Build actor-disjoint Noul manifests from CREMA-D audio-only listener votes."""
import argparse
import csv
import hashlib
import io
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import wave


SOURCE = "https://github.com/CheyneyComputerScience/CREMA-D/tree/1658cd342dff90010aa843eaeebd53610a08b1dc"
VOTE_SHA256 = "774d9d759cb5caf2542758a39eca8c0f1d2777f9987ff5d5adf8066d192f377b"
# The publisher flags these four MP3 presentations as silent, missing or mislabeled.
EXCLUDED_PRESENTATIONS = {
    "1076_MTI_NEU_XX", "1076_MTI_SAD_XX", "1064_TIE_SAD_XX", "1064_IEO_DIS_MD",
}
EMOTIONS = {
    "anger": ("A", "angry"), "disgust": ("D", "disgusted"), "fear": ("F", "fearful"),
    "joy": ("H", "happy"), "neutral": ("N", "neutral"), "sadness": ("S", "sad"),
}


def voice_rows(table):
    data = table.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != VOTE_SHA256:
        raise ValueError(f"Expected the published CREMA-D tabulatedVotes.csv from {SOURCE}")
    # Upstream tabulateVotesV2.r encodes row IDs as 100000 * queryType + clipNum.
    # Only queryType 1 used the voice alone. The other two modes reuse the filenames.
    return [r for r in csv.DictReader(io.StringIO(data.decode("utf-8")))
            if int(r[""]) // 100000 == 1]


def actor_splits(rows):
    actors = {row["fileName"].split("_")[0] for row in rows}
    # Keep the actor featured in the project's five examples separate from every split.
    actors.remove("1001")
    ordered = sorted(actors, key=lambda actor: hashlib.sha256(
        f"jev-cremad-voice-v1:{actor}".encode("ascii")).digest())
    return {"demo": ["1001"], "validation": ordered[:9], "test": ordered[9:18],
            "train": ordered[18:]}


def record(row, audio_dir, output, emotion, split):
    name = row["fileName"]
    audio = audio_dir / (name + ".wav")
    try:
        with wave.open(str(audio), "rb") as wav:
            if wav.getnframes() < 1:
                raise ValueError(f"Empty recording: {audio}")
            wav.setpos(wav.getnframes() - 1)
            if len(wav.readframes(1)) != wav.getnchannels() * wav.getsampwidth():
                raise ValueError(f"Truncated recording: {audio}")
    except (EOFError, wave.Error) as error:
        raise ValueError(f"Expected a downloaded WAV at {audio}; check Git LFS") from error
    try:
        path = Path(os.path.relpath(audio, output)).as_posix()
    except ValueError:  # Windows paths on different volumes
        path = audio.as_posix()
    code, adjective = EMOTIONS[emotion]
    votes = {key: int(row[key]) for key in "ADFHNS"}
    total = int(row["numResponses"])
    if min(votes.values()) < 0 or total <= 0 or sum(votes.values()) != total:
        raise ValueError(f"Inconsistent listener counts for {name}")
    return {
        "id": f"{name}-{code}", "split": split,
        "request": {"task": "noul", "question_id": "listener_vote",
                    "question": f"Would a listener hearing only audio_0 describe the delivery as {adjective}?",
                    "criteria": [0, 1], "audio": [path]},
        "target": votes[code] / total,
        "provenance": {"source_id": name, "actor": name.split("_")[0],
                       "voice_votes": votes, "num_listeners": total},
    }


def prepare(corpus, output, emotion):
    corpus, output = corpus.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    annotations = voice_rows(corpus / "processedResults" / "tabulatedVotes.csv")
    rows = [row for row in annotations if row["fileName"] not in EXCLUDED_PRESENTATIONS]
    groups = actor_splits(rows)
    split_for = {actor: split for split, actors in groups.items() for actor in actors}
    counts = Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "manifests"
        stage.mkdir()
        for split in groups:
            with (stage / f"{split}.jsonl").open("w", encoding="utf-8") as out:
                for row in rows:
                    if split_for[row["fileName"].split("_")[0]] != split:
                        continue
                    item = record(row, corpus / "AudioWAV", output, emotion, split)
                    out.write(json.dumps(item, ensure_ascii=False) + "\n")
                    counts[split] += 1
        report = {"source": SOURCE, "license": "ODbL-1.0 / DbCL-1.0",
                  "votes_sha256_lf": VOTE_SHA256, "emotion": emotion,
                  "excluded_presentations": sorted(EXCLUDED_PRESENTATIONS),
                  "actors": groups, "clips": dict(counts)}
        (stage / "splits.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True, help="CREMA-D checkout containing AudioWAV and processedResults")
    parser.add_argument("--output", type=Path, required=True, help="New directory for manifests and split report")
    parser.add_argument("--emotion", choices=EMOTIONS, default="joy")
    args = parser.parse_args()
    result = prepare(args.corpus, args.output, args.emotion)
    print(json.dumps(result["clips"]))
