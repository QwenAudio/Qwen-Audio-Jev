"""Check labelled Jev manifests for shared IDs, recordings and optional source groups."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys
import wave

if __name__ == "__main__":
    # Use this checkout's JSONL reader even before installing a training environment.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qwen_audio_jev.data import load_examples
from qwen_audio_jev.hf_runner import digest_file


def fingerprint(path):
    """Ignore container metadata for PCM WAV. Compare other files byte for byte."""
    try:
        stream = wave.open(path, "rb")
    except (wave.Error, EOFError):
        return "file_bytes", digest_file(path)
    with stream:
        shape = (stream.getframerate(), stream.getnchannels(), stream.getsampwidth())
        frame_size = stream.getnchannels() * stream.getsampwidth()
        remaining = stream.getnframes()
        if not remaining:
            raise ValueError("empty PCM WAV")
        digest = hashlib.sha256()
        while remaining:
            count = min(remaining, max(1, (1 << 20) // frame_size))
            samples = stream.readframes(count)
            if len(samples) != count * frame_size:
                raise ValueError("truncated PCM WAV")
            digest.update(samples)
            remaining -= count
        return "pcm_wav", shape, digest.hexdigest()


def group_ids(row, key):
    provenance = row.get("provenance")
    group = provenance.get(key) if isinstance(provenance, dict) else None
    values = group if isinstance(group, list) else [group]
    if not values or any(type(v) not in (str, int) or not str(v).strip() for v in values):
        raise ValueError(f"{row['split']} record {row['id']!r} needs provenance.{key} "
                         "as a nonempty string, integer or list of these IDs")
    return [str(v).strip() for v in values]


def audio_keys(row, cache):
    """Yield a fingerprint for each slot, independent of its role."""
    for slot, audio in enumerate(row["request"]["audio"]):
        if audio not in cache:
            try:
                cache[audio] = fingerprint(audio)
            except (OSError, EOFError, wave.Error, ValueError) as exc:
                raise ValueError(f"{row['split']} record {row['id']!r} audio_{slot}: {exc}") from exc
        yield cache[audio]


def index_split(name, path, group_key, cache):
    rows = load_examples(path)
    index = {"ids": {}, "audio": {}}
    if group_key is not None:
        index["groups"] = {}
    for row in rows:
        record = {"id": row["id"]}
        if row["split"] != name:
            raise ValueError(f"{path}: record {row['id']!r} requires split={name}")
        index["ids"][row["id"]] = [record]
        if group_key is not None:
            for group in group_ids(row, group_key):
                index["groups"].setdefault(group, []).append(record)
        for slot, key in enumerate(audio_keys(row, cache)):
            index["audio"].setdefault(key, []).append({**record, "slot": slot})
    return index


def check_splits(paths, group_key=None):
    """Count distinct shared keys and affected records for each split pair."""
    cache = {}
    indexes = {name: index_split(name, path, group_key, cache) for name, path in paths.items()}
    report = {"status": "NO_OVERLAP_DETECTED", "group_key": group_key, "splits": {},
              "fingerprints": {"pcm_wav": 0, "file_bytes": 0}, "comparisons": []}
    for method, *_ in cache.values():
        report["fingerprints"][method] += 1
    for name, index in indexes.items():
        stats = {"records": len(index["ids"]), "unique_audio": len(index["audio"])}
        if group_key is not None:
            stats["unique_groups"] = len(index["groups"])
        report["splits"][name] = stats
    for first, second in combinations(indexes, 2):
        pair = {"splits": [first, second], "examples": {}}
        affected = {first: set(), second: set()}
        for kind, left in indexes[first].items():
            right = indexes[second][kind]
            examples = []
            count = 0
            for key, records in left.items():
                if key in right:
                    count += 1
                    affected[first].update(r["id"] for r in records)
                    affected[second].update(r["id"] for r in right[key])
                    if count <= 5:
                        examples.append([records[0], right[key][0]])
            pair[kind] = count
            if count:
                report["status"] = "OVERLAP"
                pair["examples"][kind] = examples
        pair["affected_records"] = {name: len(ids) for name, ids in affected.items()}
        report["comparisons"].append(pair)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--test", type=Path, help="Optional labelled test manifest")
    parser.add_argument("--group-key", help="Require a provenance field such as speaker_id on every row")
    args = parser.parse_args(argv)
    paths = {"train": args.train, "validation": args.validation}
    if args.test is not None:
        paths["test"] = args.test
    try:
        report = check_splits(paths, args.group_key)
    except (ValueError, OSError, EOFError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(report))
    return 1 if report["status"] == "OVERLAP" else 0


if __name__ == "__main__":
    sys.exit(main())
