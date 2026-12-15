"""Hold out validation rows from a labelled training pool, keeping related recordings together."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

if __package__:
    from .check_splits import audio_keys, group_ids
else:
    here = Path(__file__).resolve().parent
    sys.path[:0] = [str(here.parent / "src"), str(here)]
    from check_splits import audio_keys, group_ids

from qwen_audio_jev.data import load_examples, write_jsonl


def connected_groups(rows, group_key):
    """Merge links transitively, including pairs that bridge two different speakers."""
    parent = {row["id"]: row["id"] for row in rows}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    cache, first = {}, {}
    for row in rows:
        # Group IDs are strings and audio fingerprints are tuples, so the keys cannot collide.
        keys = group_ids(row, group_key)
        keys.extend(audio_keys(row, cache))
        for key in keys:
            other = first.setdefault(key, row["id"])
            parent[find(other)] = find(row["id"])

    groups = {}
    for key in parent:
        groups.setdefault(find(key), []).append(key)
    if len(groups) < 2:
        raise ValueError("All rows are connected by group IDs or shared audio. Supply independent recordings.")
    return list(groups.values())


def select_validation(groups, size, seed):
    # Rank by a stable member ID so input order, path names and Python's hash seed do not matter.
    def rank(group):
        return hashlib.sha256(f"{seed}:{min(group)}".encode()).digest()

    selected = set()
    ordered = sorted(groups, key=rank)
    for group in ordered:
        if len(selected) + len(group) <= size:
            selected.update(group)
            if len(selected) == size:
                return selected
    if not selected:
        return set(min(ordered, key=len))

    # Greedy selection can miss a feasible quota (e.g. 4, 2, 3 for a target of 5).
    # Track one way to reach each subtotal. Groups of the same size are interchangeable,
    # so each pass can add up to the entire bucket in rank order.
    buckets = {}
    for group in ordered:
        buckets.setdefault(len(group), []).append(group)
    previous = {0: None}
    for width, bucket in buckets.items():
        for start in list(previous):
            for count in range(1, len(bucket) + 1):
                total = start + count * width
                if total > size or total in previous:
                    break  # An existing subtotal can extend this sequence itself.
                previous[total] = (start, width)
        if size in previous:
            break
    selected = set()
    total = max(previous)
    while total:
        start, width = previous[total]
        for group in buckets[width][:(total - start) // width]:
            selected.update(group)
        total = start
    return selected


def stratified_validation(rows, groups, size, seed):
    """Allocate a validation quota per Choice class without breaking any links."""
    criteria = rows[0]["request"]["criteria"]
    labels = {}
    for row in rows:
        request = row["request"]
        if (request["task"] != "choice" or request.get("streaming")
                or list(request["criteria"].items()) != list(criteria.items())):
            raise ValueError("--stratify-choice requires offline Choice rows with the same ordered criteria")
        labels[row["id"]] = row["target"]

    buckets = {label: [] for label in criteria}
    for group in groups:
        targets = {labels[key] for key in group}
        if len(targets) != 1:
            raise ValueError("A group has multiple labels. Omit --stratify-choice to keep it intact.")
        buckets[targets.pop()].append(group)
    if any(len(bucket) < 2 for bucket in buckets.values()):
        raise ValueError("Each Choice class needs at least two independent groups for --stratify-choice")
    if min(size, len(rows) - size) < len(buckets):
        raise ValueError("Leave room for each class in both splits when setting --validation-size")

    # Round proportional quotas, reserving at least one row per class on each side.
    counts = {label: sum(map(len, bucket)) for label, bucket in buckets.items()}
    quota = {k: max(1, size * n // len(rows)) for k, n in counts.items()}
    while sum(quota.values()) != size:
        step = 1 if sum(quota.values()) < size else -1
        eligible = (k for k in counts if 0 < quota[k] + step < counts[k])
        label = max(eligible, key=lambda k: step * (size * counts[k] - quota[k] * len(rows)))
        quota[label] += step
    selected = set()
    for label, bucket in buckets.items():
        selected.update(select_validation(bucket, quota[label], seed))
    return selected


def relative_audio(path, directory):
    try:
        return Path(os.path.relpath(path, directory)).as_posix()
    except ValueError:
        # Windows cannot express a relative path across drives.
        return path


def split_train(train, out_dir, group_key, size, seed, stratify=False):
    rows = load_examples(train, training=True)
    if not 0 < size < len(rows):
        raise ValueError("--validation-size must be positive and smaller than the training pool")
    groups = connected_groups(rows, group_key)
    if stratify:
        selected = stratified_validation(rows, groups, size, seed)
    else:
        selected = select_validation(groups, size, seed)
    output = {"train": [], "validation": []}
    directory = out_dir.expanduser()
    base = directory.resolve()
    for row in rows:
        if row["id"] in selected:
            row["split"] = "validation"
        request = row["request"]
        request["audio"] = [relative_audio(path, base) for path in request["audio"]]
        # Check arbitrary metadata too, before creating either output file.
        json.dumps(row, ensure_ascii=False, allow_nan=False).encode("utf-8")
        output[row["split"]].append(row)

    directory.mkdir(parents=True, exist_ok=False)
    for name, records in output.items():
        write_jsonl(directory / f"{name}.jsonl", records)
    report = {"seed": seed, "group_key": group_key, "components": len(groups), "stratify_choice": stratify,
              "requested_validation": size, "train": len(output["train"]), "validation": len(selected)}
    if len(selected) != size:
        report["warning"] = "Kept groups intact. Check the actual validation size before training."
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True, help="Input JSONL with split=train on every row")
    parser.add_argument("--out-dir", type=Path, required=True, help="New directory for train.jsonl and validation.jsonl")
    parser.add_argument("--group-key", required=True, help="Provenance field, e.g. speaker_id")
    parser.add_argument("--validation-size", type=int, required=True, help="Target number of validation rows")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stratify-choice", action="store_true",
                        help="Represent every Choice class on both sides. Requires single-label groups.")
    args = parser.parse_args(argv)
    try:
        report = split_train(args.train, args.out_dir, args.group_key, args.validation_size, args.seed,
                             args.stratify_choice)
    except (OSError, EOFError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
