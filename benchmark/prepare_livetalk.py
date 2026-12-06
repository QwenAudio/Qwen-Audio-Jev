"""Prepare all 232 NISQA_TEST_LIVETALK recordings and their human overall MOS."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import csv
import hashlib
from http.client import IncompleteRead
import json
import io
import math
import os
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

SPLIT = "NISQA_TEST_LIVETALK"
URL = "https://zenodo.org/records/4728081/files/NISQA_Corpus.zip"
ARCHIVE_BYTES = 15945499507
SOURCE_FILES_SHA256 = "37eb1c370181cd3df9a7e0f8dd0c63347718d35bdb28613f4e9667d97ba32a15"
QUESTION = Path(__file__).resolve().parents[1] / "examples/tasks/quality/demo.json"


class CorpusRanges(io.RawIOBase):
    """Seek in the fixed Zenodo ZIP using HTTP ranges; BufferedReader reuses nearby bytes."""

    def __init__(self):
        super().__init__()
        self.offset = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=os.SEEK_SET):
        base = {os.SEEK_SET: 0, os.SEEK_CUR: self.offset, os.SEEK_END: ARCHIVE_BYTES}[whence]
        if base + offset < 0:
            raise ValueError("Negative seek in corpus archive")
        self.offset = base + offset
        return self.offset

    def readinto(self, buffer):
        size = min(len(buffer), ARCHIVE_BYTES - self.offset)
        if size <= 0:
            return 0
        start, end = self.offset, self.offset + size - 1
        byte_range = f"{start}-{end}"
        request = Request(f"{URL}?range={byte_range}", headers={"Range": f"bytes={byte_range}"})
        for attempt in range(4):
            try:
                with urlopen(request, timeout=20) as response:
                    if response.status != 206 or response.headers.get("Content-Range") != (
                        f"bytes {byte_range}/{ARCHIVE_BYTES}"
                    ):
                        raise ValueError("The source did not return the requested ZIP range.")
                    data = response.read(size + 1)
                if len(data) != size:
                    raise OSError("Incomplete ZIP range")
                buffer[:size] = data
                self.offset += size
                return size
            except (OSError, IncompleteRead) as error:
                if (isinstance(error, HTTPError) and error.code < 500 and error.code != 429) or attempt == 3:
                    raise
                time.sleep(2**attempt)


def extract_split(archive, destination):
    prefix = f"NISQA_Corpus/{SPLIT}/"
    hashes = []
    for member in archive.infolist():
        if not member.filename.startswith(prefix) or member.is_dir():
            continue
        relative = Path(member.filename.removeprefix("NISQA_Corpus/"))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Invalid archive path: {member.filename}")
        data = archive.read(member)
        filename = destination / relative
        filename.parent.mkdir(parents=True, exist_ok=True)
        with filename.open("xb") as output:
            output.write(data)
        hashes.append((relative.as_posix(), hashlib.sha256(data).hexdigest()))
    lines = "".join(f"{digest}  {name}\n" for name, digest in sorted(hashes))
    if hashlib.sha256(lines.encode()).hexdigest() != SOURCE_FILES_SHA256:
        raise ValueError("The extracted files differ from the published LIVETALK split.")


def make_rows(source):
    votes = defaultdict(dict)
    with (source / f"{SPLIT}_listening_test_ratings.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f, delimiter=";"):
            clip = row["Condition"] + ".wav"
            judge, value = row["PID"], int(row["QOE"])
            if judge in votes[clip] or not 1 <= value <= 5:
                raise ValueError(f"Invalid listener vote for {clip}")
            votes[clip][judge] = value

    question = json.loads(QUESTION.read_text(encoding="utf-8"))
    rows = []
    with (source / f"{SPLIT}_file.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in sorted(csv.DictReader(f), key=lambda field: field["filename_deg"]):
            clip = row["filename_deg"]
            ratings = votes.pop(clip, {})
            mos = float(row["mos"])
            if len(ratings) != 24 or not math.isclose(sum(ratings.values()) / 24, mos, rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Overall MOS disagrees with listener votes for {clip}")
            path = f"source/{SPLIT}/deg/{clip}"
            rows.append({"id": clip, "task_id": "quality", "split": "test",
                         "request": {**question, "audio": [path]}, "target": mos - 1})
    if len(rows) != 232 or votes:
        raise ValueError("Expected the 232 recordings in the official LIVETALK split.")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New dataset directory")
    parser.add_argument("--archive", type=Path, help="Local NISQA_Corpus.zip (default: fetch only LIVETALK)")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        root = Path(temp) / "prepared"
        with ExitStack() as stack:
            if args.archive:
                file = args.archive
            else:
                file = stack.enter_context(io.BufferedReader(CorpusRanges(), buffer_size=4 * 1024**2))
            archive = stack.enter_context(ZipFile(file))
            extract_split(archive, root / "source")
        rows = make_rows(root / "source" / SPLIT)
        with (root / "test.jsonl").open("w", encoding="utf-8", newline="\n") as out:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=out)
        root.rename(args.output)
    print(f'Prepared {len(rows)} recordings in {args.output / "test.jsonl"}')


if __name__ == "__main__":
    main()
