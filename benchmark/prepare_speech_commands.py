"""Prepare the publisher's dedicated 12-class Speech Commands v2 test archive."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile

DEMO = Path(__file__).resolve().parents[1] / "examples/tasks/speech_command/demo.json"
SHA256 = "cc2a00c1147c2254e9be3fa0f779d8c17421dc349b86366567a8edfa9acd51df"


def prepare(archive, output, expected_sha256=SHA256):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    template = json.loads(DEMO.read_text(encoding="utf-8"))
    labels = {key: key for key in template["criteria"] if key not in ("silence", "unknown")}
    labels.update({"_silence_": "silence", "_unknown_": "unknown"})
    output.parent.mkdir(parents=True, exist_ok=True)
    with archive.open("rb") as stream, tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != expected_sha256:
            raise ValueError(f"Unexpected SHA-256 for {archive}: {digest.hexdigest()}")
        stream.seek(0)
        staging = Path(temporary) / "dataset"
        staging.mkdir()
        rows = {}
        with tarfile.open(fileobj=stream, mode="r|gz") as bundle:
            for member in bundle:
                if member.isdir():
                    continue
                path = PurePosixPath(member.name)
                if not member.isfile():
                    raise ValueError(f"Unexpected archive entry: {member.name}")
                if str(path) in {"README.md", "LICENSE"}:
                    destination = staging / path
                elif len(path.parts) == 2 and path.parts[0] in labels and path.suffix == ".wav":
                    name = path.as_posix()
                    if name in rows:
                        raise ValueError(f"Duplicate audio ID: {name}")
                    audio = f"audio/{name}"
                    destination = staging / audio
                    rows[name] = {"id": name, "split": "test", "task_id": "speech_command",
                                  "request": {**template, "audio": [audio]}, "target": labels[path.parts[0]]}
                else:
                    raise ValueError(f"Unexpected archive path: {member.name}")
                destination.parent.mkdir(exist_ok=True, parents=True)
                with bundle.extractfile(member) as source, destination.open("xb") as sink:
                    shutil.copyfileobj(source, sink)
        if not rows:
            raise ValueError("Archive contains no test recordings")
        with (staging / "test.jsonl").open("x", encoding="utf-8") as manifest:
            for name in sorted(rows):
                manifest.write(json.dumps(rows[name], ensure_ascii=False) + "\n")
        staging.rename(output)
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory for test.jsonl and audio/")
    args = parser.parse_args()
    count = prepare(args.archive, args.output_dir)
    print(f"{count} test recordings prepared in {args.output_dir}")
