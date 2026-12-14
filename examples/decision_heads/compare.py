"""Compare a portable decision head with the original Jev-Tiny on a local CPU."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile
import zlib

from qwen_audio_jev import JevModel
from qwen_audio_jev.decision_head import read_descriptor
from qwen_audio_jev.protocol import normalize_request


MAX_BYTES = 200 * 1024
TINY_RECEIPT = "06272070fb934bd781090aa51eb609f36605557d20a7a0ff9f4a4bd1129ee520"


def _unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field in head package")
    return obj


def _object(archive, name, limit):
    if archive.getinfo(name).file_size > limit:
        raise ValueError(f"{name} exceeds {limit} bytes")
    value = json.loads(archive.read(name).decode("utf-8"), object_pairs_hook=_unique_fields)
    if not isinstance(value, dict):
        raise ValueError(f"{name} must contain a JSON object")
    json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return value


def _read_package(package, directory):
    # Only read the three data files. Never extract paths from an archive.
    with Path(package).expanduser().open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("Head package exceeds 200 KiB")
    with ZipFile(io.BytesIO(data)) as archive:
        entries = archive.infolist()
        names = set(archive.namelist())
        if (len(entries) != 3 or len(names) != 3
                or not {"decision-head.json", "request.json"} <= names
                or sum(item.file_size for item in entries) > MAX_BYTES):
            raise ValueError("Expected two JSON files and one head, at most 200 KiB unpacked")
        for item in entries:
            if (not item.file_size or item.filename != item.orig_filename or item.flag_bits & 1
                    or item.compress_type not in (ZIP_STORED, ZIP_DEFLATED)
                    or stat.S_IFMT(item.external_attr >> 16) not in (0, stat.S_IFREG)):
                raise ValueError("Expected ordinary, nonempty, unencrypted ZIP entries")

        descriptor = _object(archive, "decision-head.json", 2048)
        path = directory / "decision-head.json"
        path.write_text(json.dumps(descriptor), encoding="utf-8")
        spec = read_descriptor(path)
        if spec["base_receipt_sha256"] != TINY_RECEIPT or descriptor["weights"] not in names:
            raise ValueError("Expected the original Tiny base and the named head file")
        weights = archive.read(descriptor["weights"])
        if hashlib.sha256(weights).hexdigest() != spec["sha256"]:
            raise ValueError("Decision head SHA-256 mismatch")
        template = _object(archive, "request.json", 8192)
        required = {"task", "question_id", "question", "criteria"}
        if (not required <= template.keys() or template.keys() - required - {"audio_roles", "score_values"}
                or template["task"] != spec["task"]):
            raise ValueError("Expected a matching request template without audio paths")

    # Give even a valid archive member a fixed local filename on every platform.
    descriptor["weights"] = "head.safetensors"
    path.write_text(json.dumps(descriptor), encoding="utf-8")
    (directory / "head.safetensors").write_bytes(weights)
    return template, path, spec["sha256"]


def compare(package, audio, *, checkpoint=None, validate_only=False):
    """Use the same question, option order and audio for both CPU runs."""
    with TemporaryDirectory() as tmp:
        template, descriptor, digest = _read_package(package, Path(tmp))
        roles = template.get("audio_roles", ["input"])
        if not isinstance(roles, list) or not 1 <= len(roles) <= 2:
            raise ValueError("Expected one or two audio roles in request.json")
        if len(audio) != len(roles):
            raise ValueError(f"Expected {len(roles)} audio files in role order {roles}, got {len(audio)}")
        request = normalize_request({**template, "audio": [str(p) for p in audio]})
        result = {"request": template, "sha256": digest}
        if validate_only:
            return dict(result, status="VALIDATED")

        # Run the adapted model first so a base or tensor mismatch fails early.
        for key, head in (("adapted", descriptor), ("original", None)):
            model = JevModel(checkpoint, gpus=0, decision_head=head)
            result[key] = model.infer(request)["answers"][request["question_id"]]
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", help="Tiny portable head ZIP")
    parser.add_argument("audio", nargs="+", help="One or two local recordings in role order")
    parser.add_argument("--checkpoint", help="Local Tiny directory (default: JEV_CHECKPOINT)")
    parser.add_argument("--validate-only", action="store_true",
                        help="Check package metadata, digest and paths without loading a checkpoint")
    args = parser.parse_args()
    try:
        result = compare(args.package, args.audio, checkpoint=args.checkpoint,
                         validate_only=args.validate_only)
    except (BadZipFile, OSError, ValueError, KeyError, RuntimeError, TypeError,
            OverflowError, EOFError, zlib.error) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
