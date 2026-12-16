"""Export labelled Jev Choice JSONL with ordered options for Arrow-based readers."""
import argparse
import json
from pathlib import Path
import sys

if __package__:
    from .split_train import relative_audio
else:
    here = Path(__file__).resolve().parent
    sys.path[:0] = [str(here.parent / "src"), str(here)]
    from split_train import relative_audio

from qwen_audio_jev.data import load_examples, write_jsonl


def export_choice_records(source, output):
    rows = load_examples(source)
    output = Path(output).expanduser()
    directory = output.parent.resolve()
    for row in rows:
        request = row["request"]
        if request["task"] != "choice":
            raise ValueError(f"Expected Choice examples, got {request['task']} for row {row['id']!r}")
        # Arrow can merge object keys across rows. Store each option as a list
        # element so order, membership and null descriptions survive together.
        request["criteria"] = [
            {"name": name, "description": description}
            for name, description in request["criteria"].items()
        ]
        request["audio"] = [relative_audio(path, directory) for path in request["audio"]]
        # Validate metadata before opening the output, including the last row.
        json.dumps(row, ensure_ascii=False, allow_nan=False).encode("utf-8")
    write_jsonl(output, rows)
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Labelled Choice JSONL before loading into Arrow")
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file with ordered option records")
    args = parser.parse_args()
    try:
        count = export_choice_records(args.data, args.output)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps({"records": count, "output": str(args.output)}))
