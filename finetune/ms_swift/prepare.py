"""Convert a native train or validation manifest to the ms-swift decision schema."""
import argparse
import json
import math
from pathlib import Path
import sys

if __name__ == '__main__':
    # Older SDKs silently keep the last occurrence of a duplicate label.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))

from qwen_audio_jev.data import load_examples, write_jsonl


def target_distribution(request, target):
    if request['task'] == 'noul':
        return [1 - target, target]
    criteria = request['criteria']
    if request['task'] == 'choice':
        return [int(key == target) for key in criteria]
    # The native Score label is a possibly fractional index on the supplied scale.
    values = [0.0] * len(criteria)
    lower = math.floor(target)
    fraction = target - lower
    values[lower] = 1 - fraction
    if fraction:
        values[lower + 1] = fraction
    return values


def load_split(source, split):
    if split not in ('train', 'validation'):
        raise ValueError('Choose train or validation')
    rows = load_examples(source, training=(split == 'train'))
    for row in rows:
        if row['split'] != split:
            raise ValueError(f"Expected {split} rows, found {row['split']}")
        if row['request'].get('streaming'):
            raise ValueError('This ms-swift plugin supports offline audio decisions')
    return rows


def convert(rows):
    for row in rows:
        request = row['request']
        yield {
            'messages': [{'role': 'user', 'content': request['question']}],
            # A JSON string preserves option order and heterogeneous criteria through Arrow.
            'chat_template_kwargs': {'jev_request': json.dumps(request, ensure_ascii=False)},
            'target_probs': target_distribution(request, row['target']),
        }


def prepare(source, destination, split):
    write_jsonl(destination, convert(load_split(source, split)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=['train', 'validation'], required=True)
    args = parser.parse_args()
    prepare(args.data, args.output, args.split)
