#!/usr/bin/env python3
"""Compute metrics, rejecting incomplete predictions and target scale errors."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

if __name__ == '__main__':
    here = Path(__file__).resolve().parent
    sys.path[:0] = [str(here.parent / 'src'), str(here)]

from qwen_audio_jev.data import load_examples

if __package__:
    from .metrics import evaluate
else:
    from metrics import evaluate


def read_predictions(path):
    # The standalone scorer also runs with installed SDKs predating strict JSON input.
    def unique_fields(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"Duplicate JSON key {key!r}")
            obj[key] = value
        return obj

    with path.open(encoding='utf-8-sig') as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, object_pairs_hook=unique_fields)
                if not isinstance(row, dict) or not isinstance(row.get('id'), str) or 'response' not in row:
                    raise ValueError('Expected a prediction object with a string id and a response')
                yield row
            except ValueError as error:
                raise ValueError(f'{path}:{number}: {error}') from error


def parse_threshold(value):
    return value if value == 'validation-f1' else float(value)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--predictions', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--threshold', type=parse_threshold, default=0.5,
                   help='Fixed probability threshold (default 0.5), or validation-f1 on a labelled validation split.')
    p.add_argument('--choice-baseline', type=Path, metavar='PREDICTIONS.jsonl',
                   help='Report fixed and regressed Choice decisions against another run on the same data.')
    p.add_argument('--choice-breakdown', action='store_true',
                   help='Report per-class scores and frequent confusions for fixed-label Choice.')
    p.add_argument('--choice-calibration', action='store_true',
                   help='Include ten confidence bins, top-label ECE and multiclass Brier for Choice.')
    p.add_argument('--noul-vote-baseline', type=Path, metavar='TRAIN.jsonl',
                   help='Score non-streaming Noul vote fractions with clip-equal MSE and a training-mean baseline.')
    args = p.parse_args()
    rows = load_examples(args.data)
    predictions = read_predictions(args.predictions)
    training = load_examples(args.noul_vote_baseline, training=True) if args.noul_vote_baseline else None
    result = evaluate(rows, predictions, threshold=args.threshold, choice_calibration=args.choice_calibration,
                      choice_breakdown=args.choice_breakdown, noul_vote_baseline=training,
                      choice_baseline=read_predictions(args.choice_baseline) if args.choice_baseline else None)
    if args.choice_baseline:
        result['choice_comparison']['baseline_sha256'] = hashlib.sha256(args.choice_baseline.read_bytes()).hexdigest()
    if args.noul_vote_baseline:
        result['baseline_train_sha256'] = hashlib.sha256(args.noul_vote_baseline.read_bytes()).hexdigest()
    result.update(status='EVALUATED', data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
                  predictions_sha256=hashlib.sha256(args.predictions.read_bytes()).hexdigest())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8') as out:
        json.dump(result,out,ensure_ascii=False,indent=2,allow_nan=False); out.write('\n')
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
