#!/usr/bin/env python3
"""Compute metrics, rejecting incomplete predictions and target scale errors."""
import argparse
import hashlib
import json
from pathlib import Path

from qwen_audio_jev.data import load_examples
from metrics import evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--predictions', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--threshold', type=float, default=0.5)
    p.add_argument('--choice-calibration', action='store_true',
                   help='Include ten confidence bins, top-label ECE and multiclass Brier for Choice.')
    p.add_argument('--noul-vote-baseline', type=Path, metavar='TRAIN.jsonl',
                   help='Score non-streaming Noul vote fractions with clip-equal MSE and a training-mean baseline.')
    args = p.parse_args()
    rows = load_examples(args.data)
    predictions = [json.loads(line) for line in args.predictions.read_text().splitlines() if line.strip()]
    training = load_examples(args.noul_vote_baseline, training=True) if args.noul_vote_baseline else None
    result = evaluate(rows, predictions, threshold=args.threshold, choice_calibration=args.choice_calibration,
                      noul_vote_baseline=training)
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
