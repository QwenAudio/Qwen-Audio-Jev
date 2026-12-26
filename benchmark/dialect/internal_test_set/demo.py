#!/usr/bin/env python3
"""Call one verified internal dialect example or inspect its archived answer."""
import argparse
import json
import os
from pathlib import Path

from qwen_audio_jev.data import load_examples

ROOT = Path(__file__).resolve().parent
LABELS = ['东北官话', '胶辽官话', '吴语', '赣语', '粤语', '西南官话', '闽语', '客家话']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dialect', choices=LABELS, required=True)
    parser.add_argument('--task', choices=['choice', 'noul'], default='choice')
    parser.add_argument('--checkpoint', default=os.environ.get('JEV_CHECKPOINT'))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--recorded', action='store_true', help='Read archived output; no inference')
    mode.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    manifest = 'samples.jsonl' if args.task == 'choice' else 'noul_samples.jsonl'
    row = next(row for row in load_examples(ROOT / manifest)
               if row['provenance']['dialect'] == args.dialect)
    result = dict(id=row['id'], dialect=args.dialect, request=row['request'], reference=row['target'])
    if args.validate_only:
        result['status'] = 'DATA_VALID'
    elif args.recorded:
        filename = 'recorded_predictions.jsonl' if args.task == 'choice' else 'recorded_noul_predictions.jsonl'
        with (ROOT / filename).open(encoding='utf-8') as stream:
            predictions = (json.loads(line) for line in stream if line.strip())
            result['response'] = next(item['response'] for item in predictions if item['id'] == row['id'])
        result['status'] = 'RECORDED_OUTPUT_NO_INFERENCE'
        result['model'] = 'Qwen-Audio-3.1-Jev-Tiny'
    else:
        if not args.checkpoint:
            parser.error('Set JEV_CHECKPOINT or pass --checkpoint for inference')
        from qwen_audio_jev import JevModel
        model = JevModel(checkpoint=args.checkpoint, variant='qwen-audio-3.1-jev-tiny')
        result['response'] = model.predict(**row['request'])
        result['status'] = 'INFERRED'
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
