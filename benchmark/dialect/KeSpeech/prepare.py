#!/usr/bin/env python3
"""Convert a local KeSpeech flat test manifest to labelled Jev JSONL."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'src'))

from qwen_audio_jev.data import load_examples, unique_json_object, write_jsonl

LABELS = {'Mandarin':'Standard Mandarin','Northeastern':'Northeastern Mandarin','Beijing':'Beijing Mandarin',
          'Ji-Lu':'Ji-Lu Mandarin','Jiao-Liao':'Jiao-Liao Mandarin','Zhongyuan':'Zhongyuan Mandarin',
          'Lan-Yin':'Lan-Yin Mandarin','Jiang-Huai':'Jiang-Huai Mandarin','Southwestern':'Southwestern Mandarin'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True,help='JSONL: id,audio,reference,speaker,duration,audio_sha256')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--limit',type=int,default=0,help='0=complete test; positive=smoke subset')
    args=p.parse_args()
    if args.limit<0 or args.output.exists():raise ValueError('Use nonnegative limit and a new output filename')
    rows=[]
    for number, line in enumerate(args.input.read_text(encoding='utf-8').split('\n'), 1):
        if not line.strip():continue
        try:
            source = json.loads(line, object_pairs_hook=unique_json_object)
        except ValueError as error:
            raise ValueError(f'{args.input}:{number}: {error}') from error
        if source['reference'] not in LABELS:raise ValueError('Unexpected KeSpeech reference taxonomy')
        audio=Path(source['audio']).expanduser()
        if not audio.is_absolute():audio=args.input.resolve().parent/audio
        rows.append(dict(id=source['id'],task_id='dialect',split='test',
            request=dict(task='choice',question_id='dialect',question='Identify the Mandarin or Mandarin subdialect spoken in audio_0.',
                         criteria=dict.fromkeys(LABELS.values()),audio=[str(audio.resolve())]),
            target=LABELS[source['reference']],provenance=dict(source='KeSpeech',
                source_file=args.input.name,speaker_id=source.get('speaker'),
                source_audio_sha256=source.get('audio_sha256'),source_reference=source['reference'],
                protocol='nine-way Mandarin/subdialect classification')))
        if args.limit and len(rows)>=args.limit:break
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        path=Path(temporary)/'check.jsonl';write_jsonl(path,rows);load_examples(path)
    for row in rows:
        row['request']['audio']=[os.path.relpath(path,args.output.resolve().parent) for path in row['request']['audio']]
    write_jsonl(args.output,rows)
    print(json.dumps({'status':'PREPARED','records':len(rows),'smoke_subset':bool(args.limit)}))


if __name__=='__main__':main()
