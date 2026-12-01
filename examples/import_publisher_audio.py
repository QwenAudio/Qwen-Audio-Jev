#!/usr/bin/env python3
"""Import publisher-downloaded TMHINT-QI clips into the ignored demo audio cache."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',choices=['intelligibility'],required=True)
    p.add_argument('--source-dir',type=Path,required=True,help='Your extracted publisher dataset directory')
    args=p.parse_args()
    root=Path(__file__).resolve().parent
    rows=[json.loads(line) for line in (root/'tasks/intelligibility/samples.jsonl').read_text().splitlines()]
    pending=[]
    for row in rows:
        name=Path(row['request']['audio'][0]).name
        matches=[path for path in args.source_dir.rglob(name) if path.is_file()]
        if len(matches)!=1:raise ValueError(f'Expected exactly one publisher file named {name}')
        source=matches[0]
        expected=row['provenance']['expected_audio_sha256']
        if hashlib.sha256(source.read_bytes()).hexdigest()!=expected:
            raise ValueError(f'{name}: publisher audio SHA256 mismatch')
        target=root/'demo-audios/tmhint'/name
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest()!=expected:
            raise ValueError(f'{name}: existing demo cache differs')
        pending.append((source,target))
    for source,target in pending:
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            with target.open('xb') as out,source.open('rb') as data:shutil.copyfileobj(data,out)
    print('Imported and verified five publisher audio clips. The cache is ignored by Git.')


if __name__=='__main__':main()
