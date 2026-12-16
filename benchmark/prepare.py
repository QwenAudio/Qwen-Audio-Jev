#!/usr/bin/env python3
"""Download supported public datasets or convert local CSV/native Jev annotations."""
import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    # Use this checkout's label reader even when an older SDK is installed.
    sys.path.insert(0, str(ROOT / 'src'))

from qwen_audio_jev.data import load_examples, unique_json_object, write_jsonl

LANGUAGES = dict(cmn_hans_cn='Mandarin Chinese',yue_hant_hk='Cantonese',en_us='English',ja_jp='Japanese',
    ko_kr='Korean',fr_fr='French',de_de='German',es_419='Spanish',it_it='Italian',pt_br='Portuguese',
    ru_ru='Russian',ar_eg='Arabic',hi_in='Hindi',vi_vn='Vietnamese',th_th='Thai',id_id='Indonesian',
    ms_my='Malay',tr_tr='Turkish',fa_ir='Persian',ta_in='Tamil')
INTENTS = ['abroad','address','app_error','atm_limit','balance','business_loan','card_issues','cash_deposit',
           'direct_debit','freeze','high_value_payment','joint_account','latest_transactions','pay_bill']


def content_text(message):
    value = message.get('content')
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        texts = [part.get('text') for part in value if isinstance(part, dict) and part.get('type') == 'text']
        if len(texts) == 1 and isinstance(texts[0], str):
            return texts[0]
    raise ValueError(f"Expected one text payload in the {message['role']} message")


def _native_question(payload, response, question_id):
    """Select one supervision pair by its exact source key, independent of JSON order."""
    questions = payload.get('questions') if isinstance(payload, dict) else None
    if not isinstance(questions, dict) or not questions:
        raise ValueError('Expected a nonempty questions object')
    if question_id is None:
        if len(questions) != 1:
            raise ValueError(f'Multiple questions found. Select one with --question-id from {list(questions)}')
        question_id, = questions
    if not question_id.strip() or question_id not in questions:
        raise ValueError(f'Unknown question ID {question_id!r}. Available IDs: {list(questions)}')
    question = questions[question_id]
    heads = {'choice', 'noul', 'score'}
    if (not isinstance(question, dict) or not isinstance(question.get('type'), str)
            or question['type'] not in heads):
        raise ValueError(f'Expected a choice, noul or score question for {question_id!r}')
    task = question['type']
    if not isinstance(question.get('instructions'), str) or not question['instructions'].strip():
        raise ValueError(f'Missing instructions for question {question_id!r}')
    if task != 'noul' and 'criteria' not in question:
        raise ValueError(f'Missing criteria for question {question_id!r}')

    answers = response.get('answers') if isinstance(response, dict) else None
    answer = answers.get(question_id) if isinstance(answers, dict) else None
    if (not isinstance(answer, dict) or answer.get('type', task) != task
            or heads.intersection(answer) != {task}):
        raise ValueError(f'Expected a matching {task} answer for question {question_id!r}')
    return question, answer[task]


def native_row(row, task_id, *, question_id=None):
    """Extract real request, attachments and native label from legacy ChatML."""
    extra = row.get('extra',{})
    if row.get('gold_status') == 'UNLABELED' or extra.get('gold_status') == 'UNLABELED':
        raise ValueError('Hidden gold is prediction-only; cannot produce a labelled benchmark')
    turns = [m for m in row.get('messages', []) if m.get('role') in ('user', 'assistant')]
    if [m['role'] for m in turns] != ['user', 'assistant']:
        raise ValueError('Expected one user message followed by one assistant message per labelled example')
    user, assistant = turns
    text = content_text(user)
    payload = json.loads(text, object_pairs_hook=unique_json_object)
    response = json.loads(content_text(assistant), object_pairs_hook=unique_json_object)
    q, target = _native_question(payload, response, question_id)
    if 'audios' in user:
        # Resolve markers in order; never discard a concatenated segment silently.
        keys = [k for group in re.findall(r'<\|FUNAUDIO:([^|]+)\|>', text) for k in group.split(',')]
        audio = [dict(user['audios'][k]) for k in keys]
    else:
        audio = [dict(p['input_audio']) for p in user['content'] if p['type']=='input_audio']
    if not 1 <= len(audio) <= 2:
        raise ValueError('This adapter accepts one clip or a pair; explicitly concatenate multi-segment audio first')
    # Keep the original single-question prompt ID for existing conversion commands.
    request = dict(task=q['type'], question_id=question_id if question_id is not None else task_id,
                   question=q['instructions'], criteria=q.get('criteria', [0, 1]), audio=[])
    roles = [a.get('role','input') for a in payload['state']['audio']]
    roles = [role if role in {'input','reference','comparison'} else 'input' for role in roles]
    if len(roles)==len(audio):request['audio_roles']=roles
    result = dict(id=str(row.get('id',hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest())),
                  task_id=task_id,request=request,target=target,
                  provenance={'format':'user-provided labelled ChatML'})
    return result,audio


def streaming_native_row(row, task_id):
    if task_id not in {'streaming_vad', 'streaming_snr'} or row.get('step_samples') != 2560:
        raise ValueError('Use streaming_vad/streaming_snr with 2560-sample steps')
    template = json.loads((ROOT/'examples/tasks/catalog.json').read_text())['tasks'][task_id]['request']
    request = copy.deepcopy(template)
    request['audio'] = []
    result = dict(id=row['id'], task_id=task_id, request=request, target=row['decision_labels'],
                  supervision_mask=row['decision_mask'],
                  provenance={'format':'user-provided streaming labels','step_samples':2560})
    return result, [row['audio']]


def _ffmpeg_executable():
    """Follow the native decoder's lookup order without importing the model runtime."""
    executable = shutil.which('ffmpeg')
    if executable:
        return executable
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        return get_ffmpeg_exe()
    except (ImportError, RuntimeError) as error:
        raise ValueError('Native audio conversion requires FFmpeg. Install imageio-ffmpeg '
                         'or put ffmpeg on PATH.') from error


def materialize(info, destination, *, audio_root=None, audio_map=None, digests=None):
    uri = info.get('path',info.get('data'))
    start = float(info.get('start',info.get('start_time',0)))
    duration = float(info.get('duration',info.get('raw_audio_duration',-1)))
    if duration <= 0 and 'end_time' in info:duration=float(info['end_time'])-start
    if 'start_sample' in info:
        start = info['start_sample']/info['sample_rate']; duration=info['num_samples']/info['sample_rate']
    mapped = (audio_map or {}).get(uri)
    source = Path(mapped if mapped is not None else uri).expanduser()
    if not source.is_absolute() and '://' not in uri and audio_root:
        source = audio_root / source
    if not source.is_file():
        if mapped is not None:
            raise ValueError(f'Mapped audio for {uri!r} is missing or not a file: {source}')
        # Only unmapped attachments can use the original path under the audio root.
        if audio_root and '://' not in uri:
            source = audio_root / uri.lstrip('/')
    if not source.is_file():
        raise ValueError('Audio unavailable; provide local files with --audio-map or --audio-root')

    # Attachment IDs can repeat across splits with different local mappings.
    # Hash each recording once per import, even when many segments share it.
    source = source.resolve()
    if digests is None:
        digests = {}
    if source not in digests:
        digest = hashlib.sha256()
        with source.open('rb') as audio:
            for block in iter(lambda: audio.read(1024 * 1024), b''):
                digest.update(block)
        digests[source] = digest.hexdigest()
    key = hashlib.sha256(json.dumps([digests[source], start, duration]).encode()).hexdigest()
    target = destination / (key + '.wav')
    if target.is_file():
        return target.resolve()
    destination.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='jev-audio-') as temporary:
        output = Path(temporary)/'output.wav'
        command=[_ffmpeg_executable(),'-nostdin','-v','error','-i',str(source)]
        if start:command+=['-ss',str(start)]
        if duration>0:command+=['-t',str(duration)]
        command+=['-ac','1','-ar','16000','-c:a','pcm_s16le',str(output)]
        try:
            subprocess.run(command,check=True)
        except OSError as error:
            raise ValueError('Cannot run FFmpeg. Check the executable and its permissions.') from error
        with target.open('xb') as out,output.open('rb') as data:shutil.copyfileobj(data,out)
    return target.resolve()


def hf_rows(args):
    """Use HF's pinned parquet conversion, without executing dataset scripts."""
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq
    if args.task == 'language':
        repository='google/fleurs'; configs=args.language_configs.split(',') if args.language_configs else list(LANGUAGES)
        if any(c not in LANGUAGES for c in configs):raise ValueError('Unknown FLEURS-20 language config')
    elif args.task == 'intent':repository='PolyAI/minds14';configs=['en-US']
    elif args.task in {'pronunciation_accuracy','fluency','prosody'}:repository='mispeech/speechocean762';configs=['default']
    else:raise ValueError('--hf currently supports language, intent and three SpeechOcean score tasks; use native/CSV for other sources')
    api=HfApi(); revision=api.dataset_info(repository,revision=args.revision or 'refs/convert/parquet').sha
    files=api.list_repo_files(repository,repo_type='dataset',revision=revision)
    template=json.loads((ROOT/'examples/tasks/catalog.json').read_text())['tasks'][args.task]['request']
    for config in configs:
        shards=sorted(f for f in files if f.startswith(f'{config}/{args.split}/') and f.endswith('.parquet'))
        if not shards:raise ValueError(f'{repository}@{revision}: no parquet for {config}/{args.split}; check publisher files')
        count=0
        for shard in shards:
            path=hf_hub_download(repository,shard,repo_type='dataset',revision=revision)
            parquet=pq.ParquetFile(path)
            for batch in parquet.iter_batches(batch_size=32):
                for item in batch.to_pylist():
                    count+=1
                    request=copy.deepcopy(template);request.pop('audio',None)
                    if args.task=='language':
                        request['criteria']=dict.fromkeys(LANGUAGES.values());target=LANGUAGES[config]
                    elif args.task=='intent':
                        request['criteria']=dict.fromkeys(INTENTS);target=INTENTS[int(item['intent_class'])]
                    else:
                        field={'pronunciation_accuracy':'accuracy','fluency':'fluency','prosody':'prosodic'}[args.task]
                        request['question']=f'Rate {field} on the original 0 (worst) to 10 (best) scale. Reference text: '+item['text']
                        request['criteria']=[f'{10*i/9:g} on the original rating scale' for i in range(10)]
                        request['score_values']=[10*i/9 for i in range(10)];target=9*float(item[field])/10
                    audio=item['audio'];raw=audio.get('bytes')
                    if not raw:raise ValueError('Expected embedded audio bytes in publisher parquet conversion')
                    key=hashlib.sha256(raw).hexdigest(); suffix=Path(audio.get('path') or 'audio.wav').suffix or '.wav'
                    destination=args.output.parent/'audio';destination.mkdir(parents=True,exist_ok=True)
                    audio_path=destination/(key+suffix)
                    if not audio_path.exists():
                        with audio_path.open('xb') as out:out.write(raw)
                    request['audio']=[str(audio_path.resolve())]
                    yield dict(id=f'{args.task}/{config}/{count:08d}/{key[:16]}',task_id=args.task,
                        split={'validation':'validation','train':'train','test':'test'}[args.split],request=request,target=target,
                        provenance=dict(repository=repository,revision=revision,parquet=shard,config=config,source_split=args.split,
                                        source_metadata={k:(Path(str(item[k])).name if k=='path' else item[k])
                                                         for k in ['id','path','speaker','gender','age'] if k in item},
                                        limit_per_config=args.limit,protocol='public publisher split; membership may differ from historical reports'))
                    if args.limit and count>=args.limit:break
                if args.limit and count>=args.limit:break
            if args.limit and count>=args.limit:break


def csv_rows(args):
    """Reject ambiguous table structure before turning a record into a dictionary."""
    template = json.loads((ROOT / 'examples/tasks/catalog.json').read_text())['tasks'][args.task]['request']
    if template.get('streaming'):
        raise ValueError('For per-step targets use labelled JSONL, not scalar CSV')

    with args.csv.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream, strict=True)
        line = 1
        try:
            columns = next(reader, [])
            seen = set()
            for column in columns:
                if column in seen:
                    raise ValueError(f'Duplicate CSV column {column!r}')
                seen.add(column)
            for required in ('id', 'audio_0', 'target'):
                if required not in seen:
                    raise ValueError(f'Missing CSV column {required!r}')

            rows = []
            while not args.limit or len(rows) < args.limit:
                line = reader.line_num + 1
                fields = next(reader, None)
                if fields is None:
                    break
                if not fields:
                    continue
                if len(fields) != len(columns):
                    raise ValueError(f'Expected {len(columns)} CSV columns, got {len(fields)}')
                item = dict(zip(columns, fields))
                if not item['audio_0']:
                    raise ValueError('Missing audio_0')
                request = copy.deepcopy(template)
                request['audio'] = [
                    str((args.csv.parent / item[key]).resolve())
                    for key in ('audio_0', 'audio_1') if item.get(key)
                ]
                if item.get('question'):
                    request['question'] = item['question']
                if item.get('criteria'):
                    request['criteria'] = json.loads(item['criteria'], object_pairs_hook=unique_json_object)
                    request.pop('score_values', None)
                target = item['target'] if request['task'] == 'choice' else float(item['target'])
                rows.append(dict(id=item['id'], task_id=args.task, split=args.split,
                                 request=request, target=target,
                                 provenance=dict(source_csv=args.csv.name, source_line=line)))
            return rows
        except csv.Error as exc:
            raise ValueError(f'{args.csv}:{line}: Invalid CSV: {exc}') from exc
        except ValueError as exc:
            raise ValueError(f'{args.csv}:{line}: {exc}') from exc


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',required=True)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--hf',action='store_true')
    mode.add_argument('--native',type=Path,help='Existing labelled Jev ChatML JSONL')
    p.add_argument('--question-id', action='append', default=[],
                   help='Select one exact question ID in every offline --native example')
    mode.add_argument('--csv',type=Path,help='CSV: id,audio_0[,audio_1],target[,question,criteria]')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--split',choices=['train','validation','test'],default='test')
    p.add_argument('--revision',help='Pinned HF parquet-conversion commit; omitted: resolve once and record SHA')
    p.add_argument('--language-configs',help='Comma-separated FLEURS configs; omitted: all fixed 20 languages')
    p.add_argument('--limit',type=int,default=0,help='0=full source; positive=smoke subset, per config for HF')
    p.add_argument('--audio-root',type=Path)
    p.add_argument('--audio-map',type=Path,help='JSON mapping source attachment identifiers to existing local files')
    args=p.parse_args()
    if args.question_id and args.native is None:
        p.error('--question-id requires --native')
    if len(args.question_id) > 1 or (args.question_id and not args.question_id[0].strip()):
        p.error('Provide one nonempty --question-id per conversion')
    question_id = args.question_id[0] if args.question_id else None
    if args.limit<0:p.error('limit must be nonnegative')
    if args.output.exists():raise ValueError('Output already exists')
    args.output=args.output.resolve()
    if args.hf:
        rows=list(hf_rows(args))
    elif args.csv:
        rows = csv_rows(args)
    else:
        if 'unlabeled' in args.native.name.lower():raise ValueError('Hidden-gold files are prediction-only')
        mapping = None
        if args.audio_map:
            try:
                mapping = json.loads(args.audio_map.read_text(encoding='utf-8-sig'),
                                     object_pairs_hook=unique_json_object)
                if not isinstance(mapping, dict):
                    raise ValueError('Expected a JSON object mapping audio IDs to paths')
            except ValueError as exc:
                raise ValueError(f'{args.audio_map}: {exc}') from exc
            mapping = {key: str((args.audio_map.resolve().parent / value).resolve())
                       for key, value in mapping.items()}
        rows = []
        digests = {}
        with args.native.open(encoding='utf-8-sig') as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    raw = json.loads(line, object_pairs_hook=unique_json_object)
                    if isinstance(raw.get('example'), dict):
                        raw = raw['example']
                    for original in raw.get('examples', [raw]):
                        if original.get('streaming') and 'decision_labels' in original:
                            if question_id is not None:
                                raise ValueError('--question-id cannot select a question in streaming labels')
                            row, audio = streaming_native_row(original, args.task)
                        else:
                            row, audio = native_row(original, args.task, question_id=question_id)
                        row['split'] = args.split
                        row['request']['audio'] = [
                            str(materialize(a, args.output.parent / 'audio',
                                            audio_root=args.audio_root or args.native.resolve().parent,
                                            audio_map=mapping, digests=digests)) for a in audio
                        ]
                        rows.append(row)
                        if args.limit and len(rows) >= args.limit:
                            break
                except ValueError as exc:
                    raise ValueError(f'{args.native}:{number}: {exc}') from exc
                if args.limit and len(rows) >= args.limit:
                    break
    # Validate labels and paths in a temporary manifest before publishing the requested output.
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        staging=Path(temporary)/'data.jsonl';write_jsonl(staging,rows);load_examples(staging)
    for row in rows:
        row['request']['audio']=[os.path.relpath(path,args.output.parent) for path in row['request']['audio']]
    write_jsonl(args.output,rows)
    print(json.dumps({'status':'PREPARED','records':len(rows),'output':str(args.output),'smoke_subset':bool(args.limit)}))


if __name__=='__main__':main()
