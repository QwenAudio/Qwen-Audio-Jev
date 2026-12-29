"""Shared, labelled JSONL format for examples, benchmarks and fine-tuning."""
import json
import math
from pathlib import Path
import wave

from .protocol import normalize_request


def unique_json_object(pairs):
    """Reject duplicate fields before dict construction loses a label or candidate."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def validate_target(request, target):
    task = request['task']
    if task == 'choice':
        if not isinstance(target, str) or target not in request['criteria']:
            raise ValueError('Choice target must be an exact criteria key, not a numeric class index')
    else:
        upper = 1 if task == 'noul' else len(request['criteria']) - 1
        if type(target) not in (int, float) or not math.isfinite(target) or not 0 <= target <= upper:
            raise ValueError(f'{task} target must be finite and in [0, {upper}]')


def load_examples(path, *, training=False, allow_eval_examples=False):
    """Resolve audio relative to JSONL and reject invalid labels before model load."""
    path = Path(path).expanduser().resolve()
    rows, ids = [], set()
    # splitlines() would also split valid Unicode separators inside JSON strings.
    for number, line in enumerate(path.read_text(encoding='utf-8-sig').split('\n'), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line, object_pairs_hook=unique_json_object)
            if not isinstance(row, dict):
                raise ValueError('Each labelled example must be a JSON object')
            if not isinstance(row.get('id'), str) or not row['id'].strip() or row['id'] in ids:
                raise ValueError('Each example needs a unique nonempty string id')
            if row.get('split') not in {'train', 'validation', 'test', 'demo'}:
                raise ValueError('split must be train, validation, test, or demo')
            if training and row['split'] != 'train' and not allow_eval_examples:
                raise ValueError('Training requires split=train; use your training data. '
                                 '--allow-eval-examples is only for a throwaway format smoke test')
            row['request'] = normalize_request(row['request'], path.parent)
            request = row['request']
            if request.get('streaming'):
                targets, mask = row['target'], row.get('supervision_mask')
                if not isinstance(targets, list) or not targets:
                    raise ValueError('Streaming target must contain one value per 160 ms step')
                if mask is None:
                    mask = [1] * len(targets)
                if (not isinstance(mask, list) or len(mask) != len(targets)
                        or any(type(v) is not int or v not in (0, 1) for v in mask) or not any(mask)):
                    raise ValueError('supervision_mask must be aligned 0/1 values with at least one active step')
                for value, active in zip(targets, mask):
                    if active:
                        validate_target(request, value)
                row['supervision_mask'] = mask
                try:
                    with wave.open(request['audio'][0]) as audio:
                        if audio.getframerate() != 16000 or audio.getnchannels() != 1:
                            raise ValueError('Streaming WAV must be 16 kHz mono')
                        # The header can still advertise all steps after an interrupted copy.
                        frames = audio.getnframes()
                        if frames:
                            audio.setpos(frames - 1)
                            if len(audio.readframes(1)) != audio.getsampwidth():
                                raise ValueError('Streaming WAV has a truncated final frame')
                        count, remainder = divmod(frames, 2560)
                        count += bool(remainder and request.get('pad_final_chunk'))
                        if remainder and not request.get('pad_final_chunk'):
                            raise ValueError('Partial final step needs pad_final_chunk=true')
                        if count != len(targets):
                            raise ValueError('Streaming target count differs from WAV 160 ms steps')
                except EOFError as error:
                    raise ValueError('Streaming audio has a truncated header') from error
                except wave.Error:
                    pass  # Non-WAV duration/alignment is checked by the real frontend.
            else:
                mask = row.get('supervision_mask')
                if mask is not None and mask != [1]:
                    raise ValueError('Offline supervision_mask must be [1] for the single decision')
                validate_target(request, row['target'])
            ids.add(row['id'])
            rows.append(row)
        except (KeyError, TypeError, ValueError, OSError) as error:
            raise ValueError(f'{path}:{number}: {error}') from error
    if not rows:
        raise ValueError(f'{path}: no labelled examples')
    return rows


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
