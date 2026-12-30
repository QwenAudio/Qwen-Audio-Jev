"""Label, scoring and training regression checks for the task tutorials."""
import copy
import csv
import hashlib
import importlib.util
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from benchmark.metrics import binary_metrics, evaluate
from benchmark.prepare import main as prepare_main, native_row, streaming_native_row
from qwen_audio_jev.data import load_examples, validate_target, write_jsonl
from qwen_audio_jev.protocol import bundle_for, normalize_request, response_for, stream_response_for
import test_hf as hf_fixture


class PreparationTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.labels = self.root / 'labels.csv'
        self.output = self.root / 'out' / 'train.jsonl'
        (self.root / 'a.wav').write_bytes(b'placeholder')

    def prepare(self, *args):
        argv = ['prepare.py', '--task', 'language', '--split', 'train',
                '--output', str(self.output), *map(str, args)]
        with patch.object(sys, 'argv', argv), redirect_stdout(StringIO()):
            prepare_main()

    def test_invalid_csv_does_not_publish_a_manifest(self):
        header = 'id,audio_0,target\n'
        inputs = [
            ('id,audio_0,target,target\na,a.wav,English,Cantonese', 1, "Duplicate CSV column 'target'"),
            ('id,target\na,English', 1, 'audio_0'),
            (header + 'a,a.wav,English\nb,a.wav,Cantonese,extra', 3, 'columns'),
            (header + 'a,a.wav', 2, 'columns'),
            ('id,audio_0,audio_1,target\na,,a.wav,English', 2, 'audio_0'),
            ('id,audio_0,target,criteria\na,a.wav,English,'
             '"{""English"":null,""Cantonese"":null,""English"":""other""}"',
             2, "Duplicate JSON key 'English'"),
            ('id,audio_0,target,question\na,a.wav,English,"unfinished', 2, 'CSV'),
        ]
        for index, (content, line, detail) in enumerate(inputs):
            with self.subTest(content=content):
                self.output = self.root / f'bad-{index}.jsonl'
                self.labels.write_text(content, encoding='utf-8')
                with self.assertRaisesRegex(ValueError, f"labels.csv:{line}: .*{detail}"):
                    self.prepare('--csv', self.labels)
                self.assertFalse(self.output.exists())

    def test_spreadsheet_preserves_quoted_fields_and_physical_lines(self):
        with self.labels.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['id', 'audio_0', 'target', 'question', 'criteria'])
            criteria = json.dumps({'日本語': None, 'English': 'English, any accent'}, ensure_ascii=False)
            writer.writerow(['a', 'a.wav', 'English', 'Which,\nlanguage?', criteria])
            writer.writerow([])
            writer.writerow(['b', 'a.wav', '日本語', '', criteria])
        self.prepare('--csv', self.labels)
        rows = load_examples(self.output, training=True)
        self.assertEqual([r['provenance']['source_line'] for r in rows], [2, 5])
        self.assertEqual([r['target'] for r in rows], ['English', '日本語'])
        self.assertEqual(rows[0]['request']['question'], 'Which,\nlanguage?')
        self.assertEqual(list(rows[0]['request']['criteria']), ['日本語', 'English'])
        self.assertEqual(rows[0]['request']['criteria']['English'], 'English, any accent')

    def test_command_spreadsheets_keep_separate_recordings_and_labels(self):
        recordings = set()
        for split in ('train', 'validation'):
            self.output = self.root / f'{split}.jsonl'
            sheet = ROOT / 'finetune' / f'commands-{split}.csv'
            argv = ['prepare.py', '--task', 'speech_command', '--split', split,
                    '--csv', str(sheet), '--output', str(self.output)]
            with patch.object(sys, 'argv', argv), redirect_stdout(StringIO()):
                prepare_main()
            rows = load_examples(self.output, training=split == 'train')
            self.assertEqual([r['target'] for r in rows], ['down', 'go', 'up'])
            for row in rows:
                self.assertEqual(row['split'], split)
                self.assertEqual(len(row['request']['criteria']), 12)
                path = Path(row['request']['audio'][0])
                self.assertEqual(path.parent.name, row['target'])
                recordings.add(path.name.split('_nohash_')[0])
        self.assertEqual(len(recordings), 6)

    def test_csv_limit_stops_before_an_invalid_record(self):
        self.labels.write_text('id,audio_0,target\na,a.wav,English\nb,a.wav,Cantonese,extra\n')
        self.prepare('--csv', self.labels, '--limit', 1)
        self.assertEqual([r['id'] for r in load_examples(self.output, training=True)], ['a'])

    def test_native_import_prefers_system_ffmpeg(self):
        from benchmark.prepare import _ffmpeg_executable

        with patch('shutil.which', return_value='/local/bin/ffmpeg') as which, \
                patch.dict(sys.modules, imageio_ffmpeg=None):
            self.assertEqual(_ffmpeg_executable(), '/local/bin/ffmpeg')
            which.assert_called_once_with('ffmpeg')

    @unittest.skipUnless(importlib.util.find_spec('imageio_ffmpeg'), 'Optional HF audio dependencies')
    def test_native_streaming_import_without_system_ffmpeg(self):
        source = next((ROOT / 'finetune/ms_swift/examples/down').glob('*.wav'))
        row = dict(id='speech', streaming=True, step_samples=2560,
                   audio=dict(path=str(source), sample_rate=16000, start_sample=2560, num_samples=5120),
                   decision_labels=[0, 1], decision_mask=[1, 1])
        annotations = self.root / 'native.jsonl'
        annotations.write_text(json.dumps(row), encoding='utf-8')
        with patch.dict(os.environ, PATH='', IMAGEIO_FFMPEG_EXE=''):
            self.prepare('--native', annotations, '--task', 'streaming_vad')
        sample, = load_examples(self.output, training=True)
        self.assertEqual(sample['target'], [0, 1])
        with wave.open(str(source)) as original, wave.open(sample['request']['audio'][0]) as clip:
            original.setpos(2560)
            self.assertEqual(clip.getnframes(), 5120)
            self.assertEqual(clip.readframes(5120), original.readframes(5120))

    def test_native_import_reports_missing_ffmpeg_with_source_line(self):
        source = self.root / 'labels.jsonl'
        row = self.native_questions(['speech'], {'speech': {'noul': 1}})
        source.write_text('\n' + json.dumps(row), encoding='utf-8')
        with patch.dict(os.environ, PATH=''), patch.dict(sys.modules, imageio_ffmpeg=None):
            with self.assertRaisesRegex(ValueError, r'labels\.jsonl:2: .*FFmpeg.*imageio-ffmpeg.*PATH'):
                self.prepare('--native', source)
        self.assertFalse(self.output.exists())

    def test_missing_mapped_audio_cannot_fall_back_to_an_existing_attachment(self):
        source = self.root / 'labels.jsonl'
        row = self.native_questions(['speech'], {'speech': {'noul': 1}})
        source.write_text('\n' + json.dumps(row), encoding='utf-8')
        mapping = self.root / 'map.json'
        mapping.write_text(json.dumps({'a.wav': 'missing.wav'}), encoding='utf-8')
        recording = next((ROOT / 'finetune/ms_swift/examples/down').glob('*.wav'))
        (self.root / 'a.wav').write_bytes(recording.read_bytes())
        with self.assertRaisesRegex(ValueError, r"labels\.jsonl:2: .*'a\.wav'.*missing\.wav"):
            self.prepare('--native', source, '--audio-map', mapping)
        self.assertFalse(self.output.exists())

    def test_partial_audio_map_keeps_unlisted_attachments(self):
        source = self.root / 'labels.jsonl'
        row = self.native_questions(['speech'], {'speech': {'noul': 1}})
        source.write_text(json.dumps(row), encoding='utf-8')
        recording = next((ROOT / 'finetune/ms_swift/examples/down').glob('*.wav'))
        (self.root / 'a.wav').write_bytes(recording.read_bytes())
        mapping = self.root / 'map.json'
        mapping.write_text(json.dumps({'other': 'unused.wav'}), encoding='utf-8')
        self.prepare('--native', source, '--audio-map', mapping)
        example, = load_examples(self.output, training=True)
        with wave.open(str(recording)) as original, wave.open(example['request']['audio'][0]) as actual:
            self.assertEqual(actual.readframes(actual.getnframes()), original.readframes(original.getnframes()))

    def test_native_audio_cache_follows_the_mapped_recording(self):
        path = self.root / 'labels.jsonl'
        mapping = self.root / 'map.json'
        question = dict(type='choice', instructions='Which word?', criteria={'down': None, 'up': None})
        user = dict(state={'audio': [{}]}, questions={'q': question})
        recordings = ROOT / 'finetune' / 'ms_swift' / 'examples'
        cached = []
        for index, label in enumerate(('down', 'up', 'down')):
            messages = [
                {'role': 'user', 'content': [
                    {'type': 'input_audio', 'input_audio': {'data': 'clip'}},
                    {'type': 'text', 'text': json.dumps(user)}]},
                {'role': 'assistant', 'content': json.dumps({'answers': {'q': {'choice': label}}})},
            ]
            path.write_text(json.dumps({'id': label, 'messages': messages}), encoding='utf-8')
            source = sorted((recordings / label).glob('*.wav'))[0]
            mapping.write_text(json.dumps({'clip': str(source)}), encoding='utf-8')
            self.output = self.root / 'out' / f'{index}.jsonl'
            self.prepare('--native', path, '--audio-map', mapping)
            output = load_examples(self.output, training=True)[0]['request']['audio'][0]
            with wave.open(str(source)) as original, wave.open(str(output)) as converted:
                self.assertEqual(hashlib.sha256(converted.readframes(converted.getnframes())).hexdigest(),
                                 hashlib.sha256(original.readframes(original.getnframes())).hexdigest())
            cached.append(output)
        self.assertNotEqual(cached[0], cached[1])
        self.assertEqual(cached[0], cached[2])

    def native_questions(self, ids, answers):
        questions = {
            'q1': dict(type='choice', instructions='Which sound is most prominent in audio_0?',
                       criteria={'sea waves': 'sea waves', 'dog': 'dog'}),
            'speech': dict(type='noul', instructions='Does audio_0 contain speech?'),
            'waves': dict(type='score', instructions='How prominent are the sea waves in audio_0?',
                          criteria=['absent', 'in the background', 'in the foreground']),
        }
        user = dict(state={'audio': [{'id': 'audio_0', 'role': 'input'}]},
                    questions={key: questions[key] for key in ids})
        return {'id': 'clip-1', 'messages': [
            {'role': 'user', 'content': [
                {'type': 'input_audio', 'input_audio': {'data': 'a.wav'}},
                {'type': 'text', 'text': json.dumps(user)}]},
            {'role': 'assistant', 'content': json.dumps({'answers': answers})},
        ]}

    def test_native_question_selection_preserves_the_prompt_and_matches_answers_by_id(self):
        path = self.root / 'labels.jsonl'
        labels = {'waves': {'score': 2}, 'q1': {'choice': 'sea waves'}, 'speech': {'noul': 0}}
        for ids in (['q1', 'speech', 'waves'], ['waves', 'speech', 'q1']):
            path.write_text(json.dumps(self.native_questions(ids, labels)), encoding='utf-8')
            for key, label in labels.items():
                with self.subTest(ids=ids, key=key), patch('benchmark.prepare.materialize',
                                                          return_value=self.root / 'a.wav'):
                    self.output = self.root / f'{ids[0]}-{key}.jsonl'
                    self.prepare('--native', path, '--question-id', key)
                    row, = load_examples(self.output, training=True)
                    request = row['request']
                    self.assertEqual((row['id'], row['task_id']), ('clip-1', 'language'))
                    self.assertEqual(request['question_id'], key)
                    self.assertEqual({request['task']: row['target']}, label)
                    self.assertEqual(list(request['criteria']), {
                        'q1': ['sea waves', 'dog'], 'speech': [0, 1],
                        'waves': ['absent', 'in the background', 'in the foreground'],
                    }[key])

    def test_native_single_question_keeps_legacy_id_and_defaults_noul_criteria(self):
        record = self.native_questions(['speech'], {'speech': {'noul': 1}})
        row, _ = native_row(record, 'activity')
        self.assertEqual(row['request']['question_id'], 'activity')
        self.assertEqual(row['request']['criteria'], [0, 1])
        self.assertEqual(row['target'], 1)

    def test_native_question_errors_report_the_source_before_conversion(self):
        path = self.root / 'labels.jsonl'
        turns = self.native_questions(['speech'], {'speech': {'noul': 1}})
        turns['messages'] *= 2
        texts = self.native_questions(['speech'], {'speech': {'noul': 1}})
        parts = texts['messages'][0]['content']
        parts.append(parts[-1])
        for record, selector, detail in [
            (self.native_questions(['q1', 'speech'], {'q1': {'choice': 'dog'}}), None, '--question-id'),
            (self.native_questions([], {}), None, 'questions'),
            (self.native_questions(['q1'], {'q1': {'choice': 'dog'}}), 'missing', 'missing'),
            (self.native_questions(['q1', 'speech'], {'q1': {'choice': 'dog'}}), 'speech', 'speech'),
            (self.native_questions(['waves'], {'waves': {'noul': 1}}), 'waves', 'score'),
            (self.native_questions(['speech'], {'speech': {'type': 'choice', 'noul': 1}}), None, 'speech'),
            (self.native_questions(['speech'], {'speech': {'score': 1, 'noul': 1}}), None, 'speech'),
            (turns, 'speech', 'one user message'),
            (texts, 'speech', 'one text'),
            ({'streaming': True, 'decision_labels': [1]}, 'speech', 'streaming'),
        ]:
            with self.subTest(record=record, selector=selector):
                path.write_text('\n' + json.dumps(record) + '\n', encoding='utf-8')
                flags = ['--question-id', selector] if selector else []
                with patch('benchmark.prepare.materialize') as extract:
                    with self.assertRaisesRegex(ValueError, f'labels[.]jsonl:2: .*{detail}'):
                        self.prepare('--native', path, *flags)
                    extract.assert_not_called()
                self.assertFalse(self.output.exists())

    def test_question_selection_requires_native_data(self):
        for args in [('--hf',), ('--csv', self.labels)]:
            with self.subTest(args=args), redirect_stderr(StringIO()) as errors:
                with self.assertRaises(SystemExit):
                    self.prepare(*args, '--question-id', 'speech')
                self.assertIn('--question-id requires --native', errors.getvalue())

    def test_question_selection_requires_one_nonempty_id(self):
        for args in [('--question-id', ' '), ('--question-id', 'q1', '--question-id', 'speech')]:
            with self.subTest(args=args), redirect_stderr(StringIO()) as errors:
                with self.assertRaises(SystemExit):
                    self.prepare('--native', self.root / 'labels.jsonl', *args)
                self.assertIn('one nonempty --question-id', errors.getvalue())

    def test_native_json_rejects_ambiguous_labels_before_audio_conversion(self):
        path = self.root / 'labels.jsonl'
        mapping = self.root / 'map.json'
        question = '{"type":"choice","instructions":"Language?","criteria":{"a":null,"b":null}}'
        user = '{"state":{"audio":[{}]},"questions":{"q":' + question + '}}'
        answer = '{"answers":{"q":{"choice":"a"}}}'
        for key in ('id', 'a', 'choice', 'clip'):
            with self.subTest(key=key):
                self.output = self.root / f'bad-{key}.jsonl'
                messages = [
                    {'role': 'user', 'content': [
                        {'type': 'input_audio', 'input_audio': {'data': 'clip'}},
                        {'type': 'text', 'text': user.replace('"b"', '"a"') if key == 'a' else user}]},
                    {'role': 'assistant', 'content': answer.replace('"a"', '"a","choice":"b"')
                     if key == 'choice' else answer},
                ]
                row = json.dumps({'id': 'one', 'messages': messages})
                if key == 'id':
                    row = '{"id":"two",' + row[1:]
                path.write_text('\n' + row + '\n', encoding='utf-8')
                mapping.write_text('{"clip":"a.wav","clip":"b.wav"}' if key == 'clip' else '{}')
                source = 'map.json' if key == 'clip' else 'labels.jsonl:2'
                with patch('benchmark.prepare.materialize') as extract:
                    with self.assertRaisesRegex(ValueError, f"{source}: .*Duplicate JSON key '{key}'"):
                        self.prepare('--native', path, '--audio-map', mapping)
                    extract.assert_not_called()
                self.assertFalse(self.output.exists())


class ChoiceRecordExportTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.data = self.root / "source" / "train.jsonl"
        self.output = self.root / "ordered" / "train.jsonl"
        self.data.parent.mkdir()
        for name in ("a.wav", "b.wav"):
            (self.data.parent / name).write_bytes(b"clip")
        self.rows = [
            dict(id=str(i), split="train", target=label, provenance={"line": i},
                 request=dict(task="choice", question="Which command?", criteria=options,
                              audio=["a.wav", "b.wav"], audio_roles=["reference", "comparison"]))
            for i, (label, options) in enumerate([
                ("down", {"down": None, "go": "Start"}),
                ("go", [{"name": "go", "description": "前进"}, {"name": "down", "description": None}]),
                ("down", ["up", "down"]),
            ])
        ]

    def export(self, data, output):
        return subprocess.run(
            [sys.executable, "-I", "-B", "-S", str(ROOT / "benchmark/export_choice_records.py"),
             "--data", str(data), "--output", str(output)],
            cwd=self.root, text=True, capture_output=True,
        )

    def test_ordered_records_round_trip_with_per_row_choices(self):
        write_jsonl(self.data, self.rows)
        original = self.data.read_bytes()
        result = self.export(self.data, self.output)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(original, self.data.read_bytes())
        raw = [json.loads(line) for line in self.output.read_text(encoding="utf-8").splitlines()]
        expected = [[("down", None), ("go", "Start")], [("go", "前进"), ("down", None)],
                    [("up", "up"), ("down", "down")]]
        for row, options in zip(raw, expected):
            self.assertEqual(row["request"]["criteria"],
                             [{"name": name, "description": desc} for name, desc in options])
            self.assertEqual(row["request"]["audio"], ["../source/a.wav", "../source/b.wav"])
        self.assertEqual(load_examples(self.data, training=True), load_examples(self.output, training=True))
        again = self.root / "ordered" / "again.jsonl"
        self.assertEqual(self.export(self.output, again).returncode, 0)
        self.assertEqual(self.output.read_bytes(), again.read_bytes())

    def test_export_rejects_mixed_tasks_and_preserves_existing_files(self):
        self.rows[-1].update(request=dict(task="noul", question="Speech?", audio="a.wav"), target=1)
        write_jsonl(self.data, self.rows)
        result = self.export(self.data, self.output)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Choice", result.stderr)
        self.assertIn("row '2'", result.stderr)
        self.assertFalse(self.output.exists())
        write_jsonl(self.output, self.rows[:1])
        original = self.output.read_bytes()
        self.assertNotEqual(self.export(self.output, self.output).returncode, 0)
        self.assertEqual(self.output.read_bytes(), original)

    def test_export_rejects_duplicate_options_before_writing(self):
        self.rows[-1]["request"]["criteria"] = ["up", "up"]
        write_jsonl(self.data, self.rows)
        result = self.export(self.data, self.output)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("distinct", result.stderr)
        self.assertFalse(self.output.exists())


class TaskDataTests(unittest.TestCase):
    def test_recorded_dialect_uses_explicit_encoding(self):
        script = ROOT / 'benchmark/dialect/internal_test_set/demo.py'
        for task in ('choice', 'noul'):
            with self.subTest(task=task):
                result = subprocess.run(
                    [sys.executable, '-X', 'warn_default_encoding', '-W', 'error::EncodingWarning',
                     str(script), '--task', task, '--dialect', '东北官话', '--recorded'],
                    env=dict(os.environ, PYTHONPATH=str(ROOT / 'src'), PYTHONIOENCODING='utf-8'),
                    capture_output=True, encoding='utf-8',
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                output = json.loads(result.stdout)
                self.assertEqual(output['id'], 'northeastern')
                self.assertEqual(output['status'], 'RECORDED_OUTPUT_NO_INFERENCE')
                self.assertIn('answers', output['response'])

    def test_duplicate_fields_in_labelled_jsonl_fail_before_training_or_scoring(self):
        # Raw JSON keeps the conflicting fields that a Python dict would collapse.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'labels.jsonl'
            (path.parent / 'clip.wav').write_bytes(b'placeholder')
            row = ('{"id":"one","split":"train","target":"yes","request":'
                   '{"task":"choice","question":"Which word?","audio":"clip.wav",'
                   '"criteria":{"yes":"Yes","no":"No"}}}')
            for key, bad in [
                ('split', row.replace('"split"', '"split":"test","split"')),
                ('target', row.replace('"target"', '"target":"no","target"')),
                ('yes', row.replace('"yes":"Yes"', r'"y\u0065s":"First","yes":"Yes"')),
                ('audio', row.replace('"audio"', '"audio":"missing.wav","audio"')),
            ]:
                path.write_text('\n\n' + bad, encoding='utf-8')
                for training in (False, True):
                    with self.subTest(key=key, training=training):
                        with self.assertRaisesRegex(ValueError, f"labels[.]jsonl:3: Duplicate JSON key '{key}'"):
                            load_examples(path, training=training)

    def test_labelled_jsonl_preserves_unicode_and_reports_non_object_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'labels.jsonl'
            (path.parent / 'clip.wav').write_bytes(b'placeholder')
            question = '哪个\u2028词？'
            request = dict(task='choice', question=question, audio='clip.wav', criteria={'是': None, '否': None})
            row = dict(id='1', split='train', request=request, target='是')
            first = json.dumps(row, ensure_ascii=False)
            path.write_text(first + '\n', encoding='utf-8')
            parsed = load_examples(path, training=True)[0]
            self.assertEqual(parsed['request']['question'], question)
            self.assertEqual(list(parsed['request']['criteria']), ['是', '否'])
            path.write_text(first + '\n\n[]\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, r'labels[.]jsonl:3: .*JSON object'):
                load_examples(path)

    def test_evaluator_rejects_duplicate_prediction_fields_before_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / 'data.jsonl'
            predictions = root / 'predictions.jsonl'
            output = root / 'metrics.json'
            request = normalize_request(dict(task='noul', question='Speech?',
                                             audio=str(ROOT / 'examples/audios/score.wav')))
            write_jsonl(data, [dict(id='one', split='test', request=request, target=1)])
            answer = response_for(bundle_for(request), 0.9)
            raw = json.dumps(dict(id='one', response=answer))
            command = [sys.executable, str(ROOT / 'benchmark/evaluate.py'), '--data', str(data),
                       '--predictions', str(predictions), '--output', str(output)]
            for key, bad in [('id', raw.replace('"id":', '"id":"wrong","id":')),
                             ('noul', raw.replace('"noul":', '"noul":0.1,"noul":'))]:
                with self.subTest(key=key):
                    self.assertNotEqual(bad, raw)
                    predictions.write_text('\n' + bad, encoding='utf-8')
                    rejected = root / f'invalid-{key}.json'
                    result = subprocess.run([*command[:-1], str(rejected)], capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(f"predictions.jsonl:2: Duplicate JSON key '{key}'", result.stderr)
                    self.assertFalse(rejected.exists())
            predictions.write_text(raw + '\n', encoding='utf-8')
            subprocess.run(command, check=True, capture_output=True)
            self.assertEqual(json.loads(output.read_bytes())['accuracy'], 1)

    def test_noul_vote_fraction_metrics_and_training_baseline(self):
        request = normalize_request({'task': 'noul', 'question': 'Sounds happy?',
                                     'audio': [str(ROOT / 'examples/audios/score.wav')]})
        def row(i, split, target):
            return {'id': i, 'split': split, 'target': target, 'request': request}
        train = [row('a', 'train', 0.0), row('b', 'train', 0.5)]
        test = [row('x', 'test', 0.25), row('y', 'test', 1)]
        preds = [{'id': r['id'], 'response': response_for(bundle_for(request), p)}
                 for r, p in zip(test, [0.5, 0.75])]
        stats = evaluate(test, preds[::-1], noul_vote_baseline=train)
        self.assertEqual(stats['vote_fraction_mse'], 0.0625)
        self.assertEqual(stats['training_target_mean'], 0.25)
        self.assertEqual(stats['training_mean_baseline_mse'], 0.28125)
        self.assertEqual(stats['baseline_train_records'], 2)
        self.assertNotIn('accuracy', stats)
        self.assertEqual(evaluate(test[1:], preds[1:], noul_vote_baseline=train)['vote_fraction_mse'], 0.0625)
        with self.assertRaisesRegex(ValueError, 'hard 0/1'):
            evaluate(test, preds)
        for invalid in ([], [row('x', 'train', 0)], [row('a', 'test', 0)],
                        [row('a', 'train', 2)], [train[0]] * 2,
                        [dict(train[0], request=dict(request, question='Sounds sad?'))],
                        [dict(train[0], request=dict(request, streaming=True))]):
            with self.subTest(baseline=invalid), self.assertRaises(ValueError):
                evaluate(test, preds, noul_vote_baseline=invalid)
        with self.assertRaises(ValueError):
            evaluate(test, preds[:1], noul_vote_baseline=train)

    def test_choice_calibration_bins_and_multiclass_brier(self):
        rows = []
        predictions = []
        # Include an exact bin boundary, a tie, different label sets, and confidence 1.
        cases = [(['a', 'b'], [0.5, 0.5], 'b'),
                 (['a', 'b', 'c'], [0.1, 0.8, 0.1], 'b'),
                 (['x', 'y'], [0.0, 1.0], 'x')]
        for index, (labels, scores, target) in enumerate(cases):
            request = {'task': 'choice', 'question': 'Which sound?', 'question_id': 'sound',
                       'audio': [str(ROOT / 'examples/audios/score.wav')], 'audio_roles': ['input'],
                       'criteria': {label: label for label in labels}}
            row = {'id': str(index), 'request': request, 'target': target}
            rows.append(row)
            predictions.append({'id': row['id'], 'response': response_for(bundle_for(request), scores)})
        plain = evaluate(rows, predictions)
        self.assertNotIn('choice_calibration', plain)
        result = evaluate(rows, predictions[::-1], choice_calibration=True)
        calibration = result.pop('choice_calibration')
        self.assertEqual(result, plain)
        bins = calibration['bins']
        self.assertEqual([b['count'] for b in bins], [0, 0, 0, 0, 0, 1, 0, 0, 1, 1])
        self.assertIsNone(bins[0]['accuracy'])
        self.assertIsNone(bins[0]['mean_confidence'])
        self.assertEqual((bins[5]['lower'], bins[5]['upper'], bins[5]['accuracy']), (0.5, 0.6, 0))
        self.assertEqual(bins[8]['mean_confidence'], 0.8)
        self.assertEqual(bins[9]['upper'], 1)
        self.assertAlmostEqual(calibration['top_label_ece'], (0.5 + 0.2 + 1.0) / 3)
        self.assertAlmostEqual(calibration['multiclass_brier'], (0.5 + 0.06 + 2.0) / 3)

    def test_choice_calibration_rejects_other_primitives(self):
        row = {'id': 'clip', 'request': {'task': 'noul', 'question': 'Is there speech?',
               'question_id': 'speech', 'audio': [str(ROOT / 'examples/audios/score.wav')], 'audio_roles': ['input'], 'criteria': [0, 1]},
               'target': 1}
        prediction = {'id': 'clip', 'response': response_for(bundle_for(row['request']), 0.8)}
        with self.assertRaisesRegex(ValueError, 'Choice'):
            evaluate([row], [prediction], choice_calibration=True)

    def test_livetalk_retries_incomplete_bytes_and_rejects_an_unexpected_range(self):
        from io import BytesIO
        from benchmark.prepare_livetalk import ARCHIVE_BYTES, CorpusRanges

        class Response(BytesIO):
            status = 206
            headers = {"Content-Range": f"bytes 3-5/{ARCHIVE_BYTES}"}

        reader = CorpusRanges()
        self.assertEqual(reader.seek(3), 3)
        buf = bytearray(3)
        with patch("benchmark.prepare_livetalk.urlopen", side_effect=[Response(b"x"), Response(b"abc")]), \
             patch("benchmark.prepare_livetalk.time.sleep"):
            self.assertEqual(reader.readinto(buf), 3)
        self.assertEqual(bytes(buf), b"abc")
        self.assertEqual(reader.tell(), 6)
        with patch("benchmark.prepare_livetalk.urlopen", return_value=Response(b"wrong range")):
            with self.assertRaisesRegex(ValueError, "requested ZIP range"):
                reader.readinto(buf)

    def test_livetalk_rejects_an_incomplete_copy_of_the_official_split(self):
        from io import BytesIO
        from zipfile import ZipFile

        from benchmark.prepare_livetalk import extract_split

        buffer = BytesIO()
        with ZipFile(buffer, "w") as archive:
            archive.writestr("NISQA_Corpus/NISQA_TEST_LIVETALK/readme.txt", b"partial")
        with tempfile.TemporaryDirectory() as temp, ZipFile(buffer) as archive:
            with self.assertRaisesRegex(ValueError, "differ from the published"):
                extract_split(archive, Path(temp))

    def test_livetalk_review_keeps_human_ties_at_the_shortlist_boundary(self):
        from benchmark.rank_livetalk import bottom_tenth

        scores = [1, 2, 2] + [4] * 17
        records = [{"id": str(i), "human_mos": score} for i, score in enumerate(scores)]
        cutoff, selected = bottom_tenth(records, "human_mos")
        self.assertEqual(cutoff, 2)
        self.assertEqual(selected, {"0", "1", "2"})

    def test_task_demo_rejects_duplicate_override_keys(self):
        from examples.task_demo import main

        for task, flag, key, raw in [
            ('language', '--criteria', 'English', r'{"English":"A","Engl\u0069sh":"B","Japanese":null}'),
            ('language', '--criteria', 'name', '[{"name":"English","name":"French","description":null},'
                                               '{"name":"Japanese","description":null}]'),
            ('quality', '--score-values', 'low', '{"low":0,"low":1}'),
        ]:
            for mode in ('--print-request', '--validate-only'):
                with self.subTest(key=key, mode=mode):
                    stdout, stderr = StringIO(), StringIO()
                    with redirect_stdout(stdout), redirect_stderr(stderr):
                        result = main(['--task', task, flag, raw, mode])
                    self.assertEqual(result, 2)
                    self.assertEqual(stdout.getvalue(), '')
                    self.assertIn(f"Duplicate JSON key {key!r}", stderr.getvalue())

    def test_task_demo_previews_ordered_choices_from_checkout(self):
        result = subprocess.run(
            [sys.executable, '-I', '-S', '-X', 'utf8', str(ROOT / 'examples/task_demo.py'), '--task', 'language',
             '--criteria', '{"日本語":null,"English":"English"}', '--print-request'],
            encoding='utf-8', capture_output=True, timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(list(json.loads(result.stdout)['criteria'].items()),
                         [('日本語', None), ('English', 'English')])

    def test_task_demo_runs_the_selected_sample_with_vllm(self):
        from examples.task_demo import main

        with patch('qwen_audio_jev.cli.JevVLLMModel') as engine, redirect_stdout(StringIO()):
            engine.return_value.infer.return_value = {'answers': {}}
            result = main(['--task', 'streaming_vad', '--sample', '2', '--backend', 'vllm',
                           '--gpu-memory-utilization', '0.8', '--vllm-precision', 'native'])
        self.assertEqual(result, 0)
        engine.assert_called_once_with(None, variant='qwen-audio-3.1-jev-tiny', seq_length=2048,
                                       gpu_memory_utilization=0.8, jev_precision='native')
        [request], _ = engine.return_value.infer.call_args
        rows = load_examples(ROOT / 'examples/tasks/streaming_vad/samples.jsonl')
        self.assertEqual(request, rows[1]['request'])

    def test_finetune_cli_uses_package_training_helpers(self):
        from finetune import train
        from qwen_audio_jev import training

        self.assertIs(train.decision_states, training.decision_states)
        self.assertIs(train.supervised_loss, training.supervised_loss)

    def test_all_tasks_have_five_valid_examples_and_verified_audio(self):
        catalog=json.loads((ROOT/'examples/tasks/catalog.json').read_text())
        assets=json.loads((ROOT/'examples/audio_manifest.json').read_text())['audio']
        seen=set()
        self.assertEqual(len(catalog['tasks']),31)
        for task,entry in catalog['tasks'].items():
            if entry['audio_availability']=='publisher_download_required':
                rows=[json.loads(line) for line in (ROOT/'examples'/entry['samples']).read_text().splitlines()]
                self.assertEqual(len(rows),5)
                for row in rows:
                    validate_target(row['request'],row['target'])
                    self.assertTrue(row['provenance']['expected_audio_sha256'])
                continue
            rows=load_examples(ROOT/'examples'/entry['samples'])
            self.assertEqual(len(rows),5,task)
            for row in rows:
                self.assertEqual(row['task_id'],task)
                for path in row['request']['audio']:
                    key=Path(path).stem
                    if key in seen:continue
                    seen.add(key)
                    self.assertEqual(hashlib.sha256(Path(path).read_bytes()).hexdigest(),assets[key]['sha256'])
        self.assertEqual(len(seen),len(assets))

    def test_training_rejects_eval_sources_and_wrong_label_scale(self):
        source=ROOT/'examples/tasks/language/samples.jsonl'
        with self.assertRaisesRegex(ValueError,'split=train'):
            load_examples(source,training=True)
        rows=load_examples(source,training=True,allow_eval_examples=True)
        for bad in [99,0,None]:
            row=copy.deepcopy(rows[0]);row['target']=bad
            with tempfile.TemporaryDirectory() as directory:
                path=Path(directory)/'bad.jsonl';write_jsonl(path,[row])
                with self.assertRaisesRegex(ValueError,'exact criteria key'):
                    load_examples(path)
        score=load_examples(ROOT/'examples/tasks/quality/samples.jsonl')[0]
        score['target']=len(score['request']['criteria'])
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'bad-score.jsonl';write_jsonl(path,[score])
            with self.assertRaisesRegex(ValueError,'finite and in'):
                load_examples(path)

    def test_offline_supervision_mask_must_keep_the_single_decision(self):
        row = load_examples(ROOT / 'examples/tasks/language/samples.jsonl')[0]
        row['split'] = 'train'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'train.jsonl'
            for mask in (None, [1], [True], [1.0]):
                with self.subTest(mask=mask):
                    path.write_text(json.dumps(dict(row, supervision_mask=mask)) + '\n')
                    self.assertEqual(load_examples(path, training=True)[0]['target'], row['target'])
            for mask in ([0], [False], [0.5], [2], [], [1, 0], [[1]], 1, '1'):
                with self.subTest(mask=mask):
                    path.write_text(json.dumps(dict(row, supervision_mask=mask)) + '\n')
                    with self.assertRaisesRegex(ValueError, r'train\.jsonl:1: .*supervision_mask'):
                        load_examples(path, training=True)

    def test_streaming_label_count_does_not_hide_truncated_wav(self):
        row = load_examples(ROOT / 'examples/tasks/streaming_snr/samples.jsonl')[0]
        row['split'] = 'train'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'train.jsonl'
            audio = path.with_suffix('.wav')
            with wave.open(str(audio), 'wb') as stream:
                stream.setparams((1, 2, 16000, 0, 'NONE', ''))
                stream.writeframes(b'\0\0' * 2560 * len(row['target']))
            row['request']['audio'] = [audio.name]
            write_jsonl(path, [row])
            self.assertEqual(load_examples(path, training=True)[0]['target'], row['target'])
            full = audio.read_bytes()
            for missing in (1, 5120):
                with self.subTest(missing=missing):
                    audio.write_bytes(full[:-missing])
                    with self.assertRaisesRegex(ValueError, r'train\.jsonl:1: .*truncated'):
                        load_examples(path, training=True)
            for prefix in range(1, 8):
                with self.subTest(prefix=prefix):
                    audio.write_bytes(full[:prefix])
                    with self.assertRaisesRegex(ValueError, r'train\.jsonl:1: .*truncated'):
                        load_examples(path, training=True)

    def test_streaming_masks_and_audio_alignment_fail_before_model_load(self):
        source=load_examples(ROOT/'examples/tasks/streaming_snr/samples.jsonl')[0]
        for mutation in ['short-target','no-active-mask']:
            row=copy.deepcopy(source)
            if mutation=='short-target':row['target'].pop();row['supervision_mask'].pop()
            else:row['supervision_mask']=[0]*len(row['target'])
            with tempfile.TemporaryDirectory() as directory:
                path=Path(directory)/'bad.jsonl';write_jsonl(path,[row])
                with self.assertRaises(ValueError):load_examples(path)

    def test_public_sample_metadata_uses_relative_audio_and_public_source_ids(self):
        for path in (ROOT/'examples/tasks').glob('*/samples.jsonl'):
            for line in path.read_text().splitlines():
                row=json.loads(line)
                for audio in row['request']['audio']:
                    self.assertFalse(Path(audio).is_absolute())
                    self.assertNotIn('://',audio)
                provenance=row['provenance']
                self.assertTrue(provenance['source_url'].startswith('https://'))
                self.assertTrue(provenance['license'])
                self.assertTrue(provenance['attribution'])
                self.assertFalse(Path(provenance['source_id']).is_absolute())
                for field in ['source_manifest','source_ref','source_allowlist_uri','uri']:
                    self.assertNotIn(field,provenance)

    def test_native_conversion_preserves_fractional_score_and_segment(self):
        user={'role':'user','content':[{'type':'input_audio','input_audio':{'data':'https://example.invalid/file.wav','start_time':2,'duration':3}},
          {'type':'text','text':json.dumps({'state':{'audio':[{'role':'input'}]},'questions':{
              'q':{'type':'score','instructions':'Quality?','criteria':['low','mid','high']}}})}]}
        assistant={'role':'assistant','content':json.dumps({'answers':{'q':{'score':1.25}}})}
        row,audio=native_row({'id':'native-1','messages':[user,assistant]},'quality')
        self.assertEqual(row['target'],1.25)
        self.assertEqual(audio[0]['start_time'],2)
        self.assertEqual(audio[0]['duration'],3)
        self.assertEqual(row['provenance'],{'format':'user-provided labelled ChatML'})
        with self.assertRaisesRegex(ValueError,'Hidden gold'):
            native_row({'gold_status':'UNLABELED'},'quality')

    def test_streaming_native_conversion_preserves_mask_and_offset(self):
        original=dict(id='stream-source',streaming=True,step_samples=2560,
                      audio=dict(path='/source.wav',start_sample=2560,num_samples=5120,sample_rate=16000),
                      decision_labels=[-100,3],decision_mask=[0,1])
        row,audio=streaming_native_row(original,'streaming_snr')
        self.assertEqual(row['target'],[-100,3])
        self.assertEqual(row['supervision_mask'],[0,1])
        self.assertEqual(audio[0]['start_sample'],2560)
        self.assertTrue(row['request']['streaming'])


class SplitCheckTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for name, value in [('a', 1), ('b', 2), ('c', 3)]:
            with wave.open(str(self.root / (name + '.wav')), 'wb') as stream:
                stream.setparams((1, 2, 16000, 0, 'NONE', ''))
                stream.writeframes(bytes([value, 0]) * 2560)

    def row(self, split, name, audio, speaker=None):
        return dict(id=name, split=split, target=1, provenance={'speaker': speaker},
                    request=dict(task='noul', question='Same source?', audio=audio))

    def check(self, train, validation, test=None, group=False, code=0):
        args = [sys.executable, '-S', str(ROOT / 'benchmark/check_splits.py')]
        for name, rows in [('train', train), ('validation', validation), ('test', test)]:
            if rows is not None:
                path = self.root / (name + '.jsonl')
                path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
                args.extend(['--' + name, str(path)])
        if group:
            args.extend(['--group-key', 'speaker'])
        proc = subprocess.run(args, cwd=self.root.parent, text=True, capture_output=True,
                              env=dict(os.environ, PYTHONPATH=''), timeout=20)
        self.assertEqual(proc.returncode, code, (proc.stdout, proc.stderr))
        self.assertNotIn('Traceback', proc.stderr)
        if code == 2:
            self.assertEqual(proc.stdout, '')
            return proc.stderr
        self.assertNotIn(str(self.root), proc.stdout)
        return json.loads(proc.stdout)

    def test_intra_split_reuse_and_streaming(self):
        train = [self.row('train', 't1', 'a.wav'), self.row('train', 't2', 'a.wav')]
        train[0]['request']['streaming'] = True
        train[0]['target'] = [1]
        result = self.check(train, [self.row('validation', 'v', 'b.wav')])
        self.assertEqual(result['status'], 'NO_OVERLAP_DETECTED')
        self.assertEqual(result['splits']['train']['records'], 2)
        self.assertEqual(result['splits']['train']['unique_audio'], 1)
        self.assertEqual(result['fingerprints'], {'pcm_wav': 2, 'file_bytes': 0})
        self.assertIsNone(result['group_key'])

    def test_pcm_with_different_metadata_and_swapped_pair_roles(self):
        data = (self.root / 'a.wav').read_bytes()
        # Add a RIFF chunk before the sample data without changing any samples.
        edited = data[:36] + b'JUNK\x04\x00\x00\x00note' + data[36:]
        (self.root / 'copy.wav').write_bytes(edited[:4] + (len(edited)-8).to_bytes(4, 'little') + edited[8:])
        train = self.row('train', 't', ['b.wav', 'a.wav'])
        validation = self.row('validation', 'v', ['copy.wav', 'c.wav'])
        for row in [train, validation]:
            row['request']['audio_roles'] = ['reference', 'comparison']
        result = self.check([train], [validation], code=1)
        self.assertEqual(result['status'], 'OVERLAP')
        match = result['comparisons'][0]
        self.assertEqual(match['audio'], 1)
        self.assertEqual(match['affected_records'], {'train': 1, 'validation': 1})
        self.assertEqual(match['examples']['audio'], [[{'id': 't', 'slot': 1}, {'id': 'v', 'slot': 0}]])

    def test_test_split_is_checked_against_both_and_group_values_are_private(self):
        train = self.row('train', 't', 'a.wav', ['private-A', 'private-B'])
        validation = self.row('validation', 'v', 'b.wav', 42)
        test = self.row('test', 'v', 'c.wav', ['private-B', '42'])
        report = self.check([train], [validation], [test], group=True, code=1)
        self.assertNotIn('private-', json.dumps(report))
        self.assertEqual([(c['splits'], c['ids'], c['audio'], c['groups']) for c in report['comparisons']],
                         [(['train', 'validation'], 0, 0, 0), (['train', 'test'], 0, 0, 1),
                          (['validation', 'test'], 1, 0, 1)])

    def test_exact_bytes_for_other_formats_and_bounded_examples(self):
        for name in ['one.flac', 'two.flac']:
            (self.root / name).write_bytes(b'opaque fixture')
        a = [self.row('train', str(n), 'one.flac') for n in range(12)]
        b = [self.row('validation', str(n), 'two.flac') for n in range(12)]
        report = self.check(a, b, code=1)
        self.assertEqual(report['fingerprints']['file_bytes'], 2)
        pair = report['comparisons'][0]
        self.assertEqual((pair['ids'], pair['audio']), (12, 1))
        self.assertEqual(len(pair['examples']['ids']), 5)
        self.assertEqual(pair['affected_records'], {'train': 12, 'validation': 12})

    def test_group_counts_include_all_members_and_deduplicate_multiple_hits(self):
        train = [self.row('train', 't1', 'a.wav', 'A'), self.row('train', 't2', 'b.wav', 'A')]
        val = [self.row('validation', 't1', 'a.wav', ['A', 'A']),
               self.row('validation', 'v2', 'c.wav', 'A'),
               self.row('validation', 'v3', 'c.wav', 'B')]
        result = self.check(train, val, group=True, code=1)
        pair = result['comparisons'][0]
        self.assertEqual((pair['ids'], pair['audio'], pair['groups']), (1, 1, 1))
        self.assertEqual(pair['affected_records'], {'train': 2, 'validation': 2})

    def test_reject_wrong_split_incomplete_groups_and_truncated_wav(self):
        a = self.row('train', 't', 'a.wav', 'first')
        b = self.row('validation', 'v', 'b.wav')
        self.assertIn('validation', self.check([a], [dict(b, split='test')], code=2))
        for bad in (None, True, '', [], ['x', '  '], {}):
            b['provenance']['speaker'] = bad
            with self.subTest(value=bad):
                self.assertIn('provenance.speaker', self.check([a], [b], group=True, code=2))
        path = self.root / 'b.wav'
        path.write_bytes(path.read_bytes()[:-2])
        self.assertIn('truncated', self.check([a], [b], code=2))


    def split(self, rows, size, name='out', seed=42, code=0, stratify=False):
        source = self.root / 'pool.jsonl'
        payload = ''.join(json.dumps(row) + '\n' for row in rows).encode()
        source.write_bytes(payload)
        out = self.root / name
        args = [sys.executable, '-S', str(ROOT / 'benchmark/split_train.py'),
                '--train', str(source), '--out-dir', str(out), '--validation-size', str(size),
                '--group-key', 'speaker', '--seed', str(seed)]
        if stratify:
            args.append('--stratify-choice')
        proc = subprocess.run(args, cwd=self.root.parent, text=True, capture_output=True,
                              env=dict(os.environ, PYTHONPATH=''), timeout=20)
        self.assertEqual(source.read_bytes(), payload)
        self.assertEqual(proc.returncode, code, (proc.stdout, proc.stderr))
        self.assertNotIn('Traceback', proc.stderr)
        if code:
            self.assertEqual(proc.stdout, '')
            return proc.stderr
        train = load_examples(out / 'train.jsonl', training=True)
        validation = load_examples(out / 'validation.jsonl')
        self.assertTrue(train and validation)
        report = json.loads(proc.stdout)
        self.assertEqual((report['train'], report['validation']), (len(train), len(validation)))
        self.assertEqual(report['requested_validation'], size)
        self.assertEqual('warning' in report, len(validation) != size)
        self.assertNotIn(str(self.root), proc.stdout)
        self.assertNotIn('private-', proc.stdout)
        self.assertEqual(self.check(train, validation, group=True)['status'], 'NO_OVERLAP_DETECTED')
        for split, subset in [('train', train), ('validation', validation)]:
            ids = {r['id'] for r in subset}
            self.assertEqual(subset, [dict(r, split=split) for r in load_examples(source) if r['id'] in ids])
        self.assertCountEqual([r['id'] for r in train + validation], [r['id'] for r in rows])
        return {r['id'] for r in validation}

    def test_grouped_split_links_speakers_and_identical_pcm_across_slots(self):
        wav = (self.root / 'b.wav').read_bytes()
        edited = wav[:36] + b'JUNK\x04\x00\x00\x00note' + wav[36:]
        (self.root / 'alt.wav').write_bytes(edited[:4] + (len(edited)-8).to_bytes(4, 'little') + edited[8:])
        (self.root / 'four.flac').write_bytes(b'four')
        pair = self.row('train', 'pair', ['a.wav', 'b.wav'], ['private-A', 42])
        pair['request']['audio_roles'] = ['reference', 'comparison']
        stream = self.row('train', 'masked', 'c.wav', ' 42 ')
        stream.update(target=[1], supervision_mask=[1], task_id='任务')
        stream['request']['streaming'] = True
        rows = [pair, stream, self.row('train', 'copy', 'alt.wav', 'private-C'),
                self.row('train', 'alone', 'four.flac', 'private-D')]
        self.assertEqual(self.split(rows, 2), {'alone'})
        self.assertEqual(self.split(rows[::-1], 2, 'reverse'), {'alone'})
        self.assertIn('connected', self.split(rows[:-1], 1, 'bad', code=2))
        self.assertFalse((self.root / 'bad').exists())

    def test_grouped_split_is_seeded_and_preserves_input_order(self):
        rows = []
        for i in range(20):
            name = f'{i}.flac'
            (self.root / name).write_bytes(bytes([i]))
            rows.append(self.row('train', str(i), name, i // 2))
        first = self.split(rows, 6)
        self.assertEqual(len(first), 6)
        self.assertEqual(first, self.split(rows[::-1], 6, 'reversed'))
        self.assertNotEqual(first, self.split(rows, 6, 'other', seed=7))
        self.assertEqual(len(self.split(rows, 1, 'small')), 2)
        manifest = self.root / 'out' / 'train.jsonl'
        self.assertFalse(Path(json.loads(manifest.read_text().splitlines()[0])['request']['audio'][0]).is_absolute())
        before = manifest.read_bytes()
        self.split(rows, 6, code=2)
        self.assertEqual(manifest.read_bytes(), before)

    def test_validation_size_uses_feasible_combinations_of_whole_groups(self):
        from benchmark.split_train import select_validation

        # A four-row group can block the only way to make five rows (two plus three).
        groups = [['a', 'b', 'c', 'd'], ['e', 'f'], ['g', 'h', 'i']]
        for seed in range(10):
            self.assertEqual(select_validation(groups, 5, seed), set('efghi'))
            self.assertEqual(len(select_validation(groups, 8, seed)), 7)

    def test_stratify_choice_covers_rare_classes_and_rejects_ambiguous_groups(self):
        rows = []
        for i, label in enumerate(['rare'] * 2 + ['medium'] * 5 + ['common'] * 13):
            path = f'{i}.flac'
            (self.root / path).write_bytes(bytes([i]))
            row = self.row('train', str(i), path, i)
            row['request'].update(task='choice', criteria=['rare', 'medium', 'common'])
            row['target'] = label
            rows.append(row)
        selected = self.split(rows, 5, stratify=True)
        self.assertCountEqual([r['target'] for r in rows if r['id'] in selected],
                              ['rare', 'medium', 'common', 'common', 'common'])
        self.assertEqual(self.split(rows[::-1], 5, 'reverse', stratify=True), selected)
        for size in [2, 18]:
            self.assertIn('each class', self.split(rows, size, 'bad', code=2, stratify=True))
        for group, reason in [(1, 'independent'), (2, 'multiple labels')]:
            rows[0]['provenance']['speaker'] = group
            self.assertIn(reason, self.split(rows, 5, 'bad', code=2, stratify=True))
        rows[0]['provenance']['speaker'] = 0
        rows[0]['request']['criteria'].reverse()
        self.assertIn('criteria', self.split(rows, 5, 'bad', code=2, stratify=True))
        self.assertFalse((self.root / 'bad').exists())

    def test_grouped_split_rejects_bad_pool_before_writing(self):
        left = self.row('train', 'a', 'a.wav', 'a')
        right = self.row('train', 'b', 'b.wav', 'b')
        for bad in [dict(right, split='test'), dict(right, split='validation'), dict(right, split='demo'),
                    dict(right, id='a'), dict(right, provenance={}), dict(right, target=3),
                    dict(right, extra=float('nan'))]:
            with self.subTest(row=bad):
                self.split([left, bad], 1, code=2)
                self.assertFalse((self.root / 'out').exists())
        for size in (0, -1, 2):
            self.assertIn('validation-size', self.split([left, right], size, code=2))
            self.assertFalse((self.root / 'out').exists())
        self.assertIn('offline Choice', self.split([left, right], 1, code=2, stratify=True))
        self.assertFalse((self.root / 'out').exists())


class MetricTests(unittest.TestCase):
    def test_predictions_keep_one_model_across_the_run(self):
        from qwen_audio_jev.variants import JEV, JEV_TINY

        rows = load_examples(ROOT / 'examples/tasks/turn_completion/samples.jsonl')[:2]
        predictions = [{'id': row['id'], 'response': response_for(bundle_for(row['request']), 0.8)}
                       for row in rows]
        legacy = evaluate(rows, predictions)
        for name in (JEV, JEV_TINY):
            for prediction in predictions:
                prediction['response']['model'] = name
            self.assertEqual(evaluate(rows, predictions), legacy)
        predictions[1]['response']['model'] = JEV
        with self.assertRaisesRegex(ValueError, 'model'):
            evaluate(rows, predictions)
        for prediction in predictions:
            prediction['response']['model'] = 'unknown'
        with self.assertRaisesRegex(ValueError, 'model'):
            evaluate(rows, predictions)

    def test_stream_model_must_match_on_every_step(self):
        from qwen_audio_jev.variants import JEV, JEV_TINY

        row = load_examples(ROOT / 'examples/tasks/streaming_vad/samples.jsonl')[0]
        with wave.open(row['request']['audio'][0]) as wav:
            samples = wav.getnframes()
        bundle = bundle_for(row['request'])
        response = stream_response_for(bundle, [0.5] * len(row['target']), samples)
        predictions = [{'id': row['id'], 'response': response}]
        legacy = evaluate([row], predictions)
        for step in response['steps']:
            step['response']['model'] = JEV_TINY
        self.assertEqual(evaluate([row], predictions), legacy)
        response['steps'][-1]['response']['model'] = JEV
        with self.assertRaisesRegex(ValueError, 'model'):
            evaluate([row], predictions)

    def test_binary_ties_perfect_and_single_class(self):
        tied=binary_metrics([0,1],[0.5,0.5])
        self.assertEqual(tied['roc_auc'],0.5);self.assertEqual(tied['eer'],0.5)
        perfect=binary_metrics([0,0,1,1],[0.1,0.2,0.8,0.9])
        self.assertEqual(perfect['roc_auc'],1);self.assertEqual(perfect['eer'],0)
        self.assertIsNone(binary_metrics([1,1],[0.6,0.7])['roc_auc'])

    def test_binary_labels_may_be_serialized_as_floats(self):
        # validate_target accepts int or float, and the bundled Noul tutorials use both.
        probabilities=[0.1,0.2,0.8,0.9]
        expected=binary_metrics([0,0,1,1],probabilities)
        for gold in [[0.0,0.0,1.0,1.0],[0,0.0,1,1.0]]:
            with self.subTest(gold=gold):self.assertEqual(binary_metrics(gold,probabilities),expected)
        self.assertEqual(expected['roc_auc'],1);self.assertEqual(expected['eer'],0)
        with self.assertRaisesRegex(ValueError,'hard 0/1'):binary_metrics([0,0.5,1],probabilities[:3])

    def test_validation_f1_threshold_groups_ties_and_can_be_frozen(self):
        source = load_examples(ROOT / 'examples/tasks/speech_activity/samples.jsonl')[0]
        rows, predictions = [], []
        bundle = bundle_for(source['request'])
        # Equal maxima at .9 and .7. A partial group at .7 is not reachable.
        for i, (y, p) in enumerate([(1, .9), (0, .8), (1, .7), (0, .7)]):
            rows.append(dict(source, id=str(i), target=y, split='validation'))
            predictions.append(dict(id=str(i), response=response_for(bundle, p)))
        report = evaluate(rows, predictions[::-1], threshold='validation-f1')
        self.assertEqual(report.pop('threshold_selection'), 'validation-f1')
        self.assertEqual(report['threshold'], .9)
        self.assertAlmostEqual(report['f1'], 2 / 3)
        self.assertEqual(report, evaluate(rows, predictions, threshold=.9))

        for split in ['train', 'demo', 'test']:
            rows[0]['split'] = split
            with self.assertRaisesRegex(ValueError, 'validation'):
                evaluate(rows, predictions, threshold='validation-f1')
        rows[0]['split'] = 'validation'
        with self.assertRaisesRegex(ValueError, 'both'):
            evaluate(rows[:1], predictions[:1], threshold='validation-f1')
        with self.assertRaisesRegex(ValueError, 'hard 0/1'):
            evaluate([dict(rows[0], target=.25), rows[1]], predictions[:2], threshold='validation-f1')

    def test_streaming_f1_threshold_uses_only_supervised_steps(self):
        row = load_examples(ROOT / 'examples/tasks/streaming_vad/samples.jsonl')[0]
        with wave.open(row['request']['audio'][0]) as wav:
            samples = wav.getnframes()
        n = len(row['target'])
        row.update(split='validation', target=[-100] * (n - 2) + [1, 0],
                   supervision_mask=[0] * (n - 2) + [1, 1])
        response = stream_response_for(bundle_for(row['request']), [.99] * (n - 2) + [.4, .2], samples)
        report = evaluate([row], [{'id': row['id'], 'response': response}], threshold='validation-f1')
        self.assertEqual(report['decisions'], 2)
        self.assertEqual(report['threshold'], .4)
        self.assertEqual(report['f1'], 1)

    def test_every_bundled_noul_tutorial_is_scoreable(self):
        catalog=json.loads((ROOT/'examples/tasks/catalog.json').read_text())
        for task,entry in catalog['tasks'].items():
            if entry['request']['task']!='noul' or entry['audio_availability']!='bundled':continue
            rows=load_examples(ROOT/'examples'/entry['samples']);predictions=[]
            for row in rows:
                bundle=bundle_for(row['request'])
                if row['request'].get('streaming'):
                    response=stream_response_for(bundle,[0.9 if y else 0.1 for y in row['target']],2560*len(row['target']))
                else:
                    response=response_for(bundle,0.9 if row['target'] else 0.1)
                predictions.append({'id':row['id'],'response':response})
            with self.subTest(task=task):
                self.assertEqual(evaluate(rows,predictions)['accuracy'],1)

    def test_streaming_score_checks_audio_length_within_the_last_step(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'clip.wav'
            with wave.open(str(path), 'wb') as audio:
                audio.setparams((1, 2, 16000, 0, 'NONE', ''))
                audio.writeframes(bytes(3000 * 2))
            request = normalize_request(dict(task='noul', question='Speech?', audio=[str(path)],
                                             streaming=True, pad_final_chunk=True))
            row = dict(id='clip', request=request, target=[0, 1], supervision_mask=[1, 1])
            for samples in (2561, 2999, 3001, 5120):
                # All of these responses have two valid steps, just like the reference.
                response = stream_response_for(bundle_for(request), [0.1, 0.9], samples)
                with self.subTest(samples=samples), self.assertRaisesRegex(ValueError, 'clip'):
                    evaluate([row], [dict(id='clip', response=response)])
            with wave.open(str(path), 'wb') as audio:
                audio.setparams((1, 2, 16000, 0, 'NONE', ''))
                audio.writeframes(bytes(5120 * 2))
            request.pop('pad_final_chunk')
            partial = stream_response_for(bundle_for(request), [0.1, 0.9], 5119)
            with self.assertRaisesRegex(ValueError, 'padding'):
                evaluate([row], [dict(id='clip', response=partial)])
            full = stream_response_for(bundle_for(request), [0.1, 0.9], 5120)
            self.assertEqual(evaluate([row], [dict(id='clip', response=full)])['accuracy'], 1)

    def test_score_normalization_ids_and_streaming_mask(self):
        source=load_examples(ROOT/'examples/tasks/quality/samples.jsonl')[:1]
        row=copy.deepcopy(source[0]);row['target']=1.0
        request=row['request'];k=len(request['criteria']);bundle=bundle_for(request)
        prediction={'id':row['id'],'response':response_for(bundle,[1.0]+[0.0]*(k-1))}
        result=evaluate([row],[prediction])
        self.assertEqual(result['mae_normalized'],1/(k-1))
        self.assertIsNone(result['pearson'])
        for predictions in [[],[prediction,prediction],[dict(prediction,id='wrong')]]:
            with self.assertRaisesRegex(ValueError,'IDs'):evaluate([row],predictions)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'audio.wav'
            with wave.open(str(path),'wb') as audio:
                audio.setnchannels(1);audio.setsampwidth(2);audio.setframerate(16000);audio.writeframes(b'\0\0'*3000)
            req=normalize_request(dict(task='noul',question='Speech?',audio=[str(path)],streaming=True,pad_final_chunk=True))
            row=dict(id='stream',request=req,target=[-100,1],supervision_mask=[0,1])
            response=stream_response_for(bundle_for(req),[0.99,0.8],3000)
            result=evaluate([row],[dict(id='stream',response=response)])
            self.assertEqual(result['decisions'],1)
            self.assertAlmostEqual(result['brier'],0.04)


@unittest.skipUnless(hf_fixture.hf_available(), 'Optional native HF inference checks')
class BenchmarkDeviceTests(unittest.TestCase):
    def test_resident_tiny_cpu_predictions_and_gpu_default(self):
        from benchmark.run import main
        from transformers.feature_extraction_utils import BatchFeature
        from qwen_audio_jev.hf import JevForAudioDecision
        from qwen_audio_jev.hf.inference import load_inference_model

        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ), redirect_stdout(StringIO()):
            root = Path(temp)
            ckpt = root / 'checkpoint'
            JevForAudioDecision(hf_fixture.NativeHFTests.config('tiny')).save_pretrained(ckpt)
            with wave.open(str(root / 'sample.wav'), 'wb') as wav:
                wav.setparams((1, 2, 16000, 0, 'NONE', ''))
                wav.writeframes(bytes(3000 * 2))
            clip = {'audio': ['sample.wav'], 'question': 'Is speech present?', 'task': 'noul'}
            data = root / 'test.jsonl'
            write_jsonl(data, [
                {'id': 'clip', 'split': 'test', 'request': clip, 'target': 1},
                {'id': 'windows', 'split': 'test', 'request': dict(clip, streaming=True, pad_final_chunk=True),
                 'target': [0, 1], 'supervision_mask': [0, 1]},
            ])
            predictions = root / 'predictions.jsonl'
            args = ['--data', str(data), '--checkpoint', str(ckpt), '--output', str(predictions)]
            with patch('torch.cuda.device_count', return_value=0), self.assertRaisesRegex(RuntimeError, 'one visible GPU'):
                main(args)
            self.assertFalse(predictions.exists())

            inputs = hf_fixture.NativeHFTests.inputs()
            inputs['fake_token_len'] = [2]
            stream_inputs = dict(inputs, decision_positions=[6, 7])
            del stream_inputs['decision_position']
            with patch('qwen_audio_jev.hf.processing_jev.JevProcessor.from_pretrained') as processor, \
                    patch('qwen_audio_jev.hf.streaming_jev.streaming_inputs', return_value=(BatchFeature(stream_inputs), 3000)), \
                    patch('qwen_audio_jev.hf.inference.load_inference_model', wraps=load_inference_model) as loader, \
                    patch('torch.cuda.device_count', side_effect=AssertionError('unexpected GPU check')):
                processor.return_value.return_value = BatchFeature(data=inputs)
                main(args + ['--gpus', '0'])
            loader.assert_called_once_with(ckpt, 'cpu', decision_head=None)
            rows = load_examples(data)
            answers = [json.loads(line) for line in predictions.read_text().splitlines()]
            self.assertEqual([v['id'] for v in answers], ['clip', 'windows'])
            self.assertEqual(answers[0]['response']['model'], 'qwen-audio-3.1-jev-tiny')
            for step in answers[1]['response']['steps']:
                self.assertEqual(step['response']['model'], 'qwen-audio-3.1-jev-tiny')
            for row, answer in zip(rows, answers):
                self.assertEqual(evaluate([row], [answer])['decisions'], 1)
            self.assertEqual(answers[-1]['response']['padded_samples'], 2120)
            receipt = json.loads(predictions.with_suffix('.run.json').read_text())
            self.assertEqual((receipt['device'], receipt['dtype'], receipt['records']), ('cpu', 'torch.float32', 2))

    def test_cpu_benchmark_rejects_base_before_model_load(self):
        from benchmark.run import main
        from qwen_audio_jev.variants import JEV

        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ):
            output = Path(temp) / 'predictions.jsonl'
            with patch('qwen_audio_jev.hf_runner.inspect_hf_checkpoint', return_value={'variant': JEV}), \
                    self.assertRaisesRegex(ValueError, 'CPU inference requires a Jev-Tiny'):
                main(['--data', str(ROOT / 'examples/tasks/language/samples.jsonl'), '--checkpoint', str(Path(temp) / 'base'),
                      '--output', str(output), '--gpus', '0'])
            self.assertFalse(output.exists())


@unittest.skipUnless(hf_fixture.hf_available(),'Optional torch and Transformers training checks')
class TrainingTests(unittest.TestCase):
    def test_training_states_match_inference_and_heads_update(self):
        import torch
        from finetune.train import decision_states, supervised_loss
        from qwen_audio_jev.hf import JevForAudioDecision
        for variant in ['base','tiny']:
            model=JevForAudioDecision(hf_fixture.NativeHFTests.config(variant)).eval().requires_grad_(False)
            inputs=hf_fixture.NativeHFTests.inputs()
            if variant=='tiny':inputs['fake_token_len']=[2]
            with torch.no_grad():
                expected=model(**inputs).decision_state
                states=decision_states(model,inputs)
            torch.testing.assert_close(states,expected,rtol=0,atol=0)
            for task,target in [('choice','B'),('noul',1),('score',1.25)]:
                head=getattr(model.jev_decision_head,task);head.requires_grad_(True)
                before=head.weight.detach().clone();optimizer=torch.optim.SGD(head.parameters(),lr=0.1)
                request={'task':task,'criteria':['A','B','C']}
                loss=supervised_loss(head(states),request,target)
                loss.backward();optimizer.step();optimizer.zero_grad()
                self.assertTrue(torch.isfinite(loss));self.assertFalse(torch.equal(before,head.weight))
                head.requires_grad_(False)
            self.assertIsNone(next(model.audio_encoder.parameters()).grad)

    def test_adaptor_backprop_and_streaming_soft_score_loss(self):
        import torch
        from finetune.train import decision_states, supervised_loss
        from qwen_audio_jev.hf import JevForAudioDecision
        model=JevForAudioDecision(hf_fixture.NativeHFTests.config('tiny')).eval().requires_grad_(False)
        model.audio_adaptor.requires_grad_(True)
        inputs=hf_fixture.NativeHFTests.inputs();inputs['fake_token_len']=[2]
        loss=decision_states(model,inputs).square().mean();loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in model.audio_adaptor.parameters()))
        logits=torch.tensor([[100.,0.,0.],[0.,0.,0.]],requires_grad=True)
        request={'task':'score','criteria':['low','mid','high'],'streaming':True}
        loss=supervised_loss(logits,request,[-100,1.25],[0,1]);loss.backward()
        self.assertAlmostEqual(loss.item(),__import__('math').log(3),places=6)
        torch.testing.assert_close(logits.grad[0],torch.zeros(3))
        self.assertTrue(logits.grad[1,1]<0 and logits.grad[1,2]>0)


if __name__=='__main__':unittest.main()
