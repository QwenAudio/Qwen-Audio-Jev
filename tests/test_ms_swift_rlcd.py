import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from finetune.ms_swift.prepare import prepare


class PrepareTests(unittest.TestCase):
    def test_cpu_recipe_and_overwrite_guard(self):
        from unittest.mock import patch
        from finetune.ms_swift.train_cpu import main

        with tempfile.TemporaryDirectory() as tmp, patch('subprocess.run') as run:
            root = Path(tmp)
            (root / 'config.json').write_text('{}')
            output = root / 'new run'
            args = ['--model', tmp, '--output', str(output)]
            main(args)
            cmd = run.call_args.args[0]
            for flag, value in [('--loss_type', 'scoring'), ('--task_type', 'decision'), ('--save_strategy', 'epoch'),
                                ('--model_type', 'qwen_audio_jev'), ('--freeze_parameters_ratio', '1'),
                                ('--trainable_parameters', 'jev_decision_head.'), ('--output_dir', str(output))]:
                self.assertEqual(cmd[cmd.index(flag) + 1], value)
            for flag, value in [('--device_map', 'cpu'), ('--use_cpu', 'true'), ('--bf16', 'false'),
                                ('--torch_dtype', 'float32')]:
                self.assertEqual(cmd[cmd.index(flag) + 1], value)
            self.assertEqual(run.call_args.kwargs['env']['ACCELERATE_USE_CPU'], 'true')
            self.assertNotIn('jev_portable', cmd)
            self.assertEqual(run.call_args.kwargs['env']['USE_SWIFT_V5'], '0')
            self.assertTrue(run.call_args.kwargs['check'])
            self.assertEqual(len((output / 'train.jsonl').read_text().splitlines()), 3)
            self.assertEqual(len((output / 'validation.jsonl').read_text().splitlines()), 3)
            with patch('sys.stderr'), self.assertRaises(SystemExit):
                main(args)
            run.assert_called_once()

    def test_cuda_requires_one_bf16_gpu_before_creating_output(self):
        from unittest.mock import MagicMock, patch
        from finetune.ms_swift.train_cpu import main

        torch = MagicMock()
        with (tempfile.TemporaryDirectory() as tmp, patch('subprocess.run') as run,
              patch.dict('sys.modules', torch=torch), patch.dict('os.environ', {
                  'CUDA_VISIBLE_DEVICES': '3', 'ACCELERATE_USE_CPU': 'true',
                  'NPROC_PER_NODE': '1', 'NNODES': '1', 'WORLD_SIZE': '1'})):
            root = Path(tmp)
            (root / 'config.json').write_text('{}')
            output = root / 'run'
            args = ['--model', tmp, '--device', 'cuda', '--output', str(output), '--loss-type', 'jev_rlcd']
            for count, bf16, message in [(0, False, 'CUDA_VISIBLE_DEVICES'), (2, True, 'CUDA_VISIBLE_DEVICES'),
                                         (1, False, 'BF16')]:
                torch.cuda.is_available.return_value = count > 0
                torch.cuda.device_count.return_value = count
                torch.cuda.is_bf16_supported.return_value = bf16
                with patch('sys.stderr') as err, self.assertRaises(SystemExit):
                    main(args)
                self.assertIn(message, err.write.call_args.args[0])
                self.assertFalse(output.exists())
            torch.cuda.is_bf16_supported.assert_called_once_with(including_emulation=False)
            torch.cuda.is_bf16_supported.return_value = True
            with patch.dict('os.environ', NPROC_PER_NODE='2'), patch('sys.stderr') as err, self.assertRaises(SystemExit):
                main(args)
            self.assertIn('NPROC_PER_NODE', err.write.call_args.args[0])
            self.assertFalse(output.exists())
            run.assert_not_called()

            main(args)
            cmd = run.call_args.args[0]
            for flag, value in [('--use_cpu', 'false'), ('--device_map', 'cuda:0'), ('--bf16', 'true'),
                                ('--torch_dtype', 'float32'), ('--fp16', 'false'), ('--loss_type', 'jev_rlcd'),
                                ('--trainable_parameters', 'jev_decision_head.')]:
                self.assertEqual(cmd[cmd.index(flag) + 1], value)
            env = run.call_args.kwargs['env']
            self.assertEqual(env['ACCELERATE_USE_CPU'], 'false')
            self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '3')

    def test_portable_requires_original_base_and_fresh_training(self):
        from unittest.mock import patch
        from finetune.ms_swift.train_cpu import main
        with tempfile.TemporaryDirectory() as tmp, patch('subprocess.run') as run:
            root = Path(tmp)
            (root / 'config.json').write_text('{}')
            target = root / 'heads only'
            args = ['--model', tmp, '--output', str(target), '--portable']
            with patch('sys.stderr') as err, self.assertRaises(SystemExit):
                main(args)
            self.assertIn('HF_EXPORT_COMPLETE.json', err.write.call_args.args[0])
            self.assertFalse(target.exists())
            (root / 'HF_EXPORT_COMPLETE.json').write_text('{}')
            with patch('sys.stderr') as err, self.assertRaises(SystemExit):
                main(args + ['--resume-from-checkpoint', tmp])
            self.assertIn('resume', err.write.call_args.args[0])
            self.assertFalse(target.exists())
            run.assert_not_called()

    def test_preflight_rejects_leaks_and_allows_retry_with_shared_reference(self):
        from unittest.mock import patch
        from finetune.ms_swift.train_cpu import main

        clips = Path(__file__).resolve().parents[1] / 'finetune/ms_swift/examples'
        with tempfile.TemporaryDirectory() as tmp, patch('subprocess.run') as run:
            root = Path(tmp)
            (root / 'config.json').write_text('{}')
            for name in ('up', 'down', 'go'):
                (root / f'{name}.wav').write_bytes(sorted((clips / name).glob('*.wav'))[0].read_bytes())
            (root / 'copy.wav').write_bytes((root / 'up.wav').read_bytes())
            (root / 'other.wav').write_bytes(sorted((clips / 'go').glob('*.wav'))[1].read_bytes())
            train, validation, output = root / 'train.jsonl', root / 'validation.jsonl', root / 'run'
            args = ['--model', tmp, '--output', str(output), '--train', str(train), '--validation', str(validation)]

            def row(split, uid, audio, roles=None):
                request = dict(task='noul', question='Same speaker?', audio=audio, audio_roles=roles)
                return json.dumps(dict(id=uid, split=split, request=request, target=1)) + '\n'

            # The second use of up.wav as a reference cannot erase its earlier use as an input.
            train.write_text(row('train', 'a', ['go.wav', 'up.wav'], ['reference', 'comparison'])
                             + row('train', 'c', ['up.wav', 'other.wav'], ['reference', 'comparison']))
            for uid, audio, roles, error in [
                ('a', ['down.wav'], None, 'ID'),
                ('b', ['copy.wav'], None, 'audio'),
                ('b', ['go.wav'], None, 'audio'),
                ('b', ['go.wav'], ['reference'], 'audio'),
                ('b', ['down.wav', 'copy.wav'], ['input', 'reference'], 'audio'),
                ('b', ['missing.wav'], None, 'missing'),
            ]:
                with self.subTest(uid=uid, audio=audio, roles=roles):
                    validation.write_text(row('validation', uid, audio, roles))
                    with patch('sys.stderr') as err, self.assertRaises(SystemExit):
                        main(args)
                    self.assertIn(error, err.write.call_args.args[0])
                    self.assertFalse(output.exists())
                    run.assert_not_called()

            validation.write_text(row('validation', 'b', ['down.wav', 'go.wav'], ['comparison', 'reference']))
            main(args)
            run.assert_called_once()
            data = json.loads((output / 'validation.jsonl').read_text())
            request = json.loads(data['chat_template_kwargs']['jev_request'])
            self.assertEqual(request['audio_roles'], ['comparison', 'reference'])

    def test_speech_commands_example(self):
        import wave
        root = Path(__file__).resolve().parents[1] / 'finetune/ms_swift/examples'
        speakers = set()
        with tempfile.TemporaryDirectory() as tmp:
            for split in ('train', 'validation'):
                source = root / f'{split}.jsonl'
                dest = Path(tmp) / f'{split}.jsonl'
                prepare(source, dest, split)
                rows = [json.loads(line) for line in dest.read_text().splitlines()]
                self.assertEqual(len(rows), 3)
                expected = {'choice': ('down', [0, 1, 0]), 'noul': ('up', [0, 1]),
                            'score': ('go', [0, 1, 0])}
                for row in rows:
                    request = json.loads(row['chat_template_kwargs']['jev_request'])
                    word, target = expected.pop(request['task'])
                    self.assertEqual(row['target_probs'], target)
                    if request['task'] == 'choice':
                        self.assertEqual(list(request['criteria']), ['up', 'down', 'go'])
                    audio, = request['audio']
                    self.assertEqual(Path(audio).parent, root / word)
                    speaker = Path(audio).name.split('_nohash_')[0]
                    self.assertNotIn(speaker, speakers)
                    speakers.add(speaker)
                    with wave.open(audio) as clip:
                        self.assertEqual((clip.getnchannels(), clip.getsampwidth(), clip.getframerate()),
                                         (1, 2, 16000))
                        self.assertGreater(clip.getnframes(), 0)
                        self.assertEqual(len(clip.readframes(clip.getnframes())), 2 * clip.getnframes())
                self.assertFalse(expected)

    def test_split_guard_and_ordered_options(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp).resolve()
            (path / 'a.wav').write_bytes(b'RIFF')
            row = {'id': 'a', 'split': 'validation', 'request': {
                'audio': ['a.wav'], 'task': 'choice', 'question': 'Which?',
                'criteria': {'z': 'last', 'a': 'first'}}, 'target': 'a'}
            source = path / 'native.jsonl'
            source.write_text(json.dumps(row) + '\n')
            dest = path / 'swift.jsonl'
            with self.assertRaises(ValueError):
                prepare(source, dest, 'train')
            self.assertFalse(dest.exists())
            prepare(source, dest, 'validation')
            value = json.loads(dest.read_text())
            self.assertEqual(value['target_probs'], [0, 1])
            request = json.loads(value['chat_template_kwargs']['jev_request'])
            self.assertEqual(list(request['criteria']), ['z', 'a'])
            self.assertEqual(request['audio'], [str(path / 'a.wav')])
            self.assertNotIn('target', request)


@unittest.skipUnless(importlib.util.find_spec('swift'), 'requires the optional ms-swift training environment')
class SwiftLossTests(unittest.TestCase):
    def test_portable_export_uses_only_requested_heads_and_original_precision(self):
        import torch
        from safetensors.torch import save_file
        from types import SimpleNamespace
        from swift.callbacks import callbacks_map
        from finetune.ms_swift.plugin import export_heads
        from qwen_audio_jev.decision_head import read_descriptor, verified_tensors
        from qwen_audio_jev.hf_runner import digest_file

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / 'tiny'
            base.mkdir()
            heads = torch.nn.ModuleDict({'score': torch.nn.Linear(3, 2), 'noul': torch.nn.Linear(3, 1)})
            for name in ['config.json', 'tokenizer_config.json', 'tokenizer.json', 'mel_filters.npz']:
                (base / name).write_bytes(b'{}')
            save_file({'jev_decision_head.' + k: v.bfloat16() for k, v in heads.state_dict().items()},
                      base / 'model.safetensors')
            records = [dict(file=p.name, bytes=p.stat().st_size, sha256=digest_file(p)) for p in base.iterdir()]
            receipt = base / 'HF_EXPORT_COMPLETE.json'
            receipt.write_text(json.dumps(dict(status='PASS', format='huggingface_qwen_audio_jev_v1', files=records)))
            pin = digest_file(receipt)
            with torch.no_grad():
                heads.noul.weight.fill_(0.12345)
            out = root / 'heads'
            args = SimpleNamespace(output_dir=tmp)
            model = torch.nn.Module()
            model.model_dir = str(base)
            model.jev_decision_head = heads
            model.backbone = torch.nn.Linear(3, 3)
            callback = callbacks_map['jev_portable'](args, None)
            state = SimpleNamespace(is_world_process_zero=True)
            with self.assertRaisesRegex(ValueError, 'frozen'):
                callback.on_train_begin(args, state, None, model)
            model.backbone.requires_grad_(False)
            callback.on_train_begin(args, state, None, model)
            record = {'chat_template_kwargs': {'jev_request': json.dumps({'task': 'noul'})}}
            (root / 'train.jsonl').write_text(json.dumps(record) + '\n')
            callback.on_train_end(args, state, None, model)
            self.assertEqual([p.name for p in out.iterdir()], ['noul'])
            spec = read_descriptor(out / 'noul/decision-head.json')
            self.assertEqual(spec['base_receipt_sha256'], pin)
            tensors = verified_tensors(base, spec)
            for name, value in heads.noul.state_dict().items():
                self.assertTrue(torch.equal(tensors[name], value.bfloat16()))
                self.assertEqual(tensors[name].dtype, torch.bfloat16)
            with torch.no_grad():
                heads.score.bias.fill_(float('nan'))
            with self.assertRaises(ValueError):
                export_heads(heads, base, pin, {'noul', 'score'}, root / 'bad')
            self.assertFalse((root / 'bad').exists())
            with self.assertRaises(ValueError):
                export_heads(heads, base, 'f' * 64, {'noul'}, root / 'wrong')
            self.assertFalse((root / 'wrong').exists())

    def test_scoring_matches_native_supervision_and_gradients(self):
        import torch
        from types import SimpleNamespace
        from swift.loss import loss_map
        from swift.model.decision_head import ScoringOutput, pad_option_logits
        from finetune.ms_swift.prepare import target_distribution
        from qwen_audio_jev.training import supervised_loss

        cases = [
            ({'task': 'choice', 'criteria': {'z': '', 'a': '', 'm': ''}}, 'a', [0.5, -1., 2.]),
            ({'task': 'noul'}, 0.25, [1.5]),
            ({'task': 'score', 'criteria': ['low', 'medium', 'high', 'max']}, 1.25, [0., 1., 2., 3.]),
        ]
        values = [torch.tensor(row, requires_grad=True) for _, _, row in cases]
        expected = torch.stack([supervised_loss(v[None], req, target)
                                for v, (req, target, _) in zip(values, cases)]).mean()
        logits, mask = pad_option_logits([values[0], torch.cat([values[1].new_zeros(1), values[1]]), values[2]])
        labels = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(target_distribution(req, target), dtype=torch.float32) for req, target, _ in cases],
            batch_first=True)
        criterion = loss_map['scoring'](SimpleNamespace(gradient_accumulation_steps=1), None)
        actual = criterion(ScoringOutput(logits=logits, option_mask=mask), labels)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, values), torch.autograd.grad(expected, values))

    def test_audio_head_logits_match_native_inference(self):
        import torch
        from test_hf import NativeHFTests
        from finetune.ms_swift.plugin import decision_forward
        from qwen_audio_jev.hf import JevForAudioDecision
        model = JevForAudioDecision(NativeHFTests.config('tiny')).eval()
        inputs = NativeHFTests.inputs()
        inputs['fake_token_len'] = [2]
        requests = [{'task': 'choice', 'criteria': {'z': None, 'a': None, 'b': None}},
                    {'task': 'noul'}, {'task': 'score', 'criteria': ['low', 'high']}]
        with torch.inference_mode():
            native = model(**inputs)
            actual = decision_forward(model, [(request, inputs) for request in requests])
        torch.testing.assert_close(actual.logits[0], native.choice_logits.flatten()[:3])
        torch.testing.assert_close(actual.logits[1, 1:2], native.noul_logits.flatten())
        torch.testing.assert_close(actual.logits[2, :2], native.score_logits.flatten()[:2])
        self.assertTrue(torch.equal(actual.option_mask, torch.tensor([[1, 1, 1], [1, 1, 0], [1, 1, 0]])))
        self.assertNotIn('requests', dict(actual))
        self.assertEqual(actual.kinds.tolist(), [1, 0, 2])

    def test_real_swift_registry_and_masked_mixed_heads(self):
        import torch
        from types import SimpleNamespace
        from swift.loss import loss_map
        from accelerate.utils import convert_to_fp32
        from swift.model.decision_head import QUESTION_TYPES, ScoringOutput
        from finetune.ms_swift import plugin
        from qwen_audio_jev.training import calibration_loss
        trainer = SimpleNamespace(model=SimpleNamespace(training=False))
        criterion = loss_map['jev_rlcd'](SimpleNamespace(gradient_accumulation_steps=1), trainer)
        logits = torch.tensor([[0., 1., -float('inf')], [2., 1., 0.], [1., 2., 3.]], requires_grad=True)
        requests = [{'task': 'noul'}, {'task': 'score', 'criteria': ['low', 'mid', 'high']},
                    {'task': 'choice', 'criteria': {'c': '', 'b': '', 'a': ''}}]
        # Accelerate rebuilds the ModelOutput after mixed-precision forward.
        output = ScoringOutput(logits=logits.bfloat16(), option_mask=torch.isfinite(logits),
                               kinds=torch.tensor([QUESTION_TYPES[r['task']] for r in requests]))
        output = convert_to_fp32(output)
        self.assertEqual(output.logits.dtype, torch.float32)
        labels = torch.tensor([[0.75, 0.25, 0.], [0., 0.5, 0.5], [0., 0., 1.]])
        expected = torch.stack([
            calibration_loss(logits[:1, 1:2], requests[0], 0.25),
            calibration_loss(logits[1:2], requests[1], 1.5),
            calibration_loss(logits[2:3], requests[2], 'a'),
        ]).mean()
        self.assertTrue(torch.equal(criterion(output, labels), expected))
        trainer.current_gradient_accumulation_steps = 2
        self.assertTrue(torch.equal(criterion(output, labels) / 2, expected))
        trainer.model.training = True
        torch.manual_seed(7)
        result = criterion(output, labels)
        result.backward()
        self.assertTrue(torch.isfinite(result))
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(logits.grad[0, 2].item(), 0)
