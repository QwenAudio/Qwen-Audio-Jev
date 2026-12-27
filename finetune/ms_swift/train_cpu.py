"""Run the Jev-Tiny offline example with the ms-swift decision trainer."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

if __name__ == '__main__':
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root / 'src'), str(root)]

from benchmark.check_splits import audio_keys
from finetune.ms_swift.prepare import convert, load_split
from qwen_audio_jev.data import write_jsonl


def check_overlap(train, validation):
    shared = {row['id'] for row in train}.intersection(row['id'] for row in validation)
    if shared:
        raise ValueError(f'Train and validation share ID {min(shared)!r}. Use distinct example IDs.')

    cache = {}

    def slots(rows):
        for row in rows:
            roles = row['request']['audio_roles']
            paired = any(role != 'reference' for role in roles)
            for role, key in zip(roles, audio_keys(row, cache)):
                yield key, row['id'], paired and role == 'reference'

    seen = {}
    for key, uid, reference in slots(train):
        # A recording also used as an input must never be exempted by a later reference.
        if key not in seen or not reference:
            seen[key] = (uid, reference)
    for key, uid, reference in slots(validation):
        if key in seen and not (reference and seen[key][1]):
            raise ValueError(f'Train record {seen[key][0]!r} and validation record {uid!r} share audio. '
                             'Keep each recording in one split. See finetune/check-splits.md.')


def main(argv=None):
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=Path, help='Local Jev-Tiny checkpoint')
    parser.add_argument('--output', required=True, type=Path, help='New directory for data and checkpoints')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu',
                        help='CPU (default) or one visible CUDA GPU with BF16 support')
    parser.add_argument('--train', type=Path, help='Native training manifest, paired with --validation')
    parser.add_argument('--validation', type=Path, help='Native validation manifest, paired with --train')
    parser.add_argument('--loss-type', choices=['scoring', 'jev_rlcd'], default='scoring',
                        help='Supervised cross-entropy (default) or RLCD calibration')
    parser.add_argument('--portable', action='store_true',
                        help='Save SDK inference heads only, without full checkpoints or optimizer state')
    parser.add_argument('--resume-from-checkpoint', type=Path, help='Step-one checkpoint from the same recipe')
    args = parser.parse_args(argv)
    if (args.train is None) != (args.validation is None):
        parser.error('Supply both --train and --validation or use the bundled recordings')
    if not (args.model / 'config.json').is_file():
        parser.error('--model must point to a local Jev-Tiny checkpoint with config.json')
    if args.portable:
        if args.resume_from_checkpoint:
            parser.error('--portable cannot resume from a trainer checkpoint')
        if not (args.model / 'HF_EXPORT_COMPLETE.json').is_file():
            parser.error('--portable requires the original Tiny export with HF_EXPORT_COMPLETE.json')
    if args.resume_from_checkpoint and not (args.resume_from_checkpoint / 'trainer_state.json').is_file():
        parser.error('Resume from a trainer checkpoint with trainer_state.json')
    work = args.output.resolve()
    if work.exists():
        parser.error('Choose a new --output directory to preserve previous runs')
    cuda = args.device == 'cuda'
    if cuda:
        for name in ('NPROC_PER_NODE', 'NNODES', 'WORLD_SIZE'):
            if os.environ.get(name, '1') != '1':
                parser.error(f'--device cuda runs one process. Unset {name} for this command.')
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            parser.error('Expose exactly one CUDA GPU with CUDA_VISIBLE_DEVICES for --device cuda')
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            parser.error('--device cuda requires native BF16 support')

    try:
        train = load_split(args.train or here / 'examples/train.jsonl', 'train')
        validation = load_split(args.validation or here / 'examples/validation.jsonl', 'validation')
        check_overlap(train, validation)
        if args.portable:
            from qwen_audio_jev.hf_runner import inspect_hf_checkpoint, verify_export_receipt
            inspect_hf_checkpoint(args.model, variant='tiny')
            if not verify_export_receipt(args.model):
                raise ValueError('Missing HF_EXPORT_COMPLETE.json for --portable')
    except (OSError, ValueError, EOFError, OverflowError) as exc:
        parser.error(str(exc))

    work.mkdir(parents=True)
    write_jsonl(work / 'train.jsonl', convert(train))
    write_jsonl(work / 'validation.jsonl', convert(validation))

    cmd = [
        sys.executable, '-m', 'swift.cli.main', 'sft',
        '--external_plugins', here / 'plugin.py',
        '--model', args.model.resolve(), '--model_type', 'qwen_audio_jev',
        '--task_type', 'decision', '--loss_type', args.loss_type,
        '--dataset', work / 'train.jsonl', '--val_dataset', work / 'validation.jsonl',
        '--tuner_type', 'full', '--freeze_parameters_ratio', '1',
        '--trainable_parameters', 'jev_decision_head.',
        '--use_cpu', 'false' if cuda else 'true', '--device_map', 'cuda:0' if cuda else 'cpu',
        # Keep FP32 master weights for small updates to the heads under BF16 autocast.
        '--torch_dtype', 'float32', '--attn_impl', 'sdpa',
        '--bf16', 'true' if cuda else 'false', '--fp16', 'false', '--gradient_checkpointing', 'false',
        '--strict', 'true', '--max_length', '2048', '--lazy_tokenize', 'true',
        '--dataloader_num_workers', '0', '--dataset_num_proc', '1',
        '--per_device_train_batch_size', '3', '--per_device_eval_batch_size', '3',
        '--gradient_accumulation_steps', '1', '--seed', '42', '--num_train_epochs', '2',
        '--lr_scheduler_type', 'constant', '--learning_rate', '0.001', '--warmup_ratio', '0',
        '--logging_steps', '1', '--eval_strategy', 'epoch',
        '--save_strategy', 'no' if args.portable else 'epoch', '--report_to', 'none',
        '--add_version', 'false', '--output_dir', work,
    ]
    if args.portable:
        cmd.extend(['--callbacks', 'jev_portable'])
    if args.resume_from_checkpoint:
        cmd.extend(['--resume_from_checkpoint', args.resume_from_checkpoint.resolve()])
    env = dict(os.environ, ACCELERATE_USE_CPU='false' if cuda else 'true', USE_SWIFT_V5='0')
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        env.setdefault(name, '4')
    subprocess.run([str(value) for value in cmd], env=env, check=True)
    if args.portable:
        for task in sorted({row['request']['task'] for row in train}):
            path = work / 'heads' / task / 'decision-head.json'
            if not path.is_file():
                raise RuntimeError(f'Missing portable {task} head after training')
            print(f'{task}: {path}')


if __name__ == '__main__':
    main()
