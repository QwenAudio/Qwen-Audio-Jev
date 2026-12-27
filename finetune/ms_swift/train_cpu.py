"""Run the Jev-Tiny offline CPU example with the ms-swift decision trainer."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from finetune.ms_swift.prepare import prepare


def main(argv=None):
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=Path, help='Local Jev-Tiny checkpoint')
    parser.add_argument('--output', required=True, type=Path, help='New directory for data and checkpoints')
    parser.add_argument('--train', type=Path, help='Native training manifest, paired with --validation')
    parser.add_argument('--validation', type=Path, help='Native validation manifest, paired with --train')
    parser.add_argument('--loss-type', choices=['scoring', 'jev_rlcd'], default='scoring',
                        help='Supervised cross-entropy (default) or RLCD calibration')
    parser.add_argument('--resume-from-checkpoint', type=Path, help='Step-one checkpoint from the same recipe')
    args = parser.parse_args(argv)
    if (args.train is None) != (args.validation is None):
        parser.error('Supply both --train and --validation or use the bundled recordings')
    if not (args.model / 'config.json').is_file():
        parser.error('--model must point to a local Jev-Tiny checkpoint with config.json')
    if args.resume_from_checkpoint and not (args.resume_from_checkpoint / 'trainer_state.json').is_file():
        parser.error('Resume from a trainer checkpoint with trainer_state.json')
    work = args.output.resolve()
    if work.exists():
        parser.error('Choose a new --output directory to preserve previous runs')
    work.mkdir(parents=True)
    for split, source in [('train', args.train), ('validation', args.validation)]:
        prepare(source or here / 'examples' / f'{split}.jsonl', work / f'{split}.jsonl', split)

    cmd = [
        sys.executable, '-m', 'swift.cli.main', 'sft',
        '--external_plugins', here / 'plugin.py',
        '--model', args.model.resolve(), '--model_type', 'qwen_audio_jev',
        '--task_type', 'decision', '--loss_type', args.loss_type,
        '--dataset', work / 'train.jsonl', '--val_dataset', work / 'validation.jsonl',
        '--tuner_type', 'full', '--freeze_parameters_ratio', '1',
        '--trainable_parameters', 'jev_decision_head.',
        '--use_cpu', 'true', '--device_map', 'cpu', '--torch_dtype', 'float32', '--attn_impl', 'sdpa',
        '--bf16', 'false', '--fp16', 'false', '--gradient_checkpointing', 'false',
        '--strict', 'true', '--max_length', '2048', '--lazy_tokenize', 'true',
        '--dataloader_num_workers', '0', '--dataset_num_proc', '1',
        '--per_device_train_batch_size', '3', '--per_device_eval_batch_size', '3',
        '--gradient_accumulation_steps', '1', '--seed', '42', '--num_train_epochs', '2',
        '--lr_scheduler_type', 'constant', '--learning_rate', '0.001', '--warmup_ratio', '0',
        '--logging_steps', '1', '--eval_strategy', 'epoch',
        '--save_strategy', 'epoch', '--report_to', 'none',
        '--add_version', 'false', '--output_dir', work,
    ]
    if args.resume_from_checkpoint:
        cmd.extend(['--resume_from_checkpoint', args.resume_from_checkpoint.resolve()])
    env = dict(os.environ, ACCELERATE_USE_CPU='true', USE_SWIFT_V5='0')
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        env.setdefault(name, '4')
    subprocess.run([str(value) for value in cmd], env=env, check=True)


if __name__ == '__main__':
    main()
