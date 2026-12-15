#!/usr/bin/env python3
"""Run public task examples through the repository inference CLI."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

EXAMPLES = Path(__file__).resolve().parent
CATALOG = EXAMPLES/'tasks/catalog.json'


def main(argv=None):
    catalog=json.loads(CATALOG.read_text(encoding='utf-8'))
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list',action='store_true',help='List tasks and audio availability')
    parser.add_argument('--download-demo-audio',action='store_true',help='Show publisher-only audio setup instructions')
    parser.add_argument('--task',choices=list(catalog['tasks']))
    parser.add_argument('--sample',type=int,choices=range(1,6),default=1)
    parser.add_argument('--print-request',action='store_true',help='Print resolved inputs without loading a model')
    parser.add_argument('--audio',nargs='+',help='Override with one or two local audio files')
    parser.add_argument('--question')
    parser.add_argument('--criteria',help='Override candidates or ordered levels as JSON')
    parser.add_argument('--score-values',help='Override numerical Score mapping as JSON')
    parser.add_argument('--gpus', type=int, choices=[0, 1], help='0 for HF Tiny on CPU, 1 for a single GPU')
    parser.add_argument('--backend', choices=['hf', 'vllm'], help='Inference backend (default: hf)')
    parser.add_argument('--vllm-precision', choices=['reference', 'native'], help='vLLM arithmetic mode')
    parser.add_argument('--gpu-memory-utilization', type=float, help='vLLM engine memory fraction (0 < value <= 1)')
    parser.add_argument('--checkpoint',type=Path,help='HF checkpoint; otherwise use JEV_CHECKPOINT')
    parser.add_argument('--variant',choices=['qwen-audio-3.1-jev','qwen-audio-3.1-jev-tiny','base','tiny'])
    parser.add_argument('--seq-length',type=int,choices=[2048,4096,8192])
    parser.add_argument('--output',type=Path,help='New output file')
    parser.add_argument('--validate-only',action='store_true',help='Validate request and local files without weights/GPU')
    args=parser.parse_args(argv)
    try:
        if args.list:
            for name,entry in catalog['tasks'].items():
                status='publisher audio setup' if entry['audio_availability']=='publisher_download_required' else 'five bundled examples'
                print(f"{name:24} {entry['request']['task']:6} {status:24} {entry['title']}")
        if args.download_demo_audio:
            print('Public task clips are bundled. Intelligibility requires publisher audio:')
            print('python examples/import_publisher_audio.py --task intelligibility --source-dir data/tmhint')
        if not args.task:
            if args.list or args.download_demo_audio:return 0
            parser.error('choose --task or --list')
        sample_file=EXAMPLES/catalog['tasks'][args.task]['samples']
        rows=[json.loads(line) for line in sample_file.read_text(encoding='utf-8').splitlines() if line.strip()]
        request=dict(rows[args.sample-1]['request'])
        request['audio']=[str((sample_file.parent/path).resolve()) for path in request['audio']]
        if args.audio:request['audio']=[str(Path(path).expanduser().resolve()) for path in args.audio]
        if args.question is not None:request['question']=args.question
        from qwen_audio_jev.data import unique_json_object
        for field in ('criteria', 'score_values'):
            raw = getattr(args, field)
            if raw is not None:
                request[field] = json.loads(raw, object_pairs_hook=unique_json_object)
        missing=any(not Path(path).is_file() for path in request['audio'])
        if args.print_request:
            if missing:
                print('Audio setup is required before validation/inference; see the task README.',file=sys.stderr)
            else:
                from qwen_audio_jev.protocol import normalize_request
                request=normalize_request(request)
            print(json.dumps(request,ensure_ascii=False,indent=2));return 0
        if missing:
            raise ValueError('Audio is missing. Follow the task README publisher import steps, or supply --audio.')
        from qwen_audio_jev.cli import main as cli_main
        with tempfile.TemporaryDirectory(prefix='jev-task-demo-') as temporary:
            path=Path(temporary)/'request.json'
            path.write_text(json.dumps(request,ensure_ascii=False),encoding='utf-8')
            command=['--input',str(path)]
            for field in ['checkpoint', 'variant', 'seq_length', 'output', 'backend', 'gpus',
                          'vllm_precision', 'gpu_memory_utilization']:
                value=getattr(args,field)
                if value is not None:command.extend(['--'+field.replace('_','-'),str(value)])
            if request.get('streaming') and args.variant is None:command.extend(['--variant','tiny'])
            if args.validate_only:command.append('--validate-only')
            return cli_main(command)
    except (OSError,ValueError) as error:
        print(f'{type(error).__name__}: {error}',file=sys.stderr);return 2


if __name__ == '__main__':
    sys.path.insert(0, str(EXAMPLES.parent / 'src'))
    raise SystemExit(main())
