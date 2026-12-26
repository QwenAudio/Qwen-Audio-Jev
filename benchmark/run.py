#!/usr/bin/env python3
"""Run a labelled manifest with one resident HF model; save ID-aligned predictions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from qwen_audio_jev.data import load_examples


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--decision-head', type=Path, help='Apply a local head descriptor to its exact HF base export')
    p.add_argument('--seq-length', type=int, choices=[2048,4096,8192], default=8192)
    p.add_argument('--gpus', type=int, choices=[0, 1], default=1,
                   help='Use 0 for Jev-Tiny on CPU (float32), or 1 for one GPU (bfloat16, default)')
    p.add_argument('--validate-only', action='store_true')
    args = p.parse_args(argv)
    rows = load_examples(args.data)
    if args.validate_only:
        print(json.dumps({'status':'DATA_VALID', 'records':len(rows)})); return
    if not args.checkpoint or not args.output:
        p.error('Inference requires --checkpoint and --output')
    if args.output.exists() or args.output.with_suffix('.run.json').exists():
        raise ValueError('Choose a new output filename')
    from qwen_audio_jev.decision_head import read_descriptor
    from qwen_audio_jev.hf_runner import inspect_hf_checkpoint, atomic_json
    inspected = inspect_hf_checkpoint(args.checkpoint)
    if args.checkpoint.resolve() in args.output.resolve().parents:
        raise ValueError('Output must be outside the checkpoint')
    if args.gpus == 0:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import torch
    import transformers
    from qwen_audio_jev.hf.inference import inference_device, load_inference_model
    from qwen_audio_jev.hf.processing_jev import JevProcessor
    from qwen_audio_jev.hf.streaming_jev import streaming_inputs, probabilities_for
    from qwen_audio_jev.protocol import bundle_for, response_for, stream_response_for
    device = inference_device(args.gpus, inspected['variant'])
    processor = JevProcessor.from_pretrained(args.checkpoint, max_length=args.seq_length)
    head = read_descriptor(args.decision_head) if args.decision_head else None
    model = load_inference_model(args.checkpoint, device, decision_head=head)
    if head is not None:
        inspected['decision_head'] = {key: value for key, value in head.items() if key != 'weights'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with args.output.open('x', encoding='utf-8') as out, torch.inference_mode():
        for i,row in enumerate(rows):
            request = row['request']; streaming = request.get('streaming', False)
            if streaming:
                if model.config.variant != 'tiny':
                    raise ValueError('Streaming requires a streaming-trained Tiny checkpoint')
                inputs,samples = streaming_inputs(processor,request,pad_final_chunk=request.get('pad_final_chunk',False))
            else:
                inputs = processor(request)
            output = model(**inputs.to(device))
            probability = probabilities_for(output,request['task'],len(request['criteria']),streaming=streaming)
            bundle = bundle_for(request)
            bundle['checkpoint'] = {'variant': inspected['variant']}
            response = stream_response_for(bundle,probability,samples) if streaming else response_for(bundle,probability)
            out.write(json.dumps({'id':row['id'],'response':response},ensure_ascii=False,allow_nan=False)+'\n')
            out.flush()
            print(f'{i+1}/{len(rows)} {row["id"]}', flush=True)
    atomic_json(args.output.with_suffix('.run.json'), {'status':'COMPLETE','records':len(rows),
        'data_sha256':hashlib.sha256(args.data.read_bytes()).hexdigest(),
        'checkpoint':{key:value for key,value in inspected.items() if key!='path'},
        'elapsed_seconds':time.monotonic()-started,'seq_length':args.seq_length,
        'device':device, 'dtype':str(model.dtype),
        'torch':torch.__version__,'transformers':transformers.__version__,'python':sys.version})


if __name__ == '__main__':
    main()
