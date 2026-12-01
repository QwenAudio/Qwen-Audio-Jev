#!/usr/bin/env python3
"""Run a labelled manifest with one resident HF model; save ID-aligned predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from qwen_audio_jev.data import load_examples


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--seq-length', type=int, choices=[2048,4096,8192], default=8192)
    p.add_argument('--validate-only', action='store_true')
    args = p.parse_args()
    rows = load_examples(args.data)
    if args.validate_only:
        print(json.dumps({'status':'DATA_VALID', 'records':len(rows)})); return
    if not args.checkpoint or not args.output:
        p.error('Inference requires --checkpoint and --output')
    if args.output.exists() or args.output.with_suffix('.run.json').exists():
        raise ValueError('Choose a new output filename')
    from qwen_audio_jev.hf_runner import inspect_hf_checkpoint, atomic_json
    inspected = inspect_hf_checkpoint(args.checkpoint)
    if args.checkpoint.resolve() in args.output.resolve().parents:
        raise ValueError('Output must be outside the checkpoint')
    import torch
    import transformers
    import sys
    from qwen_audio_jev.hf import JevForAudioDecision
    from qwen_audio_jev.hf.processing_jev import JevProcessor
    from qwen_audio_jev.hf.streaming_jev import streaming_inputs, probabilities_for
    from qwen_audio_jev.protocol import bundle_for, response_for, stream_response_for
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Select exactly one GPU using CUDA_VISIBLE_DEVICES')
    processor = JevProcessor.from_pretrained(args.checkpoint, max_length=args.seq_length)
    model = JevForAudioDecision.from_pretrained(args.checkpoint, dtype=torch.bfloat16,
                  device_map={'':'cuda:0'}, local_files_only=True, attn_implementation='sdpa')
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
            output = model(**inputs.to('cuda:0'))
            probability = probabilities_for(output,request['task'],len(request['criteria']),streaming=streaming)
            bundle = bundle_for(request)
            response = stream_response_for(bundle,probability,samples) if streaming else response_for(bundle,probability)
            out.write(json.dumps({'id':row['id'],'response':response},ensure_ascii=False,allow_nan=False)+'\n')
            out.flush()
            print(f'{i+1}/{len(rows)} {row["id"]}', flush=True)
    atomic_json(args.output.with_suffix('.run.json'), {'status':'COMPLETE','records':len(rows),
        'data_sha256':hashlib.sha256(args.data.read_bytes()).hexdigest(),
        'checkpoint':{key:value for key,value in inspected.items() if key!='path'},
        'elapsed_seconds':time.monotonic()-started,'seq_length':args.seq_length,
        'torch':torch.__version__,'transformers':transformers.__version__,'python':sys.version})


if __name__ == '__main__':
    main()
