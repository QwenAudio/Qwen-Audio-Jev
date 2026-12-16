#!/usr/bin/env python3
"""Minimal single-GPU SFT for Choice/Noul/Score, including aligned Tiny streams."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from qwen_audio_jev.data import load_examples
from qwen_audio_jev.training import decision_states, supervised_loss


def copy_checkpoint_assets(checkpoint, output):
    """Carry the tokenizer, frontend and optional Hub runtime modules into a full export."""
    for pattern in (
        "tokenizer*", "vocab*", "merges.txt", "added_tokens.json", "special_tokens_map.json",
        "mel_filters.npz", "preprocessor_config.json", "processor_config.json", "chat_template.jinja",
        "configuration_jev.py", "modeling_jev.py", "processing_jev.py", "tokenization_jev.py",
        "audio_jev.py", "streaming_jev.py", "feature_extraction_jev.py",
        "pipeline_jev.py", "modeling_jev_decision.py",
    ):
        for source in checkpoint.glob(pattern):
            if source.is_file():
                shutil.copy2(source,output / source.name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--trainable',choices=['heads','adaptor','all'],default='heads',
                   help='heads: decision heads; adaptor: heads+audio adaptor; all: full model')
    p.add_argument('--epochs',type=int,default=1)
    p.add_argument('--learning-rate',type=float,default=1e-4)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--seq-length',type=int,choices=[2048,4096,8192],default=8192)
    p.add_argument('--allow-eval-examples',action='store_true',help='Throwaway format smoke only; contaminates benchmark data')
    p.add_argument('--validate-only',action='store_true')
    args = p.parse_args()
    rows = load_examples(args.data,training=True,allow_eval_examples=args.allow_eval_examples)
    if args.epochs < 1 or not 0 < args.learning_rate < 1:
        p.error('epochs must be positive and learning-rate in (0,1)')
    if args.validate_only:
        print(json.dumps({'status':'TRAIN_DATA_VALID','records':len(rows),
                          'splits':sorted({r['split'] for r in rows})})); return
    if not args.checkpoint or not args.output:
        p.error('Training requires --checkpoint and --output')
    if args.output.exists() or args.checkpoint.resolve() in args.output.resolve().parents:
        raise ValueError('Use a new output directory outside the source checkpoint')
    from qwen_audio_jev.hf_runner import inspect_hf_checkpoint
    checkpoint = inspect_hf_checkpoint(args.checkpoint)
    import torch
    from qwen_audio_jev.hf import JevForAudioDecision
    from qwen_audio_jev.hf.processing_jev import JevProcessor
    from qwen_audio_jev.hf.streaming_jev import streaming_inputs
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Select exactly one GPU using CUDA_VISIBLE_DEVICES')
    if any(r['request'].get('streaming') for r in rows) and checkpoint['variant'] != 'qwen-audio-3.1-jev-tiny':
        raise ValueError('Streaming requires a matching streaming-trained Tiny checkpoint')
    random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    processor = JevProcessor.from_pretrained(args.checkpoint,max_length=args.seq_length)
    model = JevForAudioDecision.from_pretrained(args.checkpoint,dtype=torch.bfloat16,
                 device_map={'':'cuda:0'},local_files_only=True,attn_implementation='sdpa')
    active_heads = {r['request']['task'] for r in rows}
    selected = []
    for name,parameter in model.named_parameters():
        head = name.startswith('jev_decision_head.') and name.split('.')[1] in active_heads
        train = head or args.trainable == 'all' or args.trainable == 'adaptor' and name.startswith('audio_adaptor.')
        parameter.requires_grad_(train)
        if train:
            selected.append(parameter)
    # Keep frozen layers deterministic for the recommended head-only example.
    model.train(args.trainable != 'heads')
    optimizer = torch.optim.AdamW(selected,lr=args.learning_rate)
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.output/'training.jsonl').open('x',encoding='utf-8') as log:
        step = 0
        for epoch in range(args.epochs):
            order = list(rows); random.shuffle(order)
            for row in order:
                request = row['request']
                inputs = (streaming_inputs(processor,request,pad_final_chunk=request.get('pad_final_chunk',False))[0]
                          if request.get('streaming') else processor(request)).to('cuda:0')
                optimizer.zero_grad(set_to_none=True)
                if args.trainable == 'heads':
                    with torch.no_grad():
                        states = decision_states(model,inputs)
                else:
                    states = decision_states(model,inputs)
                head = getattr(model.jev_decision_head,request['task'])
                loss = supervised_loss(head(states),request,row['target'],row.get('supervision_mask'))
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite loss')
                loss.backward(); torch.nn.utils.clip_grad_norm_(selected,1.0); optimizer.step()
                step += 1
                record = {'step':step,'epoch':epoch+1,'id':row['id'],'loss':loss.item()}
                log.write(json.dumps(record)+'\n'); log.flush(); print(json.dumps(record),flush=True)
    model.eval().save_pretrained(args.output,max_shard_size='2GB',safe_serialization=True)
    copy_checkpoint_assets(args.checkpoint, args.output)
    torch.save(optimizer.state_dict(),args.output/'optimizer.pt')
    receipt = {'status':'COMPLETE','source_checkpoint':{key:value for key,value in checkpoint.items() if key!='path'},'trainable':args.trainable,
               'trainable_parameters':sum(p.numel() for p in selected),'records':len(rows),'steps':step,
               'seed':args.seed,'epochs':args.epochs,'learning_rate':args.learning_rate,
               'data_sha256':hashlib.sha256(args.data.read_bytes()).hexdigest(),
               'used_eval_examples':any(r['split'] != 'train' for r in rows),
               'scope':'single-GPU educational SFT; microbatch=1; not the production training recipe'}
    (args.output/'TRAINING_COMPLETE.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__ == '__main__':
    main()
