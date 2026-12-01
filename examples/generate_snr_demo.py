#!/usr/bin/env python3
"""Generate five labelled rolling-SNR tutorial streams from clean PCM speech."""
import argparse
import json
from pathlib import Path
import wave

import numpy as np

from qwen_audio_jev.data import write_jsonl


def generate(source,output,*,split='demo'):
    with wave.open(str(source)) as audio:
        if (audio.getframerate(),audio.getnchannels(),audio.getsampwidth())!=(16000,1,2):
            raise ValueError('Source must be 16 kHz mono PCM16 WAV')
        clean=np.frombuffer(audio.readframes(audio.getnframes()),dtype='<i2').astype(np.float64)/32768
    clean=clean[:len(clean)//2560*2560]
    if len(clean)<20480 or np.mean(clean**2)<1e-10:
        raise ValueError('Need at least 1.28 seconds of non-silent clean speech')
    output.mkdir(parents=True,exist_ok=False)
    (output/'audio').mkdir()
    rows=[]
    for seed,snr in enumerate([-5,0,5,10,20]):
        noise=np.random.default_rng(seed).standard_normal(len(clean))
        noise*=np.sqrt(np.mean(clean**2)/(10**(snr/10)*np.mean(noise**2)))
        mixture=clean+noise
        mixture*=0.95/max(1,np.max(np.abs(mixture)))
        name=f'audio/snr-{seed}.wav'
        with wave.open(str(output/name),'wb') as audio:
            audio.setnchannels(1);audio.setsampwidth(2);audio.setframerate(16000)
            audio.writeframes(np.clip(np.rint(mixture*32767),-32768,32767).astype('<i2').tobytes())
        labels=[];mask=[]
        for end in range(2560,len(clean)+1,2560):
            signal_energy=np.mean(clean[max(0,end-20480):end]**2)
            noise_energy=np.mean(noise[max(0,end-20480):end]**2)
            if end<20480 or signal_energy<1e-10:
                labels.append(-100);mask.append(0);continue
            value=10*np.log10(signal_energy/noise_energy)
            labels.append(int(np.searchsorted([-10,-5,0,5,10,15,20,25,30],value,side='right')))
            mask.append(1)
        request=dict(task='score',question_id='streaming_snr',
            question='Score speech SNR over the past 1.28 seconds in ten levels 0 to 9.\nSNR boundaries in dB, from 0 to 9: -10, -5, 0, 5, 10, 15, 20, 25, 30.',
            criteria=[f'SNR level {i}.' for i in range(10)],audio=[name],streaming=True)
        rows.append(dict(id=f'generated-snr-{seed}',task_id='streaming_snr',split=split,
            request=request,target=labels,supervision_mask=mask,
            provenance=dict(source_file=source.name,generated_noise_seed=seed,nominal_snr_db=snr,
                label_source='Clean/noise energy over preceding 1.28 seconds; undefined windows masked',
                note='Generated tutorial data; preserve clean-source groups across real train/test splits')))
    write_jsonl(output/'samples.jsonl',rows)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('examples/audios/noul-reference.wav'))
    p.add_argument('--output',type=Path,required=True,help='New output directory')
    p.add_argument('--split',choices=['train','validation','test','demo'],default='demo')
    args=p.parse_args()
    rows=generate(args.source,args.output,split=args.split)
    print(json.dumps({'status':'GENERATED','records':len(rows),'output':str(args.output)}))


if __name__=='__main__':main()
