"""Gather just the rows addressed by the independent oracle sequences.

Read directly in physical order without large sequential readahead, also
populating the file cache when preparing for an oracle run on rotational disk.
Compare the *lookup outputs* separately from global table reconstruction.
"""
import argparse
import json
from pathlib import Path
import os
import numpy as np
import source


def addresses(cases,mult,sizes,offsets):
    eos=248044
    result=[]
    for case in cases:
        a=b=eos
        for token in case['ids']:
            h=np.array([token,b,a],dtype=np.int64)*mult
            k=h[0]^h[1]
            result.append(np.concatenate([k%sizes[:8],(k^h[2])%sizes[8:]])+offsets)
            a,b=(eos if token==eos else b),token
    return np.stack(result)


def gather(root,out,cases=None):
    prefix='model.language_model.layers.1.ple.ple_embedding.'
    shards={}
    for i in [1,33]: shards.update(source.header(root/f'model-{i:05d}-of-00139.safetensors'))
    meta=[source.array(shards[prefix+k]).copy() for k in ('layer_multipliers','ngram_heads_vocab_sizes','ngram_heads_offsets')]
    if cases is None: cases=json.loads(Path(__file__).with_name('oracle_cases.json').read_text())
    idx=addresses(cases,*meta)
    ids=np.unique(idx)
    data=np.empty((len(ids),160),'<u2')
    paths=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
    for i in range(128):
        name=prefix+f'ngram_embedding.shard_{i}.weight'
        if name not in shards: shards.update(source.header(root/paths[name]))
        t=shards[name]
        with open(t['path'],'rb',buffering=0) as f:
            os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_RANDOM)
            for j in np.flatnonzero(ids//2500012==i):
                f.seek(int(t['start']+320*(ids[j]%2500012)))
                if f.readinto(data[j])!=320: raise ValueError('short PLE row')
    with out.open('xb') as f: np.savez(f,ids=ids,words=data,indices=idx)
    print('gathered',len(ids),'unique PLE rows')


def compare(pack,control):
    with np.load(control) as ref:
        ids=ref['ids']; x=source.fp32(ref['words'])
        z=np.memmap(pack,'i1',mode='r',offset=280,shape=(128*2500012,5,34))[ids]
        q=z[:,:,:32]*z[:,:,32:].view('<f2').astype(np.float32)
        err=np.square(x-q.reshape(x.shape)).sum()/np.square(x).sum()
        print(json.dumps({'unique_rows':len(ids),'relative_mse':float(err)}))
        if not err<.0002: raise ValueError('invalid PLE reconstruction')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('op',choices=['gather','compare'])
    ap.add_argument('input',type=Path); ap.add_argument('control',type=Path)
    a=ap.parse_args()
    (gather if a.op=='gather' else compare)(a.input,a.control)
