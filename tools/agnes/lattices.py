"""Independent row distortion control, not a held-out logit evaluation.

Match raw and rotated BF16 force grids with the same least-squares search.
Sampling and transform are independent of routing and held-out text.
"""
import argparse
import json
from pathlib import Path
import mmap
import numpy as np
import source
from fit import rotate


# name, signed base bits, group, unsigned append bits, shift bits
FORMATS = [('plain3',3,8,0,0), ('SHI3',3,8,2,0), ('A',3,8,1,1), ('A16',3,16,2,2),
           ('Bgu',2,4,2,2), ('Bdown',3,4,1,2), ('Cgu',3,16,1,1), ('Cdown',3,8,2,2),
           ('U4',4,8,1,1)]


def relative(x,b,g,m,s):
    n=len(x); low=-(1<<(b-1))
    y=x.reshape(n,-1,g)
    power=np.sum(x*x,axis=1,dtype='f8')
    rms=np.sqrt(power/x.shape[1]).astype('f4')
    best=power.copy()
    # The largest exponent is 2**s-1, not s. Scale per source RMS.
    extent=1<<((b-1)+m+(1<<s)-1)
    for r in np.geomspace(1.7,7.0,12):
        d=np.maximum(rms*(float(r)/extent),1e-20)[:,None,None]
        v=y/d
        cost=np.full(y.shape[:2],np.inf,dtype='f4')
        code=np.zeros_like(y)
        for state in range(1<<(m+s)):
            shift=1<<(state>>m); gain=(1<<m)*shift; add=(state%(1<<m))*shift
            q=np.rint((v-add)/gain).clip(low,-1-low)
            p=q*gain+add
            c=np.sum((p-v)**2,axis=-1)
            np.copyto(code,p,where=(c<cost)[:,:,None])
            np.minimum(cost,c,out=cost)
        dot=np.sum(code*y,axis=(1,2),dtype='f8')
        norm=np.sum(code*code,axis=(1,2),dtype='f8')
        np.minimum(best,power-dot*dot/np.maximum(norm,1.),out=best)
    return float(best.sum()/power.sum())


def main(root,layers):
    weights=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
    for i in layers:
        samples={}
        for part in ('gate_up','down'):
            name=f'model.language_model.layers.{i}.mlp.experts.{part}_proj'
            tensor=source.header(root/weights[name])[name]
            a=source.array(tensor); a._mmap.madvise(mmap.MADV_RANDOM)
            for label,offset in ([('gate',0),('up',640)] if part=='gate_up' else [('down',0)]):
                rows=[a[e,offset+208:offset+224] for e in (19,187,372,499)]
                samples[label]=source.fp32(np.concatenate(rows))
        for label,x in samples.items():
            h=128 if label=='down' else 512
            signs=np.random.default_rng(20270102+i).choice([-1.,1.],size=x.shape[-1]).astype('f4')
            for rot in [1,h]:
                data=rotate(x*signs,rot) if rot>1 else x
                errors={name:relative(data,*args) for name,*args in FORMATS}
                print(json.dumps(dict(layer=i,part=label,rotation=rot,rows=len(x),mse=errors),allow_nan=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('layers',nargs='+',type=int)
    a=p.parse_args();main(a.root,a.layers)
