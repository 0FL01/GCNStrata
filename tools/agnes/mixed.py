"""A3: choose projection-local SQ4 upgrades from actual routed SQ3 damage.

Each upgrade takes one extra bit/weight; two down upgrades cost one gate/up.
Sole input to the optimizer: independent calibration rows (all logical visits).
The second panel is only scored after this model is frozen.
"""
import ctypes
import json
from pathlib import Path
import os
import numpy as np
import torch
import torch.nn.functional as F

import fit
from convert import Pack
from source import b3, array
from oracle import LM

A2='81d1aecd6b39ec997fc645d970b70eeda90620d707048c36e6b521c6caeaa6fb'
GATE='mlp.experts.gate_up_proj'
DOWN='mlp.experts.down_proj'


def budget(i):
    # Units of 204800 bytes. Bound each card separately, reserving 256+ MiB
    # for the driver. Triply visited logical banks share one physical upgrade.
    if i<13 or 32<=i<45: return 96
    if i<20: return 420
    if i<24: return 756
    if i>=45: return 408
    raise ValueError('not a physical layer')


def choose(loss,units):
    # Exact knapsack for two costs; rank separately, enumerate the split.
    if loss.shape!=(2,512) or not np.isfinite(loss).all() or np.any(loss<0):
        raise ValueError('invalid calibration')
    order=np.argsort(-loss,kind='stable')
    score=np.pad(np.take_along_axis(loss,order,axis=1).cumsum(axis=1),((0,0),(1,0)))
    n=max(range(max(0,(units-512+1)//2),min(512,units//2)+1),
          key=lambda g: score[0,g]+score[1,units-2*g])
    return np.sort(order[0,:n]),np.sort(order[1,:units-2*n])


def entries(base):
    data=np.memmap(base.with_suffix('.bin'),mode='r',dtype='u1')
    result={}
    for line in base.with_suffix('.idx').read_text().splitlines():
        key,b,r,n,off,size=line.split()
        off=int(off)
        result[key]=int(b),int(r),int(n),data[off:off+int(size)]
    return result


def extend(buf,rows,cols,ids,codes):
    # Replace the three existing planes, state and scales for hot experts.
    # Append a 512-entry index and *only* the missing fourth planes.
    cells=rows*cols//32
    count=len(ids)
    if count==0 or len(set(ids))!=count or ids.min()<0 or ids.max()>=512:
        raise ValueError('invalid upgrade IDs')
    out=np.empty(buf.size+4*512+4*count*cells,dtype='u1')
    out[:buf.size]=buf
    for p in range(3):
        out[4*p*512*cells:4*(p+1)*512*cells].reshape(512,-1)[ids]=codes[4*p*count*cells:4*(p+1)*count*cells].reshape(count,-1)
    out[12*512*cells:13*512*cells].reshape(512,-1)[ids]=codes[16*count*cells:17*count*cells].reshape(count,-1)
    out[13*512*cells:buf.size].reshape(512,-1)[ids]=codes[17*count*cells:].reshape(count,-1)
    slots=out[buf.size:buf.size+2048].view('<i4')
    slots.fill(-1)
    slots[ids]=np.arange(count)
    out[buf.size+2048:]=codes[12*count*cells:16*count*cells]
    return out


class Damage:
    def __init__(self,src):
        lib=ctypes.CDLL(str(Path(__file__).with_name('u3cpu.so')))
        self.expand=lib.expand
        self.expand.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
        self.expand.restype=None
        self.src=src
        self.work=[np.empty((1280,2560),'f'),np.empty((2560,640),'f')]
        self.loss=np.zeros((2,512))
        self.freq=np.zeros(512,dtype=int)
        self.energy=np.zeros(512)

    def linear(self,role,x,e):
        # Estimate damage with floating matmul after independent integer
        # reconstruction, including activation quantization in the same basis.
        key=(GATE,DOWN)[role]
        bits,r,n,data=self.src[key]
        rot,t,_,raw=self.src[key+'.transform']
        if bits!=3 or self.work[role].shape!=(r,n): raise ValueError('invalid A2')
        m=raw.view('f').reshape(t,n)[e if role else 0]
        z=fit.rotate(x.numpy()*m,rot)
        d=np.maximum(np.abs(z).max(1,keepdims=True)/127,1.e-30)
        a=np.rint(z/d).clip(-127,127)*d
        self.expand(data.ctypes.data,e,r,n,self.work[role].ctypes.data)
        return F.linear(torch.from_numpy(a),torch.from_numpy(self.work[role]))

    def __call__(self,e,x,mid,down,y,route):
        g,u=self.linear(0,x,e).chunk(2,-1)
        dg=F.linear(F.silu(g)*u-mid,down)
        dd=self.linear(1,mid,e)-y
        self.loss[0,e]+=float((dg*route).square().sum())
        self.loss[1,e]+=float((dd*route).square().sum())
        self.energy[e]+=float((y*route).square().sum())
        self.freq[e]+=len(x)


class Mixed:
    def __init__(self,base,dest,ts,control):
        if b3(base/'BLAKE3SUMS')!=A2: raise ValueError('wrong parent')
        self.base,self.dest,self.ts=base,dest,ts
        dest.mkdir(mode=0o700)
        self.lines={}
        self.stats=[]
        self.control=control
        self.waiting={}
        for line in (base/'BLAKE3SUMS').read_text().splitlines():
            pin,name=line.split('  ')
            if name.startswith('layer') or name=='recipe.json': continue
            os.link(base/name,dest/name)
            self.lines[name]=pin

    def start(self,k):
        if k not in self.waiting:
            self.waiting[k]=Damage(entries(self.base/f'layer{k:02d}'))
        return self.waiting[k]

    def finish(self,k):
        damage=self.waiting.pop(k)
        slots=choose(damage.loss,budget(k))
        pack=Pack(self.dest,f'layer{k:02d}')
        report=dict(layer=k,visits=3 if 20<=k<24 else 1,units=budget(k),
                    routed=int(damage.freq.sum()),energy=float(damage.energy.sum()))
        for key,(bits,r,n,data) in damage.src.items():
            if key not in (GATE,DOWN):
                pack.add(key,bits,r,n,data)
                continue
            j=int(key==DOWN)
            hot=slots[j]
            entry=dict(hot=hot.tolist(),routed=int(damage.freq[hot].sum()),
                       total_loss=float(damage.loss[j].sum()),selected_loss=float(damage.loss[j,hot].sum()))
            report[('gate_up','down')[j]]=entry
            if not len(hot):
                pack.add(key,bits,r,n,data)
                continue
            words=array(self.ts[LM+f'layers.{k}.'+key])
            rot,m,_,raw=damage.src[key+'.transform']
            scale=raw.view('f').reshape(m,n)
            # Keep A1's rotations, input balancing and activation rounding.
            codes,err,_=fit.fit(np.ascontiguousarray(words[hot]),scale[hot] if j else scale[0],rot,0.,bits=4)
            entry['sse']=err
            mixed=extend(data,r,n,hot,codes)
            pack.add(key,4,r,n,mixed)
            del codes,mixed
        pack.close()
        for path in (pack.path,pack.path.with_suffix('.idx')):
            path.chmod(0o444)
            self.lines[path.name]=b3(path)
        self.stats.append(report)
        with (self.control/'damage.jsonl').open('a') as f: print(json.dumps(report,allow_nan=False),file=f)

    def seal(self):
        if self.waiting or len(self.stats)!=48 or len(self.lines)!=110: raise ValueError('incomplete A3')
        recipe=json.loads((self.base/'recipe.json').read_text())
        recipe.update(format='Agnes-Mixed-v1',codec='SQ3/SQ4-G8-A1S1',parent=A2,
                      hot=[{k:v[k] for k in ('layer','gate_up','down','units')} for v in self.stats])
        dest=self.dest
        target=dest/'recipe.json'
        target.write_text(json.dumps(recipe,indent=2,sort_keys=True,allow_nan=False)+'\n')
        target.chmod(0o444)
        self.lines[target.name]=b3(target)
        if set(self.lines)!={p.name for p in dest.iterdir()}: raise ValueError('inventory')
        manifest=dest/'BLAKE3SUMS'
        manifest.write_text(''.join(f'{self.lines[k]}  {k}\n' for k in sorted(self.lines)))
        manifest.chmod(0o444)
        info=dict(parent=A2,manifest=b3(manifest),files=len(self.lines),bytes=sum(p.stat().st_size for p in dest.iterdir()))
        (self.control/'a3.json').write_text(json.dumps(info)+'\n')
        print(info,flush=True)
