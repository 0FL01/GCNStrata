"""Independent SQ4 spot-check on real upgraded rows, not a held-out score.

Read at most 4 upgraded experts and 64 rows per projection in each physical
bank as it arrives, while the original is likely still cached. Exclude PLE.
"""
import argparse
import ctypes
import json
import mmap
from pathlib import Path
import os
import select
import numpy as np
import audit
import fit
import source


def sample(src,base,dest,i,kind):
    name=f'layer{i:02}'
    key=f'mlp.experts.{kind}_proj'
    left,right=[audit.layers(root/(name+'.idx')) for root in (base,dest)]
    bits,r,n,start,length=right[key]
    if bits==3: return None
    a,b=[np.memmap(root/(name+'.bin'),dtype='u1',mode='r') for root in (base,dest)]
    c=n//32
    size=512*r*(c*13+2)
    slots=b[start+size:start+size+2048].view('<i4')
    hot=np.flatnonzero(slots>=0)
    rng=np.random.default_rng(i*2+(kind=='down'))
    experts=np.sort(rng.choice(hot,min(4,len(hot)),replace=False))
    orig=source.array(src[f'model.language_model.layers.{i}.'+key])
    orig._mmap.madvise(mmap.MADV_RANDOM)
    rotation,m,_,off,length=right[key+'.transform']
    mul=b[off:off+length].view('<f4').reshape(m,n)
    values=[]
    for e in experts:
        idx=np.r_[np.arange(32),np.arange(r//2,r//2+32)]
        rows=e*r+idx
        weights=source.fp32(orig[e,idx])
        target=fit.rotate(weights/mul[e if m>1 else 0],rotation)
        energy=float(np.square(target,dtype='f8').sum())
        if not energy>0: raise ValueError('zero energy')
        point=[]
        for depth,buf,pos in [(3,a,left[key][3]),(4,b,start)]:
            v=buf[pos:pos+size]
            parts=[v[:12*512*r*c].reshape(3,512*r,4*c)[:,rows].ravel()]
            if depth==4:
                ext=buf[pos+size+2048:pos+size+2048+len(hot)*r*c*4]
                parts.append(ext.reshape(-1,r,4*c)[slots[e],idx].ravel())
            parts.extend([v[12*512*r*c:13*512*r*c].reshape(-1,c)[rows].ravel(),
                          v[13*512*r*c:].reshape(-1,2)[rows].ravel()])
            z=fit.unpack(np.concatenate(parts),(len(idx),n),depth)
            point.append(float(np.square(z-target,dtype='f8').sum())/energy)
        values.append([int(e),*point])
    return dict(layer=i,projection=kind,rows=64,len=n,sq3_sq4=values)


def main(a):
    ts=source.inventory(a.source)
    fd=-1
    if a.stream:
        libc=ctypes.CDLL(None,use_errno=True)
        fd=libc.inotify_init1(os.O_CLOEXEC)
        if fd<0 or libc.inotify_add_watch(fd,os.fsencode(a.receipt),8)<0:
            raise OSError(ctypes.get_errno(),'watch damage receipt')
    try:
        with a.receipt.open() as f:
            seen=set()
            while len(seen)<48:
                line=f.readline()
                if not line:
                    if fd<0 or not select.select([fd],[],[],800)[0]: raise TimeoutError('missing bank')
                    os.read(fd,65536)
                    continue
                i=json.loads(line)['layer']
                if i in seen: raise ValueError('duplicate layer')
                seen.add(i)
                for k in ('gate_up','down'):
                    result=sample(ts,a.base,a.dest,i,k)
                    if result: print(json.dumps(result,allow_nan=False),flush=True)
    finally:
        if fd>=0: os.close(fd)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','base','dest','receipt'): p.add_argument(name,type=Path)
    p.add_argument('--stream',action='store_true')
    main(p.parse_args())
