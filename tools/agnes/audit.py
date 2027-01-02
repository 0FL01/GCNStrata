"""Audit the two-cost A3 layout and quantify expert exposure from calibration.

Does not issue file identities, replace the guard's lease verification or
scan the complete banks. Each expert's first and last cells are probed.
"""
import argparse
import json
from pathlib import Path
import numpy as np


def layers(path):
    out={}
    for line in path.read_text().splitlines():
        name,*params=line.split()
        out[name]=list(map(int,params))
    return out


def verify(base,dest,d):
    name=f'layer{d["layer"]:02d}'
    old,new=[layers(root/(name+'.idx')) for root in (base,dest)]
    a,b=[np.memmap(root/(name+'.bin'),dtype='u1',mode='r') for root in (base,dest)]
    assert new.keys()==old.keys()
    count=maps=0
    for k in old:
        _,r,n,start,span=old[k]
        bits,rows,cols,off,size=new[k]
        assert (r,n)==(rows,cols)
        if k not in ('mlp.experts.gate_up_proj','mlp.experts.down_proj'):
            assert span==size and bits==old[k][0]
            continue
        hot=d['gate_up' if 'gate_up' in k else 'down']['hot']
        cells=r*n//32
        assert span==512*(13*cells+2*r)
        assert size==span+2048*bool(hot)+len(hot)*cells*4
        assert bits==(4 if hot else 3)
        reserved=np.full(512,-1,'<i4')
        if hot:
            assert sorted(set(hot))==hot
            reserved[hot]=np.arange(len(hot))
            np.testing.assert_array_equal(b[off+span:off+span+2048].view('<i4'),reserved)
            count+=len(hot)*(1 if n==640 else 2)
            maps+=1
        cold=np.flatnonzero(reserved<0)
        # The SQ3 plane strides stay fixed, independent of how many upgrades
        # are selected. Probe all experts across all three planes, states and
        # BF16 scales, not a byte prefix of the first plane.
        p=0
        for stride in [4*cells]*3+[cells,2*r]:
            offset=cold[:,None]*stride+np.array([0,1,stride-2,stride-1])[None,:]+p
            np.testing.assert_array_equal(a[start+offset],b[off+offset])
            p+=stride*512
        assert p==span
        scales=b[off+512*13*cells:off+span].view('<u2')
        assert np.all((scales&0x7f80)!=0x7f80)
    assert count==d['units'] and len(b)-len(a)==count*204800+maps*2048
    assert d['routed']==36410*d['visits']
    return len(b)-len(a)


def audit(base,dest,receipt,partial=False):
    data=[json.loads(line) for line in receipt.read_text().splitlines()]
    if not partial:
        assert sorted(r['layer'] for r in data)==[*range(24),*range(32,56)]
    extra=[0]*4
    for d in data:
        i=d['layer']
        extra[(i>=13)+(i>=32)+(i>=45)]+=verify(base,dest,d)
    result=dict(packs=len(data),logical=sum(s['visits'] for s in data),added_bytes=extra)
    for k in ('gate_up','down'):
        result[k]=dict(upgraded=sum(len(s[k]['hot']) for s in data),
                       projection_share=sum(len(s[k]['hot']) for s in data)/(512*len(data)),
                       routed_share=sum(s[k]['routed'] for s in data)/sum(s['routed'] for s in data),
                       loss_share=sum(s[k]['selected_loss'] for s in data)/sum(s[k]['total_loss'] for s in data))
    return result

if __name__=='__main__':
    if not __debug__: raise RuntimeError('checks required')
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('base','dest','receipt'): p.add_argument(name,type=Path)
    p.add_argument('--partial',action='store_true')
    print(json.dumps(audit(**vars(p.parse_args())),indent=2,allow_nan=False))
