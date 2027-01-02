"""Bind a completed, proven physical A1 conversion for admission by the guard."""
import argparse
import collections
import ctypes
import fcntl
import select
import signal
import struct
import numpy as np
import json
from pathlib import Path
import re
import os
import time
from source import b3, DRAFT_B3, DRAFT_ID


def require(ok, message):
    if not ok:
        raise ValueError(message)


def measure(pack):
    report=collections.Counter()
    end=0
    data=np.memmap(pack.with_suffix('.bin'),mode='r',dtype='u1')
    for row in pack.read_text().splitlines():
        name,bits,rows,cols,offset,size=row.split()
        bits,rows,cols,offset,size=map(int,(bits,rows,cols,offset,size))
        require(offset==((end+255)&~255) and 0<size<=len(data)-offset,'layout mismatch')
        end=offset+size
        report['padding']+=offset-report['total']
        report['total']=end
        if name.endswith('.transform'):
            require(bits in (1,128,512) and size==4*rows*cols and cols%bits==0,'bad rotation')
            transform=data[offset:end].view('<f4')
            require(np.isfinite(transform).all() and (transform!=0).all(),'nonfinite transform')
            report['conditioning']+=size
        elif bits==3:
            count=rows*cols*512//32
            require(size==13*count+2*rows*512,'bad Shifter size')
            states=data[offset+12*count:offset+13*count]
            # Count all group states without materializing the expanded weights.
            hist=np.bincount(states,minlength=256)
            for i,n in enumerate(hist):
                for shift in range(0,8,2): report[f'state{(i>>shift)&3}']+=int(n)
            scales=data[offset+13*count:end].view('<u2')
            require(((scales&0x7f80)!=0x7f80).all(),'nonfinite U3 scales')
            report['u3_scales']+=scales.nbytes
            report['u3_codes']+=13*count
        elif bits==8:
            require(size==rows*cols*68//64,'bad G64 size')
            scales=data[offset+rows*cols:end].view('<f4')
            require(np.isfinite(scales).all() and (scales>=0).all(),'invalid G64 scales')
            report['q8']+=size
        else:
            require(bits in (16,32) and size==bits//8*rows*cols,'bad plain size')
            report[f'plain{bits}']+=size
    require(end==len(data),'trailing bytes')
    return dict(report)


class Pins:
    """Publish on complete packs only; overlap CPU verification with later fits.

    This is not a cache: every pin remains under a read lease in this process
    until publication. A lost lease aborts, never reuses a stored receipt.
    """
    def __init__(self):
        self.open={}
        self.previous=signal.signal(signal.SIGIO,lambda *_:None)

    def __enter__(self): return self

    def __exit__(self,*exc):
        for f,_ in self.open.values(): f.close()
        signal.signal(signal.SIGIO,self.previous)

    def add(self,path):
        require(path.resolve()==path and path.is_file(),'nonregular input')
        f=path.open('rb')
        try:
            fcntl.fcntl(f,fcntl.F_SETLEASE,fcntl.F_RDLCK)
            self.open[path]=(f,b3(path))
        except BaseException:
            f.close();raise

    def get(self,path):
        if path not in self.open: self.add(path)
        f,pin=self.open[path]
        require(os.path.samestat(path.stat(),os.fstat(f.fileno())) and
                fcntl.fcntl(f,fcntl.F_GETLEASE)==fcntl.F_RDLCK,'changed output')
        return pin


def packs(path,names,pins,evidence,stream):
    pending={k+'.idx' for k in names}
    fd=-1
    if stream:
        libc=ctypes.CDLL(None,use_errno=True)
        fd=libc.inotify_init1(os.O_CLOEXEC)
        if fd<0 or libc.inotify_add_watch(fd,os.fsencode(path),8|128)<0:
            raise OSError(ctypes.get_errno(),'inotify')
    try:
        def process(idx):
            if idx not in pending: return
            item=path/idx
            pins.add(item)
            pins.add(item.with_suffix('.bin'))
            stats=measure(item)
            print(json.dumps(dict(pack=item.stem,**stats)),file=receipt,flush=True)
            pending.remove(idx)
        with (evidence/'storage.jsonl').open('x') as receipt:
            for name in sorted(p.name for p in path.glob('*.idx')): process(name)
            if not stream: require(not pending,'missing packs')
            while pending:
                if not select.select([fd],[],[],1500)[0]: raise TimeoutError('no new packs')
                events=os.read(fd,65536)
                i=0
                while i<len(events):
                    _,mask,_,length=struct.unpack_from('=iIII',events,i);i+=16
                    if mask&0x4000: raise ValueError('inotify overflow')
                    process(os.fsdecode(events[i:i+length].rstrip(b'\0')));i+=length
    finally:
        if fd>=0: os.close(fd)


def wait_for(item):
    if item.exists(): return
    libc=ctypes.CDLL(None,use_errno=True)
    fd=libc.inotify_init1(os.O_CLOEXEC)
    if fd<0: raise OSError(ctypes.get_errno(),'inotify')
    try:
        if libc.inotify_add_watch(fd,os.fsencode(item.parent),8|128)<0:
            raise OSError(ctypes.get_errno(),'inotify')
        while not item.exists():
            if not select.select([fd],[],[],1500)[0]: raise TimeoutError('missing producer')
            os.read(fd,65536)
    finally: os.close(fd)


def seal(path,evidence,pins,stream=False):
    physical=set(range(56))-set(range(24,32))
    required={'ple.json','ple.bin','embed.bin','chat_template.jinja','tokenizer_config.json','tokenizer.json',
              'config.json','generation_config.json'}
    names=['head','draft',*(f'layer{i:02}' for i in sorted(physical))]
    for name in names: required.update({name+'.bin',name+'.idx'})
    t=time.monotonic()
    packs(path,names,pins,evidence,stream)
    if stream:
        wait_for(evidence/'aliases.json'); wait_for(path/'ple.json')
    require({p.name for p in path.iterdir()}==required,'incomplete conversion or extraneous files')
    for name in required:
        f=path/name
        require(f.resolve()==f and f.is_file(),f'not a regular input: {name}')
    ple=json.loads((path/'ple.json').read_text())
    aliases=json.loads((evidence/'aliases.json').read_text())
    fit=json.loads((evidence/'reference/fit.json').read_text())
    source=json.loads((evidence/'reference/source.json').read_text())
    source.update(aliases['source']); source.update(ple['source'])
    require(set(source)=={f'model-{i:05d}-of-00139.safetensors' for i in range(1,140)},'missing source identity')
    require(aliases['aliases']=={str(i):20+i%4 for i in range(24,32)},'unproven repeated weights')
    require(len(fit)==48 and {f['layer'] for f in fit}==physical and
            all(f['visits']==(3 if 20<=f['layer']<24 else 1) for f in fit),'incomplete calibration')
    require(0<ple['relative_mse']<.0002 and re.fullmatch('[a-f0-9]{64}',ple['blake3']),'invalid PLE')
    draft_pins=(evidence/'draft.b3').read_text().splitlines()
    require(draft_pins==[f'{pin}  {name}' for name,pin in DRAFT_B3.items()],'draft source mismatch')
    draft=dict(revision=DRAFT_ID,source=draft_pins)
    recipe=dict(format='Agnes-U3-v1',codec='SQ3-G8-A1S1',layout='wave64-planes',
                draft=draft,aliases=aliases['aliases'],source_blake3=source,
                layers=[dict(layer=r['layer'],passes=r['visits'],
                        **{k:{f:r[k][f] for f in ('method','compensation')} for k in ('gate_up','down')})
                        for r in sorted(fit,key=lambda r:r['layer'])])
    with (path/'recipe.json').open('x') as out:
        json.dump(recipe,out,indent=2,sort_keys=True)
    with (path/'BLAKE3SUMS').open('x') as out:
        for name in sorted(required|{'recipe.json'}):
            target=path/name
            target.chmod(0o444)
            # Bind the original PLE producer's digest, not a second scan or
            # a stat-based verification. Guard re-verifies under read leases.
            pin=ple['blake3'] if name=='ple.bin' else pins.get(target)
            print(pin+'  '+name,file=out,flush=True)
            if os.environ.get('STRATA_PROGRESS'):
                with open(os.environ['STRATA_PROGRESS'],'a') as p: print('pinned',name,file=p)
        os.fsync(out.fileno())
    (path/'BLAKE3SUMS').chmod(0o444)
    print(json.dumps(dict(manifest=b3(path/'BLAKE3SUMS'),files=len(required)+1,
                          bytes=sum(f.stat().st_size for f in path.iterdir()),seconds=time.monotonic()-t)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('path',type=Path); p.add_argument('evidence',type=Path)
    p.add_argument('--stream',action='store_true',help='admit new layer files on close_write during conversion')
    a=p.parse_args()
    with Pins() as pins: seal(a.path.resolve(),a.evidence,pins,a.stream)
