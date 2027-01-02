"""One layer-streamed CPU reference, calibration and conversion from Agnes BF16.

Input model files are never modified. PLE and the duplicate comparison may run
independently. Seal only after all three have completed.
"""
import argparse
import concurrent.futures
import json
from pathlib import Path
import os
import shutil
import time

import numpy as np
import torch
import torch.nn.functional as F

from fit import fit, rotate, test as test_codec
from oracle import Oracle, LM, canonical
from source import inventory, array, fp32, header, b3, verify_draft


def progress(*args):
    print(*args, flush=True)
    if os.getenv('STRATA_PROGRESS'):
        with open(os.environ['STRATA_PROGRESS'],'a') as f:
            print(*args,file=f)


def dense(words,name):
    if words.dtype != np.uint16:
        raise ValueError(f'not BF16: {name}')
    if words.ndim != 2:
        return 32,fp32(words)
    if name.endswith(('block_inject_weight.weight','mlp.gate.weight', 'shared_expert_gate.weight',
                      'in_proj_a.weight','in_proj_b.weight')):
        fp32(words)  # check finite
        return 16,words
    if words.shape[-1]%64:
        raise ValueError(name)
    data = np.empty(words.size//64*68, dtype='u1')
    codes=data[:words.size].view('i1').reshape(-1,64)
    scale=data[words.size:].view('<f4')
    src=words.reshape(-1,64)
    for i in range(0,len(src),65536):
        x=fp32(src[i:i+65536])
        d=np.abs(x).max(1)/127
        scale[i:i+len(d)]=d
        codes[i:i+len(d)]=np.rint(x/np.maximum(d[:,None],1e-30)).clip(-127,127).astype('i1')
    return 8,data


class Pack:
    def __init__(self,dest,name):
        self.path=dest/(name+'.bin')
        self.f=self.path.with_suffix('.partial').open('xb')
        self.entries=[]
        if self.path.exists():
            raise FileExistsError(self.path)

    def add(self,name,bits,rows,cols,data):
        self.f.write(bytes((-self.f.tell())%256))
        self.entries.append((name,bits,rows,cols,self.f.tell(),data.nbytes))
        self.f.write(memoryview(data))

    def matrices(self, tensors):
        for name,t in sorted(tensors.items()):
            if 'ple_embedding.' in name or 'experts.' in name or 'candidate_selector.' in name:
                continue
            w=array(t)
            bits,buf=dense(w,name)
            self.add(name,bits,w.shape[0] if w.ndim==2 else 1,w.shape[-1] if w.ndim==2 else w.size,buf)

    def close(self):
        self.f.flush()
        os.fsync(self.f.fileno())
        self.f.close()
        os.rename(self.f.name,self.path)
        self.path.with_suffix('.idx').write_text(''.join(' '.join(map(str,row))+'\n' for row in self.entries))


def balance(x):
    # Equalize high-RMS activation channels before the orthogonal mixing.
    # Fit against original-basis weighted error instead of weight MSE only.
    rms=np.sqrt(np.mean(np.square(x,dtype=np.float64),axis=0))
    return np.sqrt(np.median(rms)/np.maximum(rms,1.e-20)).clip(.25,4.).astype(np.float32)


def search(layer,words,x,down,routes,is_down):
    # Only IDs from calibration, not the held-out trajectories. Prefer frequent
    # experts; down sees its own actual SiLU products.
    counts=np.bincount(routes.ravel(),minlength=512)
    ids=np.argsort(-counts,kind='stable')[:12]
    sample=np.ascontiguousarray(words[ids])
    n=words.shape[-1]
    cal=down if is_down else x
    signs=np.random.default_rng(20270102+layer).choice([-1.,1.],size=n).astype(np.float32)
    inputs=[]
    for e in ids:
        rows=np.flatnonzero(routes.ravel()==e)
        inputs.append(cal[rows if is_down else rows//10])
    w=torch.from_numpy(fp32(sample))
    orig=[F.linear(torch.from_numpy(a),b) for a,b in zip(inputs,w)]
    energy=sum(float(y.square().sum()) for y in orig)
    best=None
    metrics={}
    for rot,condition in [(1,False),(128,False),(128,True)]+([] if is_down else [(512,False),(512,True)]):
        transform=signs*balance(cal) if condition else signs.copy()
        if rot==1: transform[:]=1
        _,_,dq=fit(sample,transform,rot,0.,True)
        # Score before and after restoring half / all of the projected RMS.
        rows=torch.from_numpy(dq)
        ratio=(w/torch.from_numpy(transform)).norm(dim=-1)/rows.norm(dim=-1).clamp_min(1.e-20)
        errors=np.zeros(3)
        for k,a in enumerate(inputs):
            z=rotate(a*transform,rot)
            scale=np.maximum(np.abs(z).max(1,keepdims=True)/127,1.e-30)
            z=np.rint(z/scale).clip(-127,127)*scale
            y=F.linear(torch.from_numpy(z),rows[k])
            for i,comp in enumerate([0.,.5,1.]):
                errors[i]+=float(((y*(1+comp*(ratio[k]-1)))-orig[k]).square().sum())
        if not energy>0 or not np.isfinite(errors).all():
            raise ValueError(f'bad calibration layer {layer}')
        key=f'H{rot}-balance{int(condition)}'
        metrics[key]=(errors/energy).tolist()
        for i,mse in enumerate(metrics[key]):
            if best is None or mse<best[0]: best=(mse,key,rot,i*.5,transform)
    mse,key,h,c,mul=best
    if is_down:
        mul=np.tile(mul,(512,1))
    report=dict(method=key,rotation=h,compensation=c,mse=mse,candidates=metrics,
                experts=ids.tolist(),routed=int(counts[ids].sum()))
    return h,mul,c,report


def convert_layer(i,ts,stats,dest):
    p=LM+f'layers.{i}.'
    tensors={k.removeprefix(p):v for k,v in ts.items() if k.startswith(p)}
    pack=Pack(dest,f'layer{i:02d}')
    pack.matrices(tensors)
    x,down,routes=[np.concatenate(v) for v in zip(*stats)]
    rec=dict(layer=i,visits=len(stats),calibration=len(x))
    for kind in ['gate_up','down']:
        key=f'mlp.experts.{kind}_proj'
        words=array(tensors[key])
        if words.dtype!=np.uint16 or words.shape != ((512,1280,2560) if kind=='gate_up' else (512,2560,640)):
            raise ValueError('bad bank')
        h,t,c,report=search(i,words,x,down,routes,kind=='down')
        start=time.monotonic()
        buf,err,_=fit(words,t,h,c)
        report.update(seconds=time.monotonic()-start,sse=err)
        rec[kind]=report
        pack.add(key,3,words.shape[1],words.shape[2],buf)
        pack.add(key+'.transform',h,t.size//words.shape[2],words.shape[2],t)
        del buf
        progress('packed',i,kind,report['method'],c,report['mse'],round(report['seconds'],2))
    pack.close()
    return rec


def stream(root,draft,dest,out):
    torch.set_num_threads(16)
    torch.set_num_interop_threads(1)
    test_codec()
    ts=inventory(root)
    out.mkdir(exist_ok=True)
    for name in ['config.json','chat_template.jinja','tokenizer.json','tokenizer_config.json','generation_config.json']:
        shutil.copyfile(root/name,dest/name)
    (out.parent/'draft.b3').write_text(verify_draft(draft))
    dt=header(draft/'model.safetensors')
    if len(dt)!=81: raise ValueError('unknown draft')
    pack=Pack(dest,'draft')
    pack.matrices(dt)
    pack.close()
    progress('draft',len(pack.entries))
    start=time.monotonic()
    reports=[]
    waiting={}
    files=sorted({t['path'] for t in ts.values() if 34<=int(t['path'].name[6:11])<=131})
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        sums={}
        hashes={}
        for i in range(56):
            k=canonical(i)
            layer=[t for name,t in ts.items() if name.startswith(LM+f'layers.{k}.') and 'ple_embedding.' not in name]
            last=max(files.index(t['path']) for t in layer)
            # Keep two following layers warm. Check each whole file once; HDD
            # seeks per routed expert would dominate the actual computation.
            for f in files[:last+5]:
                if f not in sums: sums[f]=pool.submit(b3,f)
            for f in files[:last+1]:
                if f.name not in hashes:
                    hashes[f.name]=sums[f].result()
                    progress('source',f.name,round(time.monotonic()-start,2))
            if i==0:
                oracle=Oracle(ts,out)
                emb=array(ts[LM+'embed_tokens.weight'])
                with (dest/'embed.bin').open('xb') as f:
                    for j in range(0,len(emb),4096):
                        fp32(emb[j:j+4096]); f.write(memoryview(emb[j:j+4096]))
            x,d=oracle.step(i)
            n=oracle.ncal
            waiting.setdefault(k,[]).append((x[:n].copy(),d[:n*10].copy(),oracle.routes[:n].copy()))
            progress('reference',i,round(time.monotonic()-start,2))
            if 20<=i<28: continue
            reports.append(convert_layer(k,ts,waiting.pop(k),dest))
            (out/'fit.json').write_text(json.dumps(reports,indent=2,allow_nan=False)+'\n')
            (out/'source.json').write_text(json.dumps(hashes,indent=2)+'\n')
        if len(reports)!=48 or len(hashes)!=98 or waiting:
            raise ValueError('incomplete conversion')
        oracle.finish()
    head=Pack(dest,'head')
    head.matrices({k:v for k,v in ts.items() if k=='lm_head.weight' or k.startswith(LM+'hyper_connection_mixer.')})
    head.close()
    progress('complete',len(reports),time.monotonic()-start)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ['root','draft','dest','out']: ap.add_argument(name,type=Path)
    stream(**vars(ap.parse_args()))
