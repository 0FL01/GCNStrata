"""Bits59 CPU score. Argument: run root. Projected Orca v3 head on the final
residual dump, every 7th row from 64, against the first unmodified process."""
import json,sys,re,numpy as np,gguf
from pathlib import Path
root=Path(sys.argv[1]);dirs=sorted((d for d in root.iterdir() if d.is_dir()),key=lambda d:int(re.match(r'\d+',d.name)[0]))
modes=[re.sub(r'^\d+','',d.name) for d in dirs];assert modes[0]==modes[-1]=='none',modes
maps={};receipts={}
for d,m in zip(dirs,modes):
 log=(d/'native.private.log').read_text()
 got=re.findall(r'BITS59_MAP who=(\w+) owner=(\d) n=2560 sum=(\w+) xor=(\w+)',log)
 rec=re.findall(r'BITS59 owner=(\d) mode=(\w+) (.*)',log)
 if m=='none':assert not got and not rec,(m,len(got),len(rec));continue
 p={o:(s,x) for w,o,s,x in got if w=='prefill'};v={o:(s,x) for w,o,s,x in got if w=='verify'}
 assert sorted(p)==sorted(v)==list('0123') and p==v,('binding',m,p,v)
 assert sorted(o for o,_,_ in rec)==list('0123') and all(k==m for _,k,_ in rec),('receipt',m,rec)
 receipts[m]=[dict(owner=int(o),**{a:float(b) for a,b in (t.split('=') for t in r.split())}) for o,_,r in rec]
 for x in receipts[m]:print(m,x,flush=True)
R={m:np.memmap(d/'final','u2','r').reshape(18,512,8192) for d,m in zip(dirs,modes) if m!='none' or d==dirs[0]}
last=np.memmap(dirs[-1]/'final','u2','r').reshape(18,512,8192)
repeat=bool(np.array_equal(R['none'],last));print('repeat control identical',repeat)
assert repeat
if 'g32' in R:
 ident=bool(np.array_equal(R['none'],R['g32']));print('g32 identity identical',ident);assert ident
try:
 cap=np.memmap('../depth55/capture/0qsa/final','u2','r').reshape(18,512,8192);cross=bool(np.array_equal(cap,R['none']))
except Exception as e:cross=repr(e)
print('matches depth55 capture ELF',cross)
p=Path('../swift-qwen4-35b-a3b/abliterated-orca-v3');pack=next(p.glob('pack-*/dense.bin'));f=gguf.GGUFReader(str(next(p.glob('*.gguf'))));wt=next(t for t in f.tensors if t.name=='output.weight');assert wt.tensor_type==8
W=gguf.quants.dequantize(wt.data,wt.tensor_type);assert W.shape==(248320,2048)
def bf(r):return (r.astype('u4')<<16).view('f')
down=bf(np.fromfile(pack,'u2',256*8192)).reshape(256,8192);norm=np.fromfile(pack,'f',8192,offset=4194304);up=bf(np.fromfile(pack,'u2',256*8192,offset=4227072)).reshape(8192,256)
def head(r):
 h=bf(r).reshape(-1,4,2048);x=(h/np.sqrt((h*h).mean(-1,keepdims=True)+1e-6)).reshape(-1,8192)*norm
 z=x@down.T/4;z=z/(1+np.exp(-z.clip(-80,80)));y=(x/(1+np.exp(-(z@up.T).clip(-80,80)))).reshape(-1,4,2048).mean(1)
 a=y.reshape(-1,64,32);d=abs(a).max(2,keepdims=True)/127;v=(np.rint(a/d.clip(1e-30))*d).reshape(-1,2048)
 logits=v@W.T;assert np.isfinite(logits).all();logits-=logits.max(1,keepdims=True);return logits-np.log(np.exp(logits).sum(1,keepdims=True))
rows=[];A=head(R['none'][:,64::7].reshape(-1,8192));P=np.exp(A);n=len(A)//18;H=-(P*A).sum(1)
print('positions',len(A),'baseline entropy',float(H.mean()))
for m in [m for m in modes[1:-1] if m!='none']:
 B=head(R[m][:,64::7].reshape(-1,8192));Q=np.exp(B);kl=(P*(A-B)).sum(1);tv=abs(P-Q).sum(1)*.5;flip=A.argmax(1)!=B.argmax(1)
 res=np.linalg.norm((bf(R[m][:,32:])-bf(R['none'][:,32:])).reshape(18,-1),axis=1)/np.linalg.norm(bf(R['none'][:,32:]).reshape(18,-1),axis=1)
 held=slice(14*n,18*n)
 row=dict(mode=m,positions=len(A),kl=float(kl.mean()),tv=float(tv.mean()),tv_p90=float(np.quantile(tv,.9)),flips=int(flip.sum()),
  held_kl=float(kl[held].mean()),held_tv=float(tv[held].mean()),held_flips=int(flip[held].sum()),held_positions=4*n,
  residual_rel_l2_median=float(np.median(res)),receipts=receipts.get(m))
 rows.append(row);print(m,{k:(round(v,5) if isinstance(v,float) else v) for k,v in row.items() if k!='receipts'},flush=True)
(root/'score.json').write_text(json.dumps(dict(entropy=float(H.mean()),repeat=repeat,cross_elf=cross,rows=rows),indent=2))
