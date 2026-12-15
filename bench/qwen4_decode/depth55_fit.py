"""Depth55, development-only fixed recipe. No transfer labels in fitting."""
from pathlib import Path
import numpy as np, os, re, json
os.umask(0o077)
src=Path('capture/0qsa'); dst=Path('transfer/0qsa');dst.mkdir(parents=True,exist_ok=True)
assert not (dst/'final').exists()
obs=[tuple(map(int,m)) for m in re.findall(r'DEPTH55 layer=([0-9]+) mode=([0-9]+) seq=([0-9]+)',(src/'native.private.log').read_text())]
assert obs==[(l,1,i) for i in range(18) for l in range(4,39,2)],len(obs)
def load(l,ids):
 return np.stack([np.fromfile(src/f'control.1.{i}.{l}',dtype='<f4').reshape(512,8192) for i in ids])
def norm(x):
 z=x.reshape(-1,4,2048);return (z/np.sqrt(1e-6+(z*z).mean(2,keepdims=True))).reshape(-1,8192)/np.sqrt(np.float32(8192))
def lag(x):
 z=x.reshape(-1,512,8192);return np.pad(z[:,:-1],((0,0),(1,0),(0,0))).reshape(-1,8192)
for l in (10,22,34):
 x=load(l-2,range(14)); y=load(l,range(14))-x; t=load(l-2,range(14,18))
 trim=lambda a:a.reshape(-1,512,8192)[:,32:].reshape(-1,8192)
 Y=trim(y); avg=Y.mean(0); X=norm(x); Z=norm(t); p=trim(lag(X));q=lag(Z);X=trim(X)
 print('fit',l,X.shape,flush=True)
 def predict(K,U):
  # Center the features exactly in kernel space, using training means only.
  a=K.mean(0,dtype='d');b=a.mean();K=K.astype('d')-a[:,None]-a+b;U=U.astype('d')-U.mean(1,dtype='d')[:,None]-a+b
  K.flat[::len(K)+1]+=.15*K.trace()/len(K)
  return (avg+np.linalg.solve(K,U.T).T.astype('f')@(Y-avg)).reshape(t.shape)
 K=X@X.T;U=Z@X.T
 lin=predict(K,U)
 G=K+.25*(p@p.T);V=U+.25*(q@p.T)
 quad=predict(G+.6*G**2,V+.6*V**2)
 del X,Z,p,q,G,V,x,y,K,U,Y
 # Labels from disjoint sequences are only read now, to score the predictions.
 true=load(l,range(14,18));truth=true-t
 for m,v in enumerate((true,t,t+avg,t+lin,t+quad),2):
  assert v.dtype==np.float32 and np.isfinite(v).all()
  for i,r in enumerate(v,14):r.tofile(dst/f'control.{m}.{i}.{l}')
  e=np.linalg.norm(trim(true-v))/np.linalg.norm(trim(truth));print(l,m,round(float(e),6),flush=True)
