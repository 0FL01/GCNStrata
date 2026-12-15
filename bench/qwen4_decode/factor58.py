"""CPU arithmetic sensitivity, Swift L16. Not an engine or D quality estimate."""
import sys
import gguf
import numpy as np

weights = gguf.GGUFReader(sys.argv[1])
records = np.fromfile(sys.argv[2], dtype=[('ids','<i4',(2,8)),('xq','u1',(2,64,36))])
ids = records['ids'].reshape(-1,8)
xq = records['xq'].reshape(-1,64,36)
X = (xq[:,:,:2].copy().view('<f2').astype('f') * xq[:,:,4:].view('i1')).reshape(-1,2048)
assert X.shape == (512,2048) and np.isfinite(X).all() and (ids>=0).all() and (ids<256).all()
assert (np.diff(np.sort(ids, axis=1),axis=1)>0).all()
banks = [next(t for t in weights.tensors if t.name == f'blk.16.ffn_{role}_exps.weight') for role in ['gate','up','down']]
assert all(t.tensor_type==8 and t.data.shape[0]==256 for t in banks)

def a(x,limit=127,group=None):
    z=x.reshape(-1,group or x.shape[1]); d=np.abs(z).max(1,keepdims=True).clip(1e-20)/limit
    return (np.rint(z/d)*d).reshape(x.shape)

def w(x,limit,group):
    if limit==127:return a(x,limit,group)
    z=x.reshape(-1,group or x.shape[1]);d=np.abs(z).max(1,keepdims=True)*(.8/limit)
    for _ in range(4):
        q=np.rint(z/d.clip(1e-20)).clip(-limit,limit)
        d=(z*q).sum(1,keepdims=True)/(q*q).sum(1,keepdims=True).clip(1)
    return (np.rint(z/d.clip(1e-20)).clip(-limit,limit)*d).reshape(x.shape)

def silu(z):
    g,u=np.split(z,2,axis=1);return g/(1+np.exp(-g.clip(-80,80)))*u

def rms(x):return np.sqrt((x*x).mean(0)).clip(1e-12)

def project(x,weight,scheme,limit,group,exception):
    # Static column scaling from the bank only. No evaluation activations used to fit.
    c=rms(weight) if scheme=='rms' else np.ones(x.shape[1],dtype='f')
    z=weight/c;v=x*c
    pred=w(z,limit,group);vq=a(v,119 if limit==7 else 127,group)
    if exception:
        idx=np.argsort(rms(z-pred)*c)[-int(x.shape[1]*exception):]
        pred[:,idx]=z[:,idx];vq[:,idx]=v[:,idx]
    return vq@pred.T

sums={};count=0
for e in range(0,256,11):
    x=X[np.any(ids==e,axis=1)]
    if not len(x):continue
    count+=len(x)
    g,u,d=[gguf.quants.dequantize(t.data[e],t.tensor_type) for t in banks];gu=np.vstack((g,u))
    h=silu(x@gu.T);y=a(h,127,32)@d.T
    def record(name,z):
        sums.setdefault(name,np.zeros(2));sums[name]+=np.array([np.sum((z-y)**2,dtype='d'),np.sum(y*y,dtype='d')])
    for lim in (127,7):
        for scheme,group,exc in [('row',None,0),('rms',None,0),('rms',None,.04),('row',128,0),('row',32,0)]:
            args=(scheme,lim,group,exc)
            v=silu(project(x,gu,*args));z=project(v,d,*args)
            record(str(args),z)
        record(f'W{lim} weight only', a(silu(x@w(gu,lim,None).T),127,32)@w(d,lim,None).T)
        record(f'A{lim} activation only',a(silu(a(x,127 if lim==127 else 119)@gu.T),127 if lim==127 else 119)@d.T)
print('assignments',count)
for name,(p,q) in sums.items():
    assert np.isfinite(p) and q>0
    print(name,round(np.sqrt(p/q),7))
