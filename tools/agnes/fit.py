"""Python interface to the CPU fitter and independent unpacking oracle."""
import ctypes as c
from pathlib import Path
import numpy as np
from source import fp32


def fit(w, transform, rotation, compensation=0., inspect=False):
    e,r,n = w.shape
    if (w.dtype != np.uint16 or not w.flags.c_contiguous or
        transform.shape not in ((n,), (e,n)) or not np.isfinite(transform).all() or
        (transform==0).any() or not 0 <= compensation <= 1):
        raise ValueError('bad U3 inputs')
    transform = np.ascontiguousarray(transform, np.float32)
    lib = c.CDLL(str(Path(__file__).with_name('u3cpu.so').resolve()))
    f = lib.agnes_fit
    f.restype = c.c_double
    ptr = c.c_void_p
    f.argtypes = [ptr,c.c_int,c.c_int,c.c_int,ptr,c.c_int,c.c_int,c.c_float,ptr,ptr]
    result = np.empty(w.size//32*13+2*e*r, dtype=np.uint8)
    recon = np.empty(w.shape, np.float32) if inspect else None
    err = f(w.ctypes.data,e,r,n,transform.ctypes.data,n if transform.ndim==2 else 0,
            rotation,compensation,result.ctypes.data,recon.ctypes.data if inspect else None)
    if not err>=0:
        raise ValueError('invalid geometry or non-finite rows')
    return result,err,recon


def unpack(buf, shape):
    count=int(np.prod(shape))//32
    a,b,c=buf[:12*count].reshape(3,count,4)
    q=np.stack([a>>5,a>>2,b>>5,b>>2,c>>5,c>>2,(a&3)|(c<<2),(b&3)|((c&2)<<1)],axis=1)
    q=((q&7)^4).astype(np.int16)-4
    state=(buf[12*count:13*count,None]>>np.array([0,2,4,6],np.uint8))&3
    state=state[:,:,None]
    p=(2*q.reshape(-1,4,8)+(state&1))<<(state>>1)
    return p.reshape(shape)*fp32(buf[13*count:].view('<u2')).reshape(*shape[:-1],1)


def rotate(x, h):
    x=np.array(x, dtype=np.float32,copy=True)
    s=1
    while s<h:
        pair=x.reshape(-1,2,s)
        z=pair[:,0].copy()
        pair[:,0]+=pair[:,1]
        pair[:,1]=z-pair[:,1]
        s*=2
    return x*np.float32(h**-.5)


def test():
    rng=np.random.default_rng(42)
    for n,h in [(640,128),(2560,512),(640,1)]:
        w=(rng.standard_normal((4,64,n),dtype=np.float32).view('<u4')>>16).astype('<u2')
        w[0,0]=0
        t=rng.choice([-1.,1.],size=n).astype(np.float32)
        codes,err,dq=fit(w,t,h,inspect=True)
        np.testing.assert_array_equal(unpack(codes,w.shape),dq)
        x=rotate(fp32(w)/t,h)
        sse=np.sum((dq-x)**2)
        np.testing.assert_allclose(sse,err,rtol=1.e-5)
        print(n,h,sse/np.sum(x*x))

if __name__=='__main__':
    test()
