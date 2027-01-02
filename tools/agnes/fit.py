"""Python interface to the CPU fitter and independent unpacking oracle."""
import ctypes as c
from pathlib import Path
import numpy as np
from source import fp32


def fit(w, transform, rotation, compensation=0., inspect=False, bits=3):
    e,r,n = w.shape
    if (bits not in (3,4) or w.dtype != np.uint16 or not w.flags.c_contiguous or
        transform.shape not in ((n,), (e,n)) or not np.isfinite(transform).all() or
        (transform==0).any() or not 0 <= compensation <= 1):
        raise ValueError('bad fitter inputs')
    bits=int(bits)
    transform = np.ascontiguousarray(transform, np.float32)
    lib = c.CDLL(str(Path(__file__).with_name('u3cpu.so').resolve()))
    f = lib.agnes_fit if bits==3 else lib.agnes_fit4
    f.restype = c.c_double
    ptr = c.c_void_p
    f.argtypes = [ptr,c.c_int,c.c_int,c.c_int,ptr,c.c_int,c.c_int,c.c_float,ptr,ptr]
    result = np.empty(w.size//32*(4*bits+1)+2*e*r, dtype=np.uint8)
    recon = np.empty(w.shape, np.float32) if inspect else None
    err = f(w.ctypes.data,e,r,n,transform.ctypes.data,n if transform.ndim==2 else 0,
            rotation,compensation,result.ctypes.data,recon.ctypes.data if inspect else None)
    if not err>=0:
        raise ValueError('invalid geometry or non-finite rows')
    return result,err,recon


def unpack(buf, shape, bits=3):
    count=int(np.prod(shape))//32
    if bits not in (3,4):
        raise ValueError('bad code width')
    bits=int(bits)
    end=4*bits*count
    planes=buf[:end].reshape(bits,count,4)
    if bits==4:
        words=planes.transpose(1,0,2)
        q=np.concatenate((words>>4,words&15),axis=2)
        q=(q^8).astype(np.int16)-8
    else:
        a,b,c=planes
        q=np.stack([a>>5,a>>2,b>>5,b>>2,c>>5,c>>2,(a&3)|(c<<2),(b&3)|((c&2)<<1)],axis=1)
        q=((q&7)^4).astype(np.int16)-4
    state=(buf[end:end+count,None]>>np.array([0,2,4,6],np.uint8))&3
    state=state[:,:,None]
    p=(2*q.reshape(-1,4,8)+(state&1))<<(state>>1)
    return p.reshape(shape)*fp32(buf[end+count:].view('<u2')).reshape(*shape[:-1],1)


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
        x=rotate(fp32(w)/t,h)
        for bits in (3,4):
            codes,err,dq=fit(w,t,h,inspect=True,bits=bits)
            assert codes.size==w.size//32*(4*bits+1)+2*w.shape[0]*w.shape[1]
            np.testing.assert_array_equal(unpack(codes,w.shape,bits),dq)
            sse=np.sum((dq-x)**2,dtype=np.float64)
            # Native SSE subtracts FP32 dot products of order ||x||².
            energy=np.sum(x*x,dtype=np.float64)
            np.testing.assert_allclose(sse/energy,err/energy,atol=2.e-7,rtol=0)
            print(n,h,f'U{bits}',sse/energy)
            if bits==3:
                np.testing.assert_array_equal(fit(w,t,h)[0],codes)
                baseline=sse
            else:
                assert sse<baseline*.35

    # Odd block count (unaligned scales), per-expert transform and RMS compensation.
    w=w[:3,:1,:32].copy()
    t=rng.uniform(.5,2,(3,32)).astype(np.float32)
    x=fp32(w)/t[:,None,:]
    for bits in (3,4):
        codes,err,dq=fit(w,t,1,1.,True,bits)
        np.testing.assert_array_equal(unpack(codes,w.shape,bits),dq)
        np.testing.assert_allclose(np.linalg.norm(dq,axis=-1),np.linalg.norm(x,axis=-1),rtol=.004)

if __name__=='__main__':
    test()
