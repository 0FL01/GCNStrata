"""CPU equivalence, plane placement, optimizer and train/test isolation."""
import unittest
import numpy as np
import torch
import fit
from mixed import Damage, choose, extend
from oracle import experts


class MixedTest(unittest.TestCase):
    def test_expand(self):
        # Random state bits + negative BF16 scales; all 512 distinct experts.
        rng=np.random.default_rng(92)
        n,rows=640,8
        cells=rows*n//32
        words=rng.integers(0,256,512*(13*cells+2*rows),dtype='u1')
        words[512*cells*13:].view('<u2')[:]=rng.choice([0x3e00,0x3f43,0xbb01,0x3b0a],512*rows)
        ref=fit.unpack(words,(512,rows,n))
        actual=np.empty_like(ref,dtype='f')
        d=Damage({})
        for i in range(512): d.expand(words.ctypes.data,i,rows,n,actual[i].ctypes.data)
        np.testing.assert_array_equal(actual,ref)
        ids=np.array([0,2,7,128,510,511])
        full=(rng.standard_normal((len(ids),rows,n),dtype='f').view('<u4')>>16).astype('<u2')
        codes,_,target=fit.fit(full,np.ones(n,'f'),128,0.,True,4)
        mixed=extend(words,rows,n,ids,codes)
        slots=mixed[len(words):len(words)+2048].view('<i4')
        for i in range(512):
            slot=slots[i]
            parts=list(mixed[:512*12*cells].reshape(3,512,-1)[:,i])
            if i in ids:
                self.assertEqual(ids[slot],i)
                parts.append(mixed[len(words)+2048:].reshape(len(ids),-1)[slot])
            else: self.assertEqual(slot,-1)
            parts.extend([mixed[512*12*cells:512*13*cells].reshape(512,-1)[i],
                          mixed[512*13*cells:len(words)].reshape(512,-1)[i]])
            got=fit.unpack(np.concatenate(parts),(rows,n),4 if slot>=0 else 3)
            np.testing.assert_array_equal(got,target[slot] if slot>=0 else ref[i])

    def test_knapsack(self):
        loss=np.ones((2,512))
        loss[0,:20]=3
        gu,d=choose(loss,55)
        self.assertEqual([len(gu),len(d)],[20,15])
        self.assertEqual([len(x) for x in choose(loss,756)],[122,512])

    def test_calibration_only(self):
        torch.manual_seed(23)
        x=torch.randn(11,8)
        x[5:]=17
        inp=torch.randn(4,8,8).bfloat16(),torch.randn(4,8,4).bfloat16()
        ids=torch.rand(11,4).topk(2).indices
        probs=torch.randn(11,2).softmax(-1)
        seen=[]
        def collect(e,rows,mid,w,y,route):
            self.assertTrue(bool((rows.abs()<17).all()))
            seen.extend([e]*len(rows))
        ref=experts(x,*inp,ids,probs)
        test=experts(x,*inp,ids,probs,collect,5)
        self.assertEqual(sorted(seen),sorted(ids[:5].flatten().tolist()))
        for a,b in zip(ref,test): self.assertTrue(torch.equal(a,b))

if __name__=='__main__': unittest.main()
