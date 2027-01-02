"""CPU-only checks. Run python -B oracle_test.py (no checkpoint needed)."""
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
import torch.nn.functional as F

if __package__:
    from . import oracle as o
else:
    import oracle as o


class TestOracle(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_batch(self):
        rows = o.cases()
        self.assertEqual(len(set(tuple(s['ids']) for s in rows)), 8)
        self.assertEqual(sum(r['length'] for r in rows), 973)
        self.assertEqual(sum(r['length'] for r in rows if not r['positions']), 503)
        self.assertEqual(sum(len(r['positions']) for r in rows), 192)
        self.assertEqual({r['category'] for r in rows if r['positions']},
                         {'reasoning', 'coding', 'tools', 'agent'})
        self.assertEqual([o.canonical(i) for i in range(20, 33)], list(range(20, 24))*3+[32])

    def test_mapped_and_metrics(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path = root/'oracle.f32'
            path.write_bytes(b'01234567'+np.array([0x3f80, 0xc000], '<u2').tobytes())
            t = dict(path=path, start=8, size=4, shape=[1, 2], dtype='BF16')
            self.assertEqual(o.mapped(t).float().tolist(), [[1., -2.]])
            desc = dict(sequences=[dict(ids=[1, 2, 0], positions=[0, 1])], shape=[2, 3])
            (root/'oracle.json').write_text(json.dumps(desc))
            np.array([[0, 0, 1], [1, 0, 0]], '<f4').tofile(path)
            self.assertEqual(o.compare(root, path)['kl_ref_native'], 0.)
            other = root/'native.f32'
            np.array([[0, 1, 0], [1, 0, 0]], '<f4').tofile(other)
            result = o.compare(root, other)
            self.assertAlmostEqual(result['top1_agreement'], .5)
            self.assertAlmostEqual(result['delta_nll'], .5)
            self.assertAlmostEqual(result['kl_ref_native'], .5*(math.e-1)/(math.e+2))

    def test_ple(self):
        eos = o.EOS
        tokens = [3, 5, eos, 7, 9, 8]
        got = o.ngrams(torch.tensor([tokens]), [1, 3, 5], torch.full((16,), 2000003), torch.arange(16))
        prev = older = eos
        for i, t in enumerate(tokens):
            self.assertEqual(got[0, i, 0], t ^ (3*prev))
            self.assertEqual(got[0, i, 8], (t ^ (3*prev) ^ (5*older))+8)
            prev, older = (eos, eos) if t == eos else (t, prev)
        x = torch.randn(2, 13, 5)
        kernel = torch.randn(5, 1, 4)
        for d in (1, 3):
            ref = torch.zeros_like(x)
            for i in range(4):
                lag = (3-i)*d
                ref[:, lag:] += x[:, :13-lag] * kernel[:, 0, i]
            torch.testing.assert_close(o.conv(x, kernel, d), F.silu(ref))

    def test_yarn(self):
        x = torch.zeros(1, 1, 201, 256)
        x[..., :32] = 1
        x[..., 64:] = 5
        y = o.rotary(x)[0, 0, -1]
        for i in (0, 14, 18, 22, 31):
            angle = 200 * (1-.75*min(1, max(0, (i-14)/8))) / (1e7**(i/32))
            self.assertAlmostEqual(y[i].item(), math.cos(angle)*(1+.1*math.log(4)), places=6)
            self.assertAlmostEqual(y[i+32].item(), math.sin(angle)*(1+.1*math.log(4)), places=6)
        self.assertTrue((y[64:] == 5).all())

    def test_delta(self):
        q, k, v = torch.randn(3, 2, 9, 3, 4)
        decay, beta = torch.rand(2, 2, 9, 3)
        got = o.recurrent(q, k, v, decay, beta)
        state = torch.zeros(2, 3, 4, 4)
        for i in range(9):
            state *= decay[:, i, :, None, None]
            key = k[:, i, :, :, None]
            error = v[:, i] - (state*key).sum(-2)
            state += key * (error*beta[:, i, :, None]).unsqueeze(-2)
            torch.testing.assert_close(got[:, i], (state*q[:, i, :, :, None]).sum(-2))

    def test_expert_order(self):
        x = torch.randn(3, 8)
        ids = torch.tensor([[2, 0], [3, 2], [0, 3]])
        weights = torch.randn(3, 2).softmax(-1)
        gu, down = torch.randn(4, 10, 8).bfloat16(), torch.randn(4, 8, 5).bfloat16()
        y, a = o.experts(x, gu, down, ids, weights)
        ref = torch.zeros_like(x)
        for i, pair in enumerate(ids):
            for rank, e in enumerate(pair):
                g, u = (gu[e].float() @ x[i]).chunk(2)
                torch.testing.assert_close(a[2*i+rank], F.silu(g)*u)
                ref[i] += weights[i, rank] * (down[e].float() @ (F.silu(g)*u))
        torch.testing.assert_close(y, ref)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
