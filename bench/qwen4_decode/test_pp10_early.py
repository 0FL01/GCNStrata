import io
import struct
import unittest
from unittest.mock import patch

import numpy as np
import pp10_early as e


class EarlyTest(unittest.TestCase):
    def fixture(self):
        raw, live = io.BytesIO(), io.BytesIO()
        for p, x, z in [(20, [2, 3, 5], [3, 4, 6]), (22, [4], [7])]:
            t = len(x)
            raw.write(struct.pack('<4q', 1010203040, 0, p, t))
            raw.write(np.array(x, '<i4').tobytes())
            raw.write(np.array([2., .1][:t-1], '<f4').tobytes())
            raw.write(bytes(4*4*t*8192))
            raw.write(np.array(z, '<i4').tobytes())
            live.write(struct.pack('<3q7i', p, x[0], 8, *x[1:], *([6]*(8-t))))
        r = dict(tokens=[2, 3, 4, 7], n=20, diagnostics=dict(widths=dict(noninitial_counts=[1, 0, 1, 0, 0, 0, 0, 0])))
        raw.seek(0)
        live.seek(0)
        return raw, live, [r]

    def test_scoring(self):
        data = list(e.windows(*self.fixture()))
        self.assertEqual([(w[6], w[7]) for w in data], [(2, True), (1, False)])
        logits = np.eye(8)[[3, 4, 6, 7]]*3
        with patch.object(e, 'project', lambda x, w: x):
            r = e.evaluate(data, logits, None)
            self.assertEqual((r['native_top1'], r['joint'], r['eligible'], r['precision']), (4, 1, 1, 1))
            logits[0, 1] = 4
            r = e.evaluate(data, logits, None)
            self.assertEqual((r['joint'], r['margin_joint'], r['oracle_depth_rank'][0]), (0, 1, 1))
            self.assertEqual(r['predicted_depth_rank'], [0]*4)
        self.assertEqual(e.baseline(data)['joint'], 0)

    def test_reject_wrong_position_and_output(self):
        for key in ('n', 'tokens'):
            raw, live, rows = self.fixture()
            rows[0][key] = 21 if key == 'n' else [2, 3, 1, 7]
            with self.assertRaises(ValueError):
                list(e.windows(raw, live, rows))

    def test_full_bonus(self):
        x = tuple(range(8))
        scores = np.eye(9)[1:]
        _, d, g, bonus = e.decisions(x, np.ones(7), scores)
        self.assertEqual((d, g, bonus), (8, 8, 8))

    def test_cpu_math(self):
        rng = np.random.default_rng(42)
        a, b = [rng.normal(size=(n, 64)).astype('f4') for n in (12, 8)]
        np.testing.assert_allclose(e.gemm(a, b), a@b.T, atol=1e-5)
        np.testing.assert_allclose(e.probe(a, a, b), b)
        self.assertLess(np.linalg.norm(e.probe(a, 2*a, a)-2*a), np.linalg.norm(a))


if __name__ == '__main__':
    unittest.main()
