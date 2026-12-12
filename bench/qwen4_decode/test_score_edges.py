import io
import struct
import unittest

import numpy as np
import score_edges as s


class EdgeTest(unittest.TestCase):
    def setUp(self):
        n = 12
        self.ids = np.broadcast_to(np.arange(16), (n, 7, 16))
        self.edges = np.zeros((n, 7, 16, 16))
        self.edges[:, 0, :, 0] = 2.
        self.edges[:, 0, :, 1] = 1.9
        self.edges[:, 1, 1, 1] = 10.
        self.features = self.ids, np.zeros_like(self.ids), self.edges

    def test_backward(self):
        native, _ = s.decode(self.ids, self.edges, 1, 'local')
        self.assertTrue((native == 0).all())  # strict first-index tie
        for mode in ('max', 'mass'):
            for k in (2, 7):
                alt, _ = s.decode(self.ids, self.edges, k, mode)
                self.assertTrue((alt[:, :2] == 1).all())
        # Per-predecessor constants must not perturb normalized Viterbi.
        shifted = self.edges.copy()
        shifted[:, 1, 0] += 1000
        self.assertTrue((s.decode(self.ids, shifted, 7, 'max')[0][:, 0] == 1).all())
        self.assertTrue((s.decode(self.ids, shifted, 7, 'mass')[0][:, 0] == 0).all())

    def test_evaluate(self):
        train = [0, 1]*6+[0]
        frozen = s.fit(self.features, train)
        costs = dict(target_ms={t: 5+t for t in range(1, 9)}, ask_ms=2.)
        row = dict(tg_ms=110, clean_counts=[12]+[0]*7, clean_mean_ms=[6]*8, ask_ms=2,
                   anchors=[dict(width=1)]*12, tokens=[0]*13)
        nominees = s.nominate(self.features, train, frozen, s.prices(costs))
        self.assertTrue(all(k in frozen for k in nominees.values()))
        report = s.evaluate(self.features, row, frozen, costs)
        self.assertEqual(report['methods']['native']['mean_prefix7'], 7)
        self.assertEqual(report['actual']['ms'], 110)
        self.assertEqual(report['methods']['native']['fixed'][8]['widths'][-1], 2)
        self.assertEqual(len(frozen), 9)
        # No information from the remaining request is required for scheduling.
        for spec in frozen.values():
            short = s.select(tuple(x[:1] for x in self.features), spec, s.prices(costs))
            full = s.select(self.features, spec, s.prices(costs))
            for a, b in zip(short, full):
                np.testing.assert_array_equal(a[0], b[0])

    def test_key_and_walk(self):
        a = dict(p=10, anchor=1, proposal=[0]*7, unary=[0.]*112, top_ids=list(range(16))*7, width=8)
        r = dict(anchors=[a], tokens=[1, 0], n=10, generated=2)
        obs = dict(diagnostics=dict(widths=dict(noninitial_counts=[0]*7+[1], verify_commit_mean_ms=[10]*8)))
        def read(p, edge):
            n = struct.pack('<q', 1)
            raw = n+s.c.ROW.pack(10, 1, 8, *a['proposal'], *a['top_ids'], *a['unary'])
            e = n+s.EDGE.pack(p, 1, *edge[0, 0], *edge[1:].flatten())
            live = s.c.LIVE.pack(10, 1, 8, *a['proposal'])
            return s.read_request(io.BytesIO(raw), io.BytesIO(e), io.BytesIO(live), r, obs)
        read(10, self.edges[0])
        with self.assertRaises(ValueError):
            read(11, self.edges[0])
        self.edges[0, 0, 0, 2] = 3.
        with self.assertRaises(ValueError):
            read(10, self.edges[0])


if __name__ == '__main__':
    unittest.main()
