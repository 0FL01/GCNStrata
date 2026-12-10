import copy
from fractions import Fraction as F
import unittest
import micro_trace as m


def fixture(jitter=1000):
    data = {}
    host0 = 10**12
    for gpu in range(4):
        origin = 10**9 + gpu*10**7
        tick = lambda t: origin + t//40
        cal = []
        for side in (0,1):
            for i in range(32):
                t = (side*100+i)*1000000
                cal.append(dict(side=side,ordinal=i+1,before=host0+t-jitter,
                                tick=tick(t),after=host0+t+jitter))
        samples = []
        def phase(g,p,t):
            samples.append(dict(begin=tick(t),end=tick(t),pos=2048,group=g,kind=0,
                                variant=p,block=0,n_in=0,n_out=0,cols=8,rows=0,window=3))
        phase(-1,0,49000000)
        for g in range(4):
            t = 50000000 + g*1000000
            for p,delta in enumerate((0,10000,20000,900000,950000),1):
                phase(g,p,t+delta)
            samples.append(dict(begin=tick(t+30000),end=tick(t+800000),pos=2048,
                                group=g,kind=1,variant=0,block=16,n_in=2048,n_out=4096,
                                cols=2,rows=4,window=3))
        phase(-1,6,55000000)
        data[gpu] = dict(meta=[dict(version=1,nominal_khz=25000,resolution_ns=1,
                                   capacity=65536,stride=16,focus=3,windows=20,
                                   count=len(samples),dropped=0)],cal=cal,sample=samples)
    return data


class TraceReader(unittest.TestCase):
    def test_exact_affine_mapping_and_four_card_interior(self):
        d = fixture()
        out = m.analyze(d)
        self.assertTrue(out['four_gpu_overlap_proven'])
        self.assertGreater(out['conservative_compute_overlap_ms_at_least']['4'],3.0)
        self.assertLess(out['conservative_compute_overlap_ms_at_least']['4'],3.08)
        clock = m.Clock(d[0]['cal'],25000,1)
        lo,hi = clock.bounds(10**9+1250000)
        self.assertLessEqual(lo,10**12+50000000)
        self.assertGreaterEqual(hi,10**12+50000000)
        self.assertEqual(clock.duration(1,25001),[float(25000*a/1000000) for a in clock.rate])

    def test_envelopes_do_not_substitute_for_compute(self):
        d = fixture(jitter=20000)
        for card in d.values():
            for s in card['sample']:
                if s['kind'] == 1:
                    s['end'] = s['begin']+1
        out = m.analyze(d)
        self.assertFalse(out['four_gpu_overlap_proven'])
        self.assertEqual(out['conservative_compute_overlap_ms_at_least']['1'],0)
        self.assertGreater(out['cards']['0']['groups'][0]['compute_envelope_ms_bounds'][0],0.8)

    def test_rate_drift_and_extrapolation_fail(self):
        d = fixture()
        clock = m.Clock(d[0]['cal'],25000,1)
        for tick in (clock.lo_tick-1,clock.hi_tick+1):
            with self.assertRaisesRegex(ValueError,'extrapolation'):
                clock.bounds(tick)
        d[0]['cal'][-1]['tick'] += 1000000
        with self.assertRaises(ValueError):
            m.analyze(d)
        with self.assertRaises(ValueError):
            m.Clock(fixture()[0]['cal'],100000,1)

    def test_missing_dropped_wrong_window_and_zero_compute_fail(self):
        mutations = [lambda d:d[0]['meta'][0].update(dropped=1),
                     lambda d:d[0]['sample'].pop(),
                     lambda d:d[0]['sample'][0].update(pos=999),
                     lambda d:d[0]['sample'][5].update(end=d[0]['sample'][5]['begin']-1),
                     lambda d:d[0]['cal'][0].update(side=1)]
        for mutate in mutations:
            d = fixture(); mutate(d)
            with self.assertRaises(ValueError):m.analyze(d)
        d = fixture()
        for s in d[0]['sample']:
            if s['kind'] == 1:s['end'] = s['begin']
        with self.assertRaisesRegex(ValueError,'zero-duration'):m.analyze(d)

    def test_unions_count_distinct_devices_only(self):
        spans = m.merge([[1,10],[2,9],[5,11],[11,12]])
        self.assertEqual(spans,[[1,12]])
        self.assertEqual(m.overlap([spans,[[6,7]],[],[]]),{1:11,2:1,3:0,4:0})

    def test_protocol_roundtrip_and_error_refusal(self):
        lines = ['unrelated native stderr']
        for gpu,card in fixture().items():
            for kind,values in card.items():
                for row in values:
                    lines.append('Q4TRACE '+kind+' gpu='+str(gpu)+' '+
                                 ' '.join(f'{k}={v}' for k,v in row.items()))
        self.assertTrue(m.analyze(m.parse('\n'.join(lines)))['four_gpu_overlap_proven'])
        for bad in ('Q4TRACE error gpu=0 message=failed','Q4TRACE meta gpu=8 version=1',
                    'Q4TRACE meta gpu=0 version=1 version=1'):
            with self.assertRaises(ValueError):m.parse('\n'.join(lines+[bad]))

    def test_single_probe_requires_explicit_scope(self):
        lines = []
        for kind,values in fixture()[0].items():
            for row in values:
                lines.append('Q4TRACE '+kind+' gpu=0 '+' '.join(f'{k}={v}' for k,v in row.items()))
        raw = '\n'.join(lines)
        with self.assertRaises(ValueError):m.parse(raw)
        self.assertEqual(set(m.parse(raw,[0])),{0})


if __name__ == '__main__':
    unittest.main()
