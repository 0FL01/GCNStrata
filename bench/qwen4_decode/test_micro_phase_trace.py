"""Synthetic V7 MICRO4 pipelines. No GPU or performance assertions."""
import json
import unittest
import adaptive_phase_trace as a
from test_adaptive_phase_trace import fixture, emit


def micro_fixture():
    data,requests = fixture(6)
    widths = [2,3,4,6,8]
    for i,r in enumerate(requests):
        r.update(corpus_index=i,reused=i,generated=12,noninitial_counts=[0,1,1,1,0,1,0,1])
    for gpu,d in data.items():
        d['sample'],d['ids'],d['route'] = [],[],[]
        for w in d['width']:
            w.update(seen=2 if w['T'] in [1,*widths] else 0,
                     eligible=int(w['T'] in [1,*widths]),sampled=int(w['T'] in widths))
        for j,t in enumerate(widths):
            tick = 10000000 + j*1000000 + gpu*31000
            for row,n,l,p in a.sequence(gpu,t,True):
                tick += 100
                key = dict(window=j+8,pos=4919+j,row=row,n=n,T=t,layer=l)
                d['sample'].append(dict(key,tick=tick,phase=p))
                if p == 22:
                    d['sample'].extend([dict(key,tick=tick-150,phase=50),dict(key,tick=tick+450,phase=51)])
                if p == 21:
                    d['ids'].append(dict(key,**{f'i{k}':k if k<n*8 else -1 for k in range(24)}))
                    d['route'].append(dict(key,**{f'{c}{k}':n*2 for k in range(4) for c in 'cd'}))
        d['sample'].sort(key=lambda s:s['tick'])
        d['meta'][0].update(version=7,warm_only=1,capacity=65536,limit=20,windows=12,count=len(d['sample']))
        d['complete'][0].update(count=len(d['sample']))
    return data,requests


class MicroPhase(unittest.TestCase):
    def test_capacity(self):
        for gpu in range(4):
            self.assertLessEqual(20*sum(len(a.sequence(gpu,t,True))+20*len(a.groups(t))
                                        for t in a.V7_WIDTHS),65536)

    def test_timeline(self):
        d,r = micro_fixture()
        report = a.analyze(a.parse(emit(d)),r,warm=True)
        json.dumps(report)
        self.assertEqual(len(report['widths']),5)
        for window in report['windows']:
            t = window['T']
            self.assertEqual(len(window['links']),3*(t//2))
            self.assertEqual(len(window['actual_route_load']),40*(t//2))
            self.assertEqual(bool(window['pairwise_layer_envelope_intersections']),t>=4)
            self.assertTrue(all(x['critical_gap_ms_bounds'][0]>0 for x in window['links']))
            for owner in window['owners']:
                self.assertEqual([(g['row'],g['n']) for g in owner['groups']],a.groups(t))
            for k in a.PARTITION:
                self.assertAlmostEqual(sum(g['phase_ms_bounds'][k][0] for owner in window['owners']
                                           for g in owner['groups']),window['phase_ms_bounds'][k][0])

    def test_refusals(self):
        for kind,key,value in [('sample','row',4),('sample','n',8),('ids','row',2),('route','n',8),
                               ('sample','T',6),('sample','layer',0)]:
            with self.subTest(kind=kind,key=key):
                d,r = micro_fixture()
                d[1][kind][-10][key] = value
                with self.assertRaises(ValueError):
                    a.analyze(a.parse(emit(d)),r,warm=True)

    def test_impossible_handoff(self):
        d,r = micro_fixture()
        for s in d[1]['sample']:
            s['tick'] -= 30000
        with self.assertRaisesRegex(ValueError,'consumer before publication'):
            a.analyze(d,r,warm=True)
