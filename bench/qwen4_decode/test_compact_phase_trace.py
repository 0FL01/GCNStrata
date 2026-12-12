"""Synthetic R8 exact bank, compact target, and host critical-path checks."""
import json
import unittest
import adaptive_phase_trace as a
from test_micro_phase_trace import micro_fixture
from test_adaptive_phase_trace import emit


def compact_fixture():
    data,requests = micro_fixture()
    for gpu,d in data.items():
        d['meta'][0]['version'] = 8
        for s in d['sample']:
            if s['phase']==25:
                s['phase'] = 80 if s['layer'] < 32 else 81
    for s in list(data[3]['sample']):
        if s['phase']!=42 or s['T']%2: continue
        tick = s['tick']
        for p in (70,71):
            data[3]['sample'].append(dict(s,phase=p,tick=tick+20*(p-69)))
        for gpu in range(3):
            for p in range(72,76):
                data[gpu]['sample'].append(dict(s,phase=p,tick=tick+100*(p-71)+gpu*50))
        ns = 10**12+tick*10
        data[3]['gather'].append(dict(T=s['T'],pos=s['pos'],published=ns+150,synced=ns+3100,
                                      drained=ns+5200,merged=ns+5500))
    for d in data.values():
        d['sample'].sort(key=lambda s:s['tick'])
        d['meta'][0]['count'] = d['complete'][0]['count'] = len(d['sample'])
    return data,requests


class Compact(unittest.TestCase):
    def test_capacity(self):
        for gpu in range(4):
            self.assertLessEqual(20*sum(len(a.r8_sequence(gpu,t))+20*len(a.groups(t))
                                        for t in a.V7_WIDTHS),65536)

    def test_host_completion_not_local_pick(self):
        d,r = compact_fixture()
        report = a.analyze(a.parse(emit(d)),r,warm=True)
        json.dumps(report)
        self.assertTrue(report['schema'].endswith('v8'))
        for win in report['windows']:
            phases = win['phase_ms_bounds']
            self.assertAlmostEqual(phases['routed_down'][0],phases['exact_down5'][0]+phases['exact_tail56'][0])
            if win['T']==3:
                self.assertNotIn('compact_target',win)
                self.assertIn('head_matrix',phases)
                continue
            top = win['compact_target']
            self.assertEqual(len(top['helpers']),3)
            self.assertNotIn('head_matrix',phases)
            self.assertLess(top['critical_ms_bounds'][0],.0055)
            self.assertGreater(top['critical_ms_bounds'][1],.0055)
            self.assertAlmostEqual(top['host_merge_ms'],.0003)
            self.assertGreater(win['first_entry_to_final_pick_ms_bounds'][0],
                               (win['owners'][3]['host_done_ns_bounds'][1]-win['owners'][0]['host_entry_ns_bounds'][0])/1e6)

    def test_refusals(self):
        for bad in ('wrong_bank','missing_helper','wrong_position','missing_merge','premature_drain','late_merge'):
            with self.subTest(bad=bad):
                d,r = compact_fixture()
                g = d[3]['gather'][0]
                if bad=='wrong_bank': next(s for s in d[3]['sample'] if s['phase']==81)['phase']=80
                if bad=='missing_helper': next(s for s in d[2]['sample'] if s['phase']==75)['phase']=74
                if bad=='wrong_position': g['pos']+=1
                if bad=='missing_merge': d[3]['gather'].pop()
                if bad=='premature_drain': g['drained']=g['synced']
                if bad=='late_merge': g['merged']=r[-1]['raw_after_ns']+1
                with self.assertRaises(ValueError):
                    a.analyze(d,r,warm=True)
