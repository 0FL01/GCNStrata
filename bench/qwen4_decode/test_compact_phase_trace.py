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


class QsaRowAdmission(unittest.TestCase):
    def test_require_all_actual_launch_reports(self):
        rows = [f'strata qsa: STRATA_GFX906_QSA_ROW=1 active on device{gpu} G8 INT8 nq=2 cap=2112 chunks=33'
                for gpu in (2,1,3,0)]
        log = '\n'.join(['unrelated native status', *rows])
        self.assertEqual([x['gpu'] for x in a.require_qsa_rows(log)],list(range(4)))
        for bad in ['STRATA_GFX906_QSA_ROW=1', '\n'.join(rows[:3]), log+'\n'+rows[0],
                    log.replace('device2','device4'),log.replace('nq=2','nq=3'),
                    log.replace('chunks=33','chunks=32'),log.replace('cap=2112','cap=2113')]:
            with self.assertRaises(ValueError):
                a.require_qsa_rows(bad)


class R10Admission(unittest.TestCase):
    def test_shortlist_draft_geometry_is_explicit(self):
        from test_resident_checkpoints import markers
        from compare_resident_checkpoints import owner_admission
        full = markers()
        small = full.replace('rows=62080', 'rows=24576')
        policy = '\nDFlash2 HEAD4 shortlist=98304 backoff_positions=32'
        self.assertEqual(owner_admission(small + policy, 2, shortlist=True), [8, 0])
        for log in (small, full, full + policy, small + policy * 2, small + policy.replace('32', '31'),
                    small.replace('prefill=4096', 'prefill=40960') + policy):
            with self.assertRaises(ValueError):
                owner_admission(log, 2, shortlist=True)
        with self.assertRaises(ValueError):
            owner_admission(small + policy, 2)

    def test_owner_and_actual_launch_gates(self):
        from test_resident_checkpoints import markers
        lines = [markers()]
        for gpu in range(4):
            lines.append(f'strata hc: device{gpu} HC5 tile32 T2 parity=PASS (HC+XN+native/MoE Q8, apply=0/1)')
            for t in (2,4,6,8):
                lines.append(f'strata hc: device{gpu} HC5 tile32 record T{t} groups={t//2} attn={5*t} '
                             f'ffn={5*t} n2_groups={t//2} layers=10')
                lines.append(f'QSA_FRONT capture dev={gpu} T={t} groups={t//2} qkv=1 index=1 gate=1')
        log = '\n'.join(lines)
        results = [dict(diagnostics=dict(dflash=dict(windows=w),
                        widths=dict(noninitial_counts=[0,1,1,2,0,1,0,2] if w else [0]*8))) for w in (8,0)]
        self.assertEqual(len(a.require_r10(log,results)['paired_captures']),16)
        for old,new in [('ready owner=3','ready owner=1'), ('windows=8','windows=7'),
                        ('parity=PASS','parity=DISABLED'), ('attn=20','attn=19'), ('ffn=10','ffn=0'),
                        ('gate=1','gate=0'), ('QSA_FRONT capture dev=3 T=6','missing')]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                a.require_r10(log.replace(old,new),results)

    def test_paired_front_is_required_and_partitions_mixer(self):
        d,r = compact_fixture()
        with self.assertRaisesRegex(ValueError,'complete ordered main'):
            a.analyze(d,r,warm=True,qsa_front=True)
        for card in d.values():
            for s in card['sample']:
                if s['T']%2==0 and 61<=s['phase']<=65:
                    s['phase'] = [63,65,61,62,64][s['phase']-61]
        report = a.analyze(a.parse(emit(d)),r,warm=True,qsa_front=True)
        for win in report['windows']:
            p = win['phase_ms_bounds']
            self.assertEqual('qsa_front_qkv_subset' in p,win['T']!=3)
            if win['T']!=3:
                self.assertNotIn('qsa_query_projection_subset',p)
                self.assertIn('qsa_gate_q8_subset',p)


class Swift20(unittest.TestCase):
    def test_paired_rope2_relabels_only_even_widths(self):
        d,r = compact_fixture()
        for card in d.values():
            for s in card['sample']:
                if s['T']%2==0 and 61<=s['phase']<=65:
                    s['phase'] = [63,65,61,62,64][s['phase']-61]
        with self.assertRaises(ValueError):
            a.analyze(d,r,warm=True,qsa_rope2=True)
        old = a.analyze(a.parse(emit(d)),r,warm=True,qsa_front=True)
        current = a.analyze(a.parse(emit(d)),r,warm=True,qsa_front=True,qsa_rope2=True)
        for t,v in current['widths'].items():
            before = old['widths'][t]['phase_mean_ms_bounds']
            after = v['phase_mean_ms_bounds']
            if int(t)%2:
                self.assertEqual(before, after)
                continue
            self.assertTrue(set(a.ROPE2_RENAME.values()) <= after.keys())
            self.assertFalse(set(a.ROPE2_RENAME) & after.keys())
            self.assertEqual(a.comparable_front(before, False), a.comparable_front(after, True))
            with self.assertRaises(ValueError):
                a.comparable_front(after, False)

    def test_actual_r20_dispatches(self):
        pairs = [dict(gpu=g,T=t,count=1) for g in range(4) for t in (2,4,6,8)]
        lines = [f'SWIFT_DRAFT_TILES gpu={g} B=8 layers=5 qkv=8 gu=4' for g in (0,3)]
        lines += [f'SWIFT_ROPE2 capture dev={g} T={t} groups={t//2}' for g in range(4) for t in (2,4,6,8)]
        lines += [f'SWIFT_TOPK_MID selected dev={g} nq=2 wide=1' for g in range(4)]
        log = '\n'.join(lines)
        self.assertEqual(a.require_r20(log,pairs),sorted(lines))
        for bad in (log.replace('gpu=3','gpu=2'),log.replace('dev=2','dev=1'),log.replace('T=6 groups=3','T=6 groups=2'),
                    log+'\n'+lines[0],log.replace('nq=2','nq=1'),log.replace(lines[-1],'')):
            with self.assertRaises(ValueError):
                a.require_r20(bad,pairs)
