"""Synthetic V8 cyclic owner order, receive and tap coverage. No runtime launch."""
import json
import unittest
from unittest.mock import patch

import adaptive_phase_trace as a
from test_micro_phase_trace import micro_fixture
from test_adaptive_phase_trace import emit


def cycle_fixture(rx=True):
    data, requests = micro_fixture()
    for gpu, card in data.items():
        card.update(sample=[], route=[], ids=[], rx=[])
        # Independent device offsets, deliberately reversed across physical GPUs.
        skew = (3-gpu)*40000000
        for cal in card['cal']:
            cal['tick'] += skew
        for j,t in enumerate(a.V7_WIDTHS):
            tick = skew+10000000+j*1000000
            parent = dict(window=j+8,pos=4919+j,T=t)
            for row,n,l,p in a.r8_sequence(gpu,t,True,rx):
                tick += 100
                key = dict(parent,row=row,n=n,layer=l)
                card['sample'].append(dict(key,tick=tick,phase=p))
                if p == 8:
                    card['rx'].append(dict(parent,visit=l,row=row,n=n,ctas=10*n,entered=tick+5,
                                           first=tick+50,last=tick+70,longest=55))
                if p == 22:
                    card['sample'].extend([dict(key,tick=tick-150,phase=50),dict(key,tick=tick+450,phase=51)])
                if p == 21:
                    card['ids'].append(dict(key,**{f'i{k}':k if k<n*8 else -1 for k in range(24)}))
                    card['route'].append(dict(key,**{f'{c}{k}':n*2 for k in range(4) for c in 'cd'}))
            if gpu==3 and t%2==0:
                base=10**12+(10000000+j*1000000)*10
                card['gather'].append(dict(T=t,pos=4919+j,published=base+1,synced=base+2000000,
                                           drained=base+3000000,merged=base+3100000))
        card['sample'].sort(key=lambda s:s['tick'])
        card['meta'][0].update(version=8,count=len(card['sample']))
        card['complete'][0].update(count=len(card['sample']))
    return data,requests


def analyze(data, requests, rx=True):
    return a.analyze(a.parse(emit(data)),requests,warm=True,qsa_front=True,qsa_rope2=True,cycle_rx=rx)


class CycleObserver(unittest.TestCase):
    def test_capacity_and_layout(self):
        self.assertEqual(a.cycle_cuts(),(0,2,4,6,9,12,15,18,21,23,26,29,31,34,36,38,40))
        for gpu,mask in enumerate((0x0380600e03,0x0c0380700c,0x301c038030,0xc0601c01c0)):
            self.assertEqual(sum(1<<l for l in a.owner_layers(gpu,True)),mask)
            for rx in (True,False):
                count=20*sum(len(a.r8_sequence(gpu,t,True,rx))+20*len(a.groups(t)) for t in a.V7_WIDTHS)
                self.assertLessEqual(count,65536)
            self.assertLessEqual(20*sum(p==8 for t in a.V7_WIDTHS for _,_,_,p in a.r8_sequence(gpu,t,True,True)),880)

    def test_cycle(self):
        for rx in (True,False):
            with patch.object(a,'pipeline',side_effect=AssertionError), patch.object(a,'gap',side_effect=AssertionError), \
                    patch.object(a,'compact_head',side_effect=AssertionError):
                report=analyze(*cycle_fixture(rx),rx)
            json.dumps(report)
            self.assertEqual(len(report['layers']),440)
            for item in report['layers']:
                self.assertEqual(item['layer'],a.owner_layers(item['gpu'],True)[item['slot']])
                self.assertEqual(item['storage_row'],10*item['gpu']+item['slot'])
            for win in report['windows']:
                self.assertNotIn('links',win)
                self.assertNotIn('first_entry_to_final_pick_ms_bounds',win)
                t=win['T']
                ng=len(a.groups(t))
                self.assertEqual(len(win['actual_route_load']),40*ng)
                self.assertEqual([x['gpu'] for x in win['ordered_taps']],[3,1,2,0,2]*ng)
                self.assertEqual(sum(x['early'] for x in win['ordered_taps']),5 if t>=4 else 0)
                groups=report['widths'][str(t)]['groups']
                self.assertEqual(len(groups),16*ng)
                for g in groups:
                    bounds=g['timing_mean_ms_bounds']
                    self.assertEqual('publish' in bounds,g['visit']!=15)
                    self.assertEqual('wait_to_first_acquire' in bounds,rx and g['visit']!=0)
                    self.assertEqual('wait' in bounds,not rx and g['visit']!=0)
                    if rx and g['visit']:
                        self.assertAlmostEqual(bounds['receive_envelope'][0],sum(bounds[k][0] for k in
                            ('entry_to_first_cta','wait_to_first_acquire','payload_tail')))
                self.assertEqual(sum('publish' in g['timing_mean_ms_bounds'] for g in groups),15*ng)

    def test_refusals(self):
        for kind in ('foreign','tap','publish','missing','reversed','slot','wrong_visit','late','dropped'):
            with self.subTest(kind=kind):
                d,r=cycle_fixture()
                if kind=='foreign': d[0]['ids'][0]['layer']=2
                if kind=='tap': next(s for s in d[3]['sample'] if s['phase']==90)['phase']=91
                if kind=='publish': next(s for s in d[0]['sample'] if s['phase']==98)['phase']=97
                if kind=='missing': d[1]['rx'].pop()
                if kind=='reversed': d[0]['rx'][0]['last']=1
                if kind=='slot': next(s for s in d[1]['sample'] if s['phase']==10)['layer']=10
                if kind=='wrong_visit': d[1]['rx'][0]['visit']=5
                if kind=='late': d[0]['rx'][0]['last']+=5000
                if kind=='dropped': d[0]['meta'][0]['dropped']=1
                with self.assertRaises(ValueError): analyze(d,r)
