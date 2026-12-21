#!/usr/bin/env python3
"""Whole-task estimate for the implemented pieces, held-out ensemble members.
XR exchange is priced as implemented: four relay kernels and two cross-card
events. Range = ensemble members x exchange 1..2 of the D5-era mailbox cost."""
import json, os
from concurrent.futures import ProcessPoolExecutor
from arch import ENS, TEST, D, cost
from flow import tape, simulate
from sim import P
from baseline import receipt, CELLS, fit
OWN = json.load(open(D+'/map_robust.json'))['owner']; XR = tuple(OWN.get(str(i)) for i in range(44))
DRAW = (60, 100)            # us/ID: two removed round trips minus 8 us host, 6 us device (D6: draw ~100, D11: one trip ~31)
def one(a):
    e, ctx, ex, acc = a; kw = dict(ctx=ctx, helper=XR, rt_out=13*ex, rt_in=6*ex)
    b, x = cost(e, ctx=ctx), cost(e, **kw)
    mixb, mixx = (acc*v[1]+(1-acc)*v[2]+P(**ENS[e]).sample for v in (b, x))
    f = simulate(P(**{**ENS[e], **kw}), tape(100, acc, 7), 'flow')[0]/simulate(P(**{**ENS[e], **kw}), tape(100, acc, 7), 'lock')[0]
    return mixx/mixb-1, f-1, mixb
if __name__ == '__main__':
    shares = {}
    for arm in ('t1', 't1-think', 't2-think'):
        docs = [receipt(s) for s in CELLS[arm]]; rows = [r for d in docs for r in d['rows']]
        ids = sum(r['ids'] for r in rows); shares[arm] = (sum(r['decode'] for r in rows)/sum(d['wall'] for d in docs), sum(r['accepted'] for r in rows)/ids, 1e3*sum(r['decode'] for r in rows)/ids)
    jobs = [(e, c, x, .62) for c in ('short', '90k') for x in (1., 1.5, 2.) for e in TEST]
    with ProcessPoolExecutor(4) as ex: res = dict(zip(jobs, ex.map(one, jobs)))
    for c in ('short', '90k'):
        for x in (1., 1.5, 2.):
            v = [res[j] for j in jobs if j[1] == c and j[2] == x]
            print(f'{c:5s} exchange x{x}: XR decode {100*sum(a for a, _, _ in v)/len(v):+5.1f}% [{100*min(a for a, _, _ in v):+.1f}..{100*max(a for a, _, _ in v):+.1f}]  further barrier-free {100*sum(b for _, b, _ in v)/len(v):+5.1f}%')
    al = [res[j][0] for j in jobs]; lo, hi = max(al), min(al); mid = sum(res[j][0] for j in jobs if j[2] == 1.5)/(2*len(TEST))
    print('\narm        decode/wall  ms/ID   implemented pieces, whole task: low / central / high')
    for arm, (sh, acc, ms) in shares.items():
        t = [sh*((1+x)*(1)-1-d/1e3/ms)-s for x, d, s in ((lo, DRAW[0], .000), (mid, sum(DRAW)/2, .002), (hi, DRAW[1], .004))]
        print(f'{arm:10s} {sh:10.3f} {ms:7.2f}   {100*t[0]:+5.1f}% / {100*t[1]:+5.1f}% / {100*t[2]:+5.1f}%   speedup x{1/(1+t[0]):.3f} / x{1/(1+t[1]):.3f} / x{1/(1+t[2]):.3f}')
