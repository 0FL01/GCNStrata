#!/usr/bin/env python3
"""Memory-neutral cross-GPU MoE placement over the fit ensemble.
Map is searched on members 0,2,4 and reported on 1,3,5,6. Model output, not MI50 data."""
import json, os, random, sys, time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from sim import *
D = os.path.dirname(os.path.abspath(__file__))
ENS = json.load(open(D+'/ensemble.json'))[:7]
MOE = [i for i, (k, e) in enumerate(BLOCKS) if e]
HOME = [STAGE[i] if i in MOE else None for i in range(44)]
TRAIN, TEST, ACC = (0, 2, 4), (1, 3, 5, 6), .62
def counts(m): return [sum(1 for i in MOE if m[i] == d) for d in range(4)]
def cost(e, **kw):
    p = P(**{**ENS[e], **kw}); s, r = steady(p)['total'], restart(p)['total']
    return ACC*s+(1-ACC)*r+p.sample, s, r
def search(a):
    seed, start, secs = a; rnd = random.Random(seed); m = list(start); t0 = time.time()
    base = {e: cost(e, ctx='90k')[0] for e in TRAIN}
    f = lambda m: sum(cost(e, ctx='90k', helper=tuple(m))[0]/base[e] for e in TRAIN)/len(TRAIN)
    best = f(m)
    while time.time()-t0 < secs:
        n = list(m)
        for _ in range(rnd.choice((1, 1, 2))):
            i, j = rnd.sample(MOE, 2); n[i], n[j] = n[j], n[i]
        c = f(n)
        if c < best: best, m = c, n
    return best, m
def report(a):
    name, m, kw, members = a; out = []
    for e in members:
        b, c = cost(e, **{k: v for k, v in kw.items() if k == 'ctx'}), cost(e, helper=tuple(m), **kw)
        out.append([100*(y/x-1) for x, y in zip(b, c)])
    return name, out
if __name__ == '__main__':
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 12
    pair = lambda q: [None if h is None else q[h] for h in HOME]
    starts = [HOME, pair((3, 2, 1, 0)), pair((3, 2, 1, 0)), HOME]
    with ProcessPoolExecutor(4) as ex:
        res = sorted(ex.map(search, [(i, s, secs) for i, s in enumerate(starts)]), key=lambda x: x[0]); m = res[0][1]
        assert counts(m) == counts(HOME)
        json.dump({'owner': {str(i): m[i] for i in MOE}}, open(D+'/map.json', 'w'))
        jobs = [('mirror 3-d, 90k', pair((3, 2, 1, 0)), dict(ctx='90k'), TEST), ('searched, 90k', m, dict(ctx='90k'), TEST), ('searched, short', m, dict(ctx='short'), TEST)]
        for f in (1.5, 2., 3., 4.): jobs.append((f'searched, 90k, exchange x{f}', m, dict(ctx='90k', rt_out=13*f, rt_in=6*f), TEST))
        print('train', [round(x[0], 4) for x in res], 'counts', counts(m), 'still local', sum(m[i] == HOME[i] for i in MOE))
        print(f'{"held-out members":32s} token%  [min..max]     steady%  restart%')
        for name, o in ex.map(report, jobs):
            t = [x[0] for x in o]; av = lambda j: sum(x[j] for x in o)/len(o)
            print(f'{name:32s} {av(0):+6.1f}  [{min(t):+.1f}..{max(t):+.1f}]  {av(1):+6.1f}  {av(2):+6.1f}')
    print(' '.join(f'{i}:{HOME[i]}>{m[i]}' for i in MOE))
