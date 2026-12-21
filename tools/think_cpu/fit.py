#!/usr/bin/env python3
"""Ensemble of random-restart fits. Held out: pipe tail, pre-tail, MTP placement."""
import json, os, random, sys, time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from calibrate import rows
from sim import P
SPACE = dict(B=(780, 900, 10), lam=(1., 3.4, .1), k=(.8, 1.4, .05), fair=(0., 1., .1), mix=(0., 1., .1),
             route_k=(.9, 1.5, .05), main_k=(.5, 1.4, .1), hop=(20, 45, 5), spawn=(10, 60, 10))
W = {'GDP input': 1, 'router': .4, 'MX': .5, 'shared': .3, 'GDP+MoE': 4, 'W6 block': 40, 'W6 stage': 40}
def loss(p):
    return sum(next((x for k, x in W.items() if n.startswith(k)), 2.)*(v/m-1)**2 for n, m, v in rows(p))
def one(a):
    seed, secs = a; rnd = random.Random(seed); t0 = time.time()
    p = P(**{k: lo+d*rnd.randrange(int((hi-lo)/d)+1) for k, (lo, hi, d) in SPACE.items()}); best = loss(p)
    while time.time()-t0 < secs:
        q = p
        for name in rnd.sample(list(SPACE), rnd.choice((1, 1, 2, 3))):
            lo, hi, d = SPACE[name]
            q = replace(q, **{name: min(hi, max(lo, getattr(q, name)+d*rnd.choice((-4, -2, -1, 1, 2, 4))))})
        l = loss(q)
        if l < best: best, p = l, q
    return best, {k: round(getattr(p, k), 3) for k in SPACE}
if __name__ == '__main__':
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 12
    with ProcessPoolExecutor(4) as ex: r = sorted(ex.map(one, [(i, secs) for i in range(12)]), key=lambda x: x[0])
    d = os.path.dirname(os.path.abspath(__file__))
    json.dump(r[0][1], open(d+'/fit.json', 'w'), indent=1); json.dump([x[1] for x in r[:8]], open(d+'/ensemble.json', 'w'), indent=1)
    for l, x in r: print(round(l, 4), x)
