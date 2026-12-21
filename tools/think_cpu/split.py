#!/usr/bin/env python3
"""NEMO_SPLIT_GDP forecast on held-out ensemble members. Model output, not MI50 data.
Reads the helper maps the engine compiles (src/nemo/split_map.inc).
split.py            forecast for the modes, with and without XR
split.py SECONDS    also search both maps with XR on and print them; writes nothing"""
import json, os, random, re, sys, time
from concurrent.futures import ProcessPoolExecutor
from arch import *
INC = os.path.join(D, '..', '..', 'src', 'nemo', 'split_map.inc')
V = [int(x) for x in re.findall(r'-?\d+', re.sub(r'//.*', '', open(INC).read()))]
assert len(V) == 88, len(V)
MAP = (tuple(V[:44]), tuple(V[44:]))
OWN = json.load(open(D+'/map_robust.json'))['owner']
XR = tuple(OWN.get(str(i)) for i in range(44))
GDP = [i for i, (k, _) in enumerate(BLOCKS) if k == 'M']
MIB = 6144*3264/2**20
def replicas(m): return [sum(1 for i in GDP if d in {x[i] for x in m if x}) for d in range(4)]
def options(i): return [-1]+[d for d in (1, 2, 3) if d != STAGE[i]]
def forecast(a):
    name, ctx, x, kw = a; out = []
    for e in TEST:
        b, c = cost(e, ctx=ctx), cost(e, ctx=ctx, rt_out=13*x, rt_in=6*x, **kw)
        out.append([100*(q/p-1) for p, q in zip(b, c)])
    return name, ctx, x, out
def go(a):
    seed, secs = a; rnd = random.Random(seed); m = [list(MAP[0]), list(MAP[1])]
    sc = [(e, c, x) for e in TRAIN for c, x in (('short', 1.5), ('90k', 1.5))]
    base = {(e, c): cost(e, ctx=c)[0] for e, c, _ in sc}
    f = lambda m: sum(cost(e, ctx=c, helper=XR, assist=tuple(map(tuple, m)), rt_out=13*x, rt_in=6*x)[0]/base[e, c] for e, c, x in sc)/len(sc)
    best, t0 = f(m), time.time(); limit = [0, 16, 12, 18]  # free memory at 500K, XR included
    while time.time()-t0 < secs:
        n = [list(x) for x in m]
        for _ in range(rnd.choice((1, 1, 2))):
            i = rnd.choice(GDP); n[rnd.randrange(2)][i] = rnd.choice(options(i))
        if any(r > l for r, l in zip(replicas(n), limit)): continue
        c = f(n)
        if c < best: best, m = c, n
    return best, m
if __name__ == '__main__':
    for m in MAP: assert all(m[i] in options(i) if i in GDP else m[i] == -1 for i in range(44))
    both, late = MAP, (None, MAP[1])
    for n, m in (('all', both), ('restart', late)): print(f'{n}: replicas per card {replicas(m)}, MiB {[round(MIB*r) for r in replicas(m)]}')
    arms = [('XR', dict(helper=XR)), ('split restart', dict(assist=late)), ('split all', dict(assist=both)),
            ('XR + split restart', dict(helper=XR, assist=late)), ('XR + split all', dict(helper=XR, assist=both))]
    jobs = [(n, c, x, kw) for n, kw in arms for c in ('short', '90k') for x in (1., 2., 3.)]
    print(f'{"arm":20s} ctx   exchange  token%  [min..max]    steady%  restart%')
    with ProcessPoolExecutor(4) as ex:
        for n, c, x, o in ex.map(forecast, jobs):
            t = [v[0] for v in o]; av = lambda j: sum(v[j] for v in o)/len(o)
            print(f'{n:20s} {c:5s} x{x:.0f}      {av(0):+6.1f}  [{min(t):+.1f}..{max(t):+.1f}]  {av(1):+6.1f}  {av(2):+6.1f}')
        if len(sys.argv) > 1:
            r = sorted(ex.map(go, [(s, float(sys.argv[1])) for s in range(4)]), key=lambda v: v[0]); m = r[0][1]
            print('\nsearched on', TRAIN, [round(v[0], 4) for v in r], 'replicas', replicas(m))
            for c in ('short', '90k'):
                _, _, _, o = forecast(('', c, 1.5, dict(helper=XR, assist=tuple(map(tuple, m)))))
                print(f'held-out {c} x1.5: token {sum(v[0] for v in o)/len(o):+.1f}%')
            for v in m: print('{{ '+', '.join(f'{x:2d}' for x in v)+' }},')
