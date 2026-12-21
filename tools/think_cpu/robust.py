#!/usr/bin/env python3
"""Expert map that must pay on short and long context with a dear exchange."""
import json, random, sys, time
from concurrent.futures import ProcessPoolExecutor
from arch import *
from baseline import receipt, CELLS
def weight():
    w = {'short': 0, '90k': 0}; q = []
    for s in sum(CELLS.values(), []):
        for r in receipt(s)['rows']:
            f = min(1., max(0., (r['n']-2048)/88000)); w['90k'] += f*r['ids']; w['short'] += (1-f)*r['ids']; q += [(r['n'], r['ids'])]
    q.sort(); tot = sum(b for _, b in q); acc = 0; out = []
    for n, b in q:
        acc += b
        while len(out) < 5 and acc >= tot*(.1, .25, .5, .75, .9)[len(out)]: out.append(n)
    return w['90k']/tot, out
SC = [(c, x) for c in ('short', '90k') for x in (1.25, 2.)]
def gain(m, e, w, base, tail=5):
    g = 0
    for c, x in SC: g += (w if c == '90k' else 1-w)/2*cost(e, ctx=c, helper=tuple(m), rt_out=13*x, rt_in=6*x, tail=tail)[0]/base[e, c]
    return g
def go(a):
    seed, start, w, secs = a; rnd = random.Random(seed); m = list(start); base = {(e, c): cost(e, ctx=c)[0] for e in TRAIN for c in ('short', '90k')}
    f = lambda m: sum(gain(m, e, w, base) for e in TRAIN)/len(TRAIN); best = f(m); t0 = time.time()
    while time.time()-t0 < secs:
        n = list(m); i, j = rnd.sample(MOE, 2)
        if rnd.random() < .3: n[i] = HOME[i]; k = [z for z in MOE if n[z] == m[i] and z != i]; j = rnd.choice(k) if k else j; n[j] = n[j]
        else: n[i], n[j] = n[j], n[i]
        if counts(n) != counts(HOME): continue
        c = f(n)
        if c < best: best, m = c, n
    return best, m
if __name__ == '__main__':
    w, q = weight(); print('generated-ID-weighted context deciles 10/25/50/75/90%:', q, f'long weight {w:.2f}')
    old = [json.load(open(D+'/map.json'))['owner'].get(str(i)) for i in range(44)]
    with ProcessPoolExecutor(4) as ex:
        r = sorted(ex.map(go, [(1, old, w, 16), (2, old, w, 16), (3, HOME, w, 16), (4, HOME, w, 16)]), key=lambda x: x[0]); m = r[0][1]
        jobs = [(f'{n} {c} x{x}', q_, dict(ctx=c, rt_out=13*x, rt_in=6*x), TEST) for n, q_ in (('old', old), ('robust', m)) for c in ('short', '90k') for x in (1., 1.5, 2.)]
        print('train', [round(x[0], 4) for x in r], counts(m), 'local', sum(m[i] == HOME[i] for i in MOE))
        for n, o in ex.map(report, jobs): t = [x[0] for x in o]; print(f'{n:18s} {sum(t)/4:+5.1f}% [{min(t):+.1f}..{max(t):+.1f}]  steady {sum(x[1] for x in o)/4:+5.1f}  restart {sum(x[2] for x in o)/4:+5.1f}')
    json.dump({'owner': {str(i): m[i] for i in MOE}, 'long_weight': w}, open(D+'/map_robust.json', 'w'))
