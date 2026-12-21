#!/usr/bin/env python3
"""Recover the per-stage tile price from public receipts, then price other
schedules for short warm suffixes. Uses the exact split rule of forward()."""
import numpy as np
from baseline import receipt, CELLS
MICRO = 256
def step_of(count, micro=MICRO):
    if 32 <= count < 8*micro:
        cap = min(micro, 32 if count <= 192 else 64 if count < 1024 else 128)
        tiles = (count+cap-1)//cap
        return min(cap, 16*((count+16*tiles-1)//(16*tiles)))
    return micro
def forwards(c):                       # advance(): last <=1K suffix is separate
    out = []
    while c:
        n = min(8192, c)
        if n == c and n < 8192 and n > 1024:
            n = 1024 if n <= 2048 else ((n-1024+MICRO-1)//MICRO)*MICRO
        out.append(n); c -= n
    return out
def tiles(count, step): return [min(step, count-i) for i in range(0, count, step)]
def wall(sizes, t):                    # four equal stages, one tile in each at a time
    f = [0.]*4
    for n in sizes:
        x = 0.
        for d in range(4): x = max(x, f[d])+t(n); f[d] = x
    return f[3]
rows = []
for stems in CELLS.values():
    for s in stems:
        for r in receipt(s)['rows']:
            m = r.get('ram') or {}
            if m.get('computed') and m['source'] and not m['save_us'] and m['lcp'] == m['installed']: rows.append((m['computed'], m['replay_us']/1e3, r['n']))
rows.sort()
BIN = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024]
print('suffix   calls  median ms  ms/token')
for a, b in zip(BIN, BIN[1:]):
    v = [y for c, y, _ in rows if a <= c < b]
    if v: print(f'{a:4d}-{b-1:<4d} {len(v):4d} {np.median(v):9.1f} {np.median([y/c for c, y, _ in rows if a <= c < b]):8.2f}')
# piecewise-linear t(n) per stage, nonnegative increments, robust coordinate fit
KN = np.array([1, 8, 16, 32, 64, 128, 256])
data = [(forwards(c), y) for c, y, n in rows if c < 2048 and n < 120000]
def predict(v, f): return sum(wall(tiles(c, step_of(c)), lambda n: np.interp(n, KN, v)) for c in f)
v = np.array([2.4, 8, 14, 22, 36, 66, 128.]); 
loss = lambda v: np.mean([abs(np.log(predict(v, f)/y)) for f, y in data[::2]])
best = loss(v)
for sc in (1.3, 1.12, 1.04):
    for _ in range(3):
        for i in range(len(v)):
            for m in (sc, 1/sc):
                w = v.copy(); w[i] *= m
                if np.all(np.diff(w) >= 0) and (l := loss(w)) < best: best, v = l, w
hold = np.mean([abs(np.log(predict(v, f)/y)) for f, y in data[1::2]])
print('stage-tile ms', dict(zip(KN.tolist(), v.round(1).tolist())), f'mean|log err| fit {best:.3f} held-out {hold:.3f} n={len(data)}')
t = lambda n: np.interp(n, KN, v)
print('suffix  now(step ms)     best uniform step   gain')
now = new = 0
def opt(c): return min((wall(tiles(c, k), t), k) for k in (1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 256) if k <= max(1, c))
for c in (4, 12, 24, 40, 64, 100, 192, 300, 512, 1000):
    a = wall(tiles(c, step_of(c)), t); b, k = opt(c); print(f'{c:5d}  {step_of(c):4d} {a:8.1f}   {k:4d} {b:8.1f}   {100*(b/a-1):+5.1f}%')
for f, y in data:
    for c in f: now += wall(tiles(c, step_of(c)), t); new += min(opt(c)[0], wall(tiles(c, step_of(c)), t))
print(f'all short warm suffixes: model {now/1e3:.1f} s -> {new/1e3:.1f} s, measured {sum(y for _, y in data)/1e3:.1f} s')
