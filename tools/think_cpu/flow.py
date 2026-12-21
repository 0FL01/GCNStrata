#!/usr/bin/env python3
"""Lockstep Pipe3 vs barrier-free dataflow over one random verdict tape.
Tokens drain to the end of the segment they are in when a miss is known
(kernels already queued cannot be recalled). Model output, not MI50 data."""
import json, os, random, sys
from concurrent.futures import ProcessPoolExecutor
from sim import *
D = os.path.dirname(os.path.abspath(__file__))
ENS = json.load(open(D+'/ensemble.json'))[:7]
def simulate(p, hits, mode, s3spec=True, seg=0):
    """mode 'lock' = today's cycle barrier; 'flow' = start when inputs exist."""
    s = Sim(p); split = CUTS[3]-p.tail; N = len(hits)
    segs = [(0, 12), (12, 22), (22, split), (split, 32), (32, 44)]
    free = [Event() for _ in segs]
    for f in free: f.set = True
    st = {'epoch': 0, 'free': free, 'end': 0., 'drain': 0.}
    ver = {}                       # t -> event: ID at position t is known
    seen = lambda t: ver.setdefault(t, Event())
    barrier = {}
    bar = lambda t: barrier.setdefault(t, [Event(), 0, Event()])   # joined, count, released after the draw
    def join(t):                   # lockstep: three slots of the cycle that verifies t+1
        b = bar(t); b[1] += 1
        if b[1] >= 3 and not b[0].set: s.fire(b[0])
    def stage(j, ep, prev):
        yield ('w', prev)
        yield from blocks(s, *segs[j], True)
    def token(t, ep, start, draft=None):
        """draft: None for a verified restart, else generator factory."""
        if start is not None: yield ('w', start)
        if ep != st['epoch']: return
        if draft:
            yield from draft()
            if ep != st['epoch']: return
        done = born[t]
        for j in range(5):
            if j == 1 and mode == 'lock' and t in hold: yield ('w', hold[t][0])
            if j == 3 and mode == 'lock' and t in hold: yield ('w', hold[t][1])
            if j == 4 and not s3spec and not seen(t).set: yield ('w', seen(t))
            if ep != st['epoch']: return
            prev, st['free'][j] = st['free'][j], Event()
            mine = st['free'][j]
            yield from stage(j, ep, prev)
            s.fire(mine); s.fire(done[j])
            if mode == 'lock' and t in slot_end and j in slot_end[t]: join(slot_end[t][j])
            if ep != st['epoch']: return
        yield from head(s); 
        if ep != st['epoch']: return
        if mode == 'lock': join(t); yield ('w', bar(t)[0]); yield ('t', p.spawn)
        yield ('t', p.sample)
        if mode == 'lock': b = bar(t)[2]; verify(t); s.fire(b)
        else: verify(t)
    born, hold, slot_end = {}, {}, {}
    def mk(t): born[t] = [Event() for _ in range(5)]
    def steady_draft():
        yield from mtp(s); yield from mtp(s); yield from head(s, 107.)
    def first_draft():
        yield from mtp(s); yield from restart_pick(s)
    def launch(t):                 # restart at verified position t
        ep = st['epoch']
        for u in (t, t+1, t+2): mk(u); hold.pop(u, None); slot_end.pop(u, None)
        for u in (t, t+1, t+2): ver.pop(u+1, None)
        barrier.pop(t, None)
        if mode == 'lock':
            hold[t+1] = [born[t][0], bar(t)[2]]; slot_end[t+1] = {2: t}; hold[t+2] = [bar(t)[2], bar(t+1)[2]]; slot_end[t+2] = {0: t, 2: t+1}
        s.spawn(token(t, ep, None))
        s.spawn(token(t+1, ep, born[t][0], first_draft))
        s.spawn(token(t+2, ep, born[t+1][0], first_draft))
    def verify(t):                 # head of t gives the ID at t+1
        st['end'] = s.now; n = t+1
        if n >= N: st['epoch'] += 1; return
        if hits[n] and n in born:
            s.fire(seen(n)); u = n+2; mk(u); ver.pop(u+1, None)
            if mode == 'lock':
                hold[u] = [bar(n)[2], bar(n+1)[2]]; slot_end[u] = {0: n, 2: n+1}
            s.spawn(token(u, st['epoch'], None, steady_draft))
        else:
            st['epoch'] += 1
            for u in list(born):
                if u >= n: del born[u]
            launch(n)
    launch(0); s.run()
    return st['end']/N, [b/st['end'] for b in s.busy]
def tape(n, acc, seed):
    r = random.Random(seed); return [False]+[r.random() < acc for _ in range(n-1)]
def job(a):
    e, ctx, mode, kw, n, seed = a; p = P(**{**ENS[e], 'ctx': ctx, **kw})
    return simulate(p, tape(n, .62, seed), mode)[0]
if __name__ == '__main__':
    m = json.load(open(D+'/map_robust.json'))['owner']; xr = tuple(m.get(str(i)) for i in range(44))
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    cases = [('lock', {}), ('flow', {}), ('lock', dict(helper=xr)), ('flow', dict(helper=xr))]
    from arch import cost
    for e in (1, 3): print('consistency: tape lock / closed form', round(job((e, '90k', 'lock', {}, n, 7))), round((lambda c, a: a*c[1]+(1-a)*c[2]+P(**ENS[e]).sample)(cost(e, ctx='90k'), sum(tape(n, .62, 7))/n)))
    for ctx in ('short', '90k'):
        jobs = [(e, ctx, mode, kw, n, 7) for mode, kw in cases for e in (1, 3, 5, 6)]
        with ProcessPoolExecutor(4) as ex: r = list(ex.map(job, jobs))
        q = [r[i*4:i*4+4] for i in range(4)]
        for (mode, kw), v in zip(cases, q):
            d = [100*(x/b-1) for x, b in zip(v, q[0])]
            print(f'{ctx:5s} {mode} {"XR" if kw else "PP4":3s} {sum(v)/4:7.0f} us/token  {sum(d)/4:+6.1f}% [{min(d):+.1f}..{max(d):+.1f}]')
