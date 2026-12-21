#!/usr/bin/env python3
"""Fluid model of Nemo Pipe3 on four gfx906. NOT a hardware measurement.

A kernel is a latency phase followed by an HBM phase. Kernels active on one
GPU share its bandwidth max-min fairly; a latency phase is stretched by `lam`
while another kernel is resident. Everything else (stage order, mutex on the
split stage, slot barrier, restart hand-offs) follows runtime/decode.hpp.
Parameters are fitted only to published D5-D8 numbers (see calibrate.py).
"""
from dataclasses import dataclass, field, replace
import heapq, itertools

PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
CUTS = (0, 12, 22, 32, 44)
def topology():
    out, i = [], 0
    while i < len(PATTERN):
        c, e = PATTERN[i], PATTERN[i+1:i+2] == 'E'
        out.append((c, e)); i += 2 if e else 1
    return out
BLOCKS = topology()
STAGE = [d for d in range(4) for _ in range(CUTS[d+1]-CUTS[d])]

@dataclass(frozen=True)
class P:
    B: float = 830.          # practical HBM GB/s per card (D5)
    lam: float = 1.35        # latency-phase stretch under co-residency
    fair: float = 0.         # 0 max-min, 1 proportional to solo demand
    mix: float = 0.          # share of lam that scales with the co-runner's HBM rate
    route_k: float = 1.      # solo route cost scale (main + route = 275 us is pinned)
    main_k: float = 1.       # solo main-path latency scale
    w6: bool = False         # D8 packed W6 GDP input, for calibration only
    k: float = 1.            # scale of all fixed latencies
    hop: float = 30.         # host-visible stage hop, us (D5 R5: 20-40)
    spawn: float = 25.       # std::async start on the calling path
    ctx: str = '90k'         # 'short' or '90k'
    rt_out: float = 13.      # cross-GPU publish + launch + receive, us
    rt_in: float = 6.        # reply publish + poll + receive, us
    sample: float = 140.     # exposed draw (CDF ~100 + margin ~40)
    helper: tuple = None     # MoE bank owner per block, None = local
    mtp_route: str = 'serial' # serial (today), side (same card), or a card number
    probe: bool = False      # T2 second route in block 12
    probe_remote: bool = False
    tail: int = 5            # blocks of stage 2 in slot A
    assist: tuple = None     # NEMO_SPLIT_GDP helpers: (steady map, restart map), either may be None
    moved: int = 6144        # GDP input rows projected by the helper

# (latency us, MB, solo GB/s)
def K(name, lat, mb=0., rate=830.): return (name, lat, mb, rate)
NORM = K('norm', 7.5)
def mixer(p, kind):
    if kind == 'M':
        m = p.main_k
        return [K('gdp_in', 2, 47.3 if p.w6 else 60.5, 822), K('prepare', 5.5*m), K('quad', 22*m), K('gdp_out', 4.5*m, 5.0, 600)]
    if kind == '*':
        long = p.ctx == '90k'
        return [K('dsa_proj', 8, 15.9, 650), K('store', 11)] + \
               ([K('score', 5, 23., 800), K('select', 48)] if long else []) + \
               [K('attend', 58 if long else 38, 2., 400), K('dsa_out', 4, 13.4, 720)]
    return []
FFN = [K('sh_up', 3, 13.4, 760), K('sh_down', 3, 13.4, 760)]
DENSE = [K('d_up', 3, 40.1, 815), K('d_down', 3, 40.1, 815)]
ROUTE = [K('gate', 13, 3.1, 400), K('compress', 4.5, 2.5, 420), K('pack', 3.5), K('mx_up', 3, 16.7, 640),
         K('pack', 3.5), K('mx_down', 3, 16.7, 640), K('mix', 4.5), K('expand', 4.5, 2.5, 420)]

class Sim:
    def __init__(self, p):
        self.p, self.now, self.seq = p, 0., itertools.count()
        self.active = {g: {} for g in range(4)}
        self.timers, self.procs = [], 0
        self.busy = [0.]*4; self.moved = [0.]*4
        self.log = None
    # --- cooperative processes: yield ('k',gpu,kernel) | ('t',us) | ('w',Event)
    def spawn(self, gen):
        done = Event(); self.step(gen, done); return done
    def step(self, gen, done):
        while True:
            try: op = next(gen)
            except StopIteration:
                self.fire(done); return
            if op[0] == 'w':
                if op[1].set: continue
                op[1].waiters.append((gen, done)); return
            if op[0] == 't':
                if op[1] <= 0: continue
                heapq.heappush(self.timers, (self.now+op[1], next(self.seq), gen, done)); return
            _, g, (name, lat, mb, rate) = op
            self.active[g][next(self.seq)] = [lat*self.p.k, mb*1e3, rate, gen, done, name, self.now]
            return
    def fire(self, ev):
        ev.set = True; ev.at = self.now
        w, ev.waiters = ev.waiters, []
        for gen, done in w: self.step(gen, done)
    def rates(self, g):
        a = self.active[g]; out = {}
        lam = self.p.lam-1 if len(a) > 1 else 0.
        mem = [(v[2], i) for i, v in a.items() if v[0] <= 1e-9]
        left, n = self.p.B, len(mem)
        if sum(r for r, _ in mem) <= left:
            for r, i in mem: out[i] = r
        else:
            total = sum(r for r, _ in mem); f = self.p.fair
            for r, i in sorted(mem):
                s = min(r, left/n); out[i] = f*r*self.p.B/total + (1-f)*s; left -= s; n -= 1
        heavy = min(1., sum(out.values())/self.p.B)
        for i, v in a.items():
            if v[0] > 1e-9: out[i] = 1./(1.+lam*(1-self.p.mix+self.p.mix*heavy))
        return out
    def run(self):
        while True:
            rs = [self.rates(g) for g in range(4)]
            dt = self.timers[0][0]-self.now if self.timers else float('inf')
            for g in range(4):
                for i, v in self.active[g].items():
                    dt = min(dt, (v[0] if v[0] > 1e-9 else v[1])/rs[g][i])
            if dt == float('inf'): return self.now
            self.now += dt
            fin = []
            for g in range(4):
                if self.active[g]: self.busy[g] += dt
                for i, v in list(self.active[g].items()):
                    j = 0 if v[0] > 1e-9 else 1
                    v[j] -= rs[g][i]*dt
                    if j: self.moved[g] += rs[g][i]*dt
                    if v[0] <= 1e-9 and v[1] <= 1e-6:
                        if self.log is not None: self.log.append((g, v[5], v[6], self.now))
                        del self.active[g][i]; fin.append((v[3], v[4]))
            while self.timers and self.timers[0][0] <= self.now+1e-9:
                _, _, gen, done = heapq.heappop(self.timers); fin.append((gen, done))
            for gen, done in fin: self.step(gen, done)

class Event:
    def __init__(self): self.set, self.waiters, self.at = False, [], None

def route(p, g, n=1):
    for _ in range(n):
        for name, lat, mb, rate in ROUTE: yield ('k', g, (name, lat*p.route_k, mb, rate/p.route_k))
def remote(p, g, n=1):
    yield ('t', p.rt_out)
    yield from route(p, g, n)
    yield ('t', p.rt_in)
def away(p, g, k):
    yield ('t', p.rt_out)
    yield ('k', g, k)
    yield ('t', p.rt_in)
def block(s, i, late=False, phase=-1):
    p = s.p; kind, moe = BLOCKS[i]; g = STAGE[i]
    owner = p.assist[phase] if p.assist and phase >= 0 else None
    second = p.probe and late and i == 12
    if kind != '-':
        ready = []
        if second and not p.probe_remote:   # today: serial probe on the main stream
            yield ('k', g, K('ramp', 5)); yield ('k', g, NORM)
            yield from route(p, g); yield ('k', g, K('keep', 4))
        yield ('k', g, NORM)
        if moe:
            h = p.helper[i] if p.helper else None
            ready.append(s.spawn(route(p, g) if h is None or h == g else remote(p, h, 2 if second and p.probe_remote else 1)))
        ks = mixer(p, kind)
        if owner and kind == 'M' and owner[i] >= 0: # K tail elsewhere, joined before prepare
            (name, lat, mb, rate), f = ks[0], p.moved/18528
            tail = s.spawn(away(p, owner[i], K('gdp_tail', lat, mb*f, rate)))
            yield ('k', g, K(name, lat, mb*(1-f), rate)); yield ('w', tail)
            ks = ks[1:]
        for k in ks: yield ('k', g, k)
    yield ('k', g, NORM)
    for k in (FFN if moe else DENSE if kind == '-' else []): yield ('k', g, k)
    if moe: yield ('w', ready[0])
    if second: yield ('k', g, K('response', 5))
def blocks(s, a, b, late=False, phase=-1):
    for i in range(a, b): yield from block(s, i, late, phase)
    yield ('t', s.p.hop)
def shard(s, g, mb, rate=790.):
    yield ('k', g, K('head', 6, mb, rate)); yield ('k', g, K('reduce', 22))
def head(s, mb=214., where=(0, 1, 2, 3)):
    d = [s.spawn(shard(s, g, mb)) for g in where]
    for e in d: yield ('w', e)
    yield ('t', 45.)
def mtp(s, g=0):
    p = s.p; long = p.ctx == '90k'
    yield ('t', 12.)
    yield ('k', g, K('pair', 10)); yield ('k', g, K('eh', 4, 20., 780)); yield ('k', g, NORM); yield ('k', g, NORM)
    side = None
    if p.mtp_route != 'serial': side = s.spawn(route(p, g) if p.mtp_route == 'side' else remote(p, int(p.mtp_route)))
    for k in mixer(p, '*'): yield ('k', g, k)
    yield ('k', g, NORM)
    if side is None: yield from route(p, g)
    for k in FFN: yield ('k', g, k)
    if side is not None: yield ('w', side)
    yield ('k', g, NORM)

def steady(p, late=True):
    s = Sim(p); split = CUTS[3]-p.tail; t = {}
    lock = Event()
    def A():
        yield from blocks(s, split, CUTS[3], late, 0); s.fire(lock); t['A2'] = s.now
        yield from blocks(s, CUTS[3], CUTS[4], late, 0); t['A3'] = s.now
        yield from head(s); t['A'] = s.now
    def B():
        yield from blocks(s, CUTS[1], CUTS[2], late, 0); t['B1'] = s.now
        yield ('w', lock)
        yield from blocks(s, CUTS[2], split, late, 0); t['B'] = s.now
    def C():
        yield from mtp(s); yield from mtp(s); yield from head(s, 107.); t['C0'] = s.now
        yield from blocks(s, 0, CUTS[1], late, 0); t['C'] = s.now
    for f in (B, C, A): s.spawn(f())
    t['total'] = s.run() + p.spawn; t['busy'] = s.busy; t['moved'] = s.moved; t['sim'] = s
    return t

def restart(p, late=True):
    s = Sim(p); t = {}; split = CUTS[3]-p.tail
    done = [Event() for _ in range(4)]; b0 = Event()
    def A():
        for d in range(4):
            yield from blocks(s, CUTS[d], CUTS[d+1], late, 1); t[f'S{d}'] = s.now; s.fire(done[d])
        yield from head(s); t['A'] = s.now
    def B():
        yield ('w', done[0]); yield from mtp(s); yield from restart_pick(s)
        yield from blocks(s, 0, CUTS[1], late); s.fire(b0)
        yield ('w', done[1]); yield from blocks(s, CUTS[1], CUTS[2], late)
        yield ('w', done[2]); yield from blocks(s, CUTS[2], split, late); t['B'] = s.now
    def C():
        yield ('w', b0); yield from mtp(s); yield from restart_pick(s)
        yield from blocks(s, 0, CUTS[1], late); t['C'] = s.now
    for f in (B, C, A): s.spawn(f())
    t['total'] = s.run() + p.spawn; t['busy'] = s.busy; t['moved'] = s.moved; t['sim'] = s
    return t
def restart_pick(s): # full vocabulary, two quarters on GPU 0 and two on GPU 3
    yield from head(s, 428., (0, 3))

def solo_block(p, i, serial=False):
    s = Sim(p)
    if serial:
        def f():
            kind, moe = BLOCKS[i]; g = STAGE[i]
            yield ('k', g, NORM)
            if moe: yield from route(p, g)
            for k in mixer(p, kind): yield ('k', g, k)
            yield ('k', g, NORM)
            for k in (FFN if moe else DENSE if kind == '-' else []): yield ('k', g, k)
        s.spawn(f())
    else: s.spawn(block(s, i))
    s.log = []
    return s.run(), s.log
def per_token(p, acc=.62):
    return acc*steady(p)['total'] + (1-acc)*restart(p)['total'] + p.sample
