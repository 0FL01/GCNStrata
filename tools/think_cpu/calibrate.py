#!/usr/bin/env python3
"""Compare the fluid model with published D5-D8 host/trace timings."""
from sim import *
def stage_alone(p, d):
    s = Sim(p); s.spawn(blocks(s, CUTS[d], CUTS[d+1])); return s.run()
def rows(p):
    q = replace(p, ctx='short')
    conc, log = solo_block(p, 14 if BLOCKS[14] == ('M', True) else 15); ser, _ = solo_block(p, 15, True)
    dur = {n: b-a for g, n, a, b in log}
    s9, r9, s0, r0 = steady(p), restart(p), steady(q), restart(q)
    yield 'GDP+MoE block concurrent', 221.8, conc
    yield 'GDP+MoE block serialized', 275.0, ser
    w, _ = solo_block(replace(q, w6=True), 15)
    yield 'W6 block (D8 E)', 217.1, 217.1+(w-conc)+4.1
    yield 'W6 stage 0 saving + 1000', 927., 1000+stage_alone(replace(q, w6=True), 0)-stage_alone(q, 0)
    yield 'GDP input, concurrent', 90.4, dur['gdp_in']
    yield 'router, concurrent', 47.7, dur['gate']
    yield 'MX up, concurrent', 44., dur['mx_up']
    yield 'MX down, concurrent', 46., dur['mx_down']
    yield 'shared down, concurrent', 28., dur['sh_down']
    yield 'short S3 alone (D5 R5)', 2040, r0['S3']-r0['S2']
    yield 'short steady A (D5 R5)', 3620, s0['A']
    yield 'short steady B', 3220, s0['B']
    yield 'short steady C', 3190, s0['C']
    yield 'short steady cycle', 3700, s0['total']
    yield 'short restart', 8900, r0['total']
    yield '90K steady A (D7 B0)', 4040, s9['A']
    yield '90K steady B', 3720, s9['B']
    yield '90K steady C', 3620, s9['C']
    yield '90K steady cycle', 4070, s9['total']
    yield '90K restart S0', 2280, r9['S0']
    yield '90K restart S1', 2330, r9['S1']-r9['S0']
    yield '90K restart S2', 2300, r9['S2']-r9['S1']
    yield '90K restart S3', 2340, r9['S3']-r9['S2']
    yield '90K restart total', 9670, r9['total']
def fitted(**kw):
    import json, os
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fit.json')
    return P(**{**json.load(open(f)), **kw})
if __name__ == '__main__':
    p = fitted(); err = []
    for n, m, v in rows(p):
        err.append(abs(v/m-1)); print(f'{n:28s} measured {m:7.1f}  model {v:7.1f}  {100*(v/m-1):+6.1f}%')
    print(f'mean |err| {100*sum(err)/len(err):.1f}%  max {100*max(err):.1f}%')
    print('pipe tail (measured t/s 4/5/6: 169.3/173.4/168.5, 90K 172.2/176.9/170.9)')
    for c in ('short', '90k'):
        base = per_token(replace(p, ctx=c))
        print(' ', c, {k: f'{100*(base/per_token(replace(p, ctx=c, tail=k))-1):+.1f}%' for k in (3, 4, 5, 6)})
