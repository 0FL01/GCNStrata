#!/usr/bin/env python3
"""Held-out D5-D8 interventions, never used by fit.py."""
from calibrate import fitted
from sim import *
import sim
p = fitted()
def tok(p): return per_token(p)
b = tok(p)
print('stage-2 split t/s: measured 90K k=4 -2.7% k=6 -3.4% | model', *(f'k={k} {100*(b/tok(replace(p, tail=k))-1):+.1f}%' for k in (4, 6)))
# D8 E: packed W6 GDP input, -23.5% bytes on q/k/v, identical arithmetic control: -0.094/-0.129 ms/token
old = sim.mixer
def w6(p, kind):
    return [K('gdp_in', 2, 60.5-.235*.746*60.5/.746*.93, 822) if k[0] == 'gdp_in' else k for k in old(p, kind)]
sim.mixer = w6; print(f'W6 GDP input: measured -94..-129 us/token | model {tok(p)-b:+.0f}'); sim.mixer = old
# D7 GV: removing 1.5 ms from C saves 2-6 us/token
m = sim.mtp
def none(s, g=0): yield ('t', 1.)
s0 = steady(p); sim.mtp = none; s1 = steady(p); sim.mtp = m
print(f'free MTP in steady C: measured ~-2..-6 us/token | model {.62*(s1["total"]-s0["total"]):+.0f}')
