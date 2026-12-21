#!/usr/bin/env python3
"""Would a parallel MTP route help, alone or on top of remote target banks?"""
import json
from concurrent.futures import ProcessPoolExecutor
from arch import *
XR = [json.load(open(D+'/map_robust.json'))['owner'].get(str(i)) for i in range(44)]
def f(a):
    e, c, kw = a; b, x = cost(e, ctx=c), cost(e, ctx=c, **kw); return [100*(y/z-1) for y, z in zip(x, b)]
if __name__ == '__main__':
    arms = [('PP4, MTP route on a side stream', dict(mtp_route='side')), ('PP4, MTP route on GPU3', dict(mtp_route='3')), ('XR', dict(helper=tuple(XR), rt_out=19.5, rt_in=9)), ('XR + MTP side', dict(helper=tuple(XR), rt_out=19.5, rt_in=9, mtp_route='side')), ('XR + MTP on GPU3', dict(helper=tuple(XR), rt_out=19.5, rt_in=9, mtp_route='3'))]
    with ProcessPoolExecutor(4) as ex:
        for n, kw in arms:
            print(f'{n:34s}', *[f'{c}: token {sum(x[0] for x in o)/4:+5.1f}% steady {sum(x[1] for x in o)/4:+5.1f}% restart {sum(x[2] for x in o)/4:+5.1f}%' for c in ('short', '90k') for o in [list(ex.map(f, [(e, c, kw) for e in TEST]))]], sep=' | ')
