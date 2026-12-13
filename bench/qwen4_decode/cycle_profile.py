"""Summarize private R23 prefill traces without copying inputs or generated text."""
import collections
import json
from pathlib import Path
import sys

PHASES = ('setup hc gdn qsa index select attn router host gather wait dequant gu down combine ple kv '
          'conv rec out loop h2d d2h ple_upload').split()


def report(path):
    visits, phases = {}, {}
    gathers = []
    for line in Path(path).open():
        if not line.startswith('PFC '):
            continue
        _, kind, *data = line.split()
        if kind == 'gather':
            gathers.append(float(data[-1]))
            continue
        v, pos, rows = map(int, data[:3])
        key = (v, pos, rows)
        if kind == 'phase':
            assert key not in phases
            phases[key] = dict(zip(['D', 'ple_wait', 'part', 'publish'] + PHASES, map(float, data[3:]), strict=True))
        elif kind == 'visit':
            assert key not in visits
            visits[key] = tuple(map(int, data[3:]))
    assert visits and visits.keys() == phases.keys()
    begin, end = min(a for a, _ in visits.values()), max(b for _, b in visits.values())
    wall = (end - begin) / 1000
    dist = collections.Counter()
    owner = [collections.Counter() for _ in range(4)]
    stage = [collections.Counter() for _ in range(16)]
    for key, (a, b) in visits.items():
        v, pos, rows = key
        if v:
            assert visits[v - 1, pos, rows][1] <= a
        dist[rows] += 1
        p = phases[key].copy()
        d = p.pop('D')
        assert d == 8192
        p.update(wall=(b-a)/1000, count=1)
        owner[v % 4].update(p)
        stage[v].update(p)
    totals = sum(owner, collections.Counter())
    for i, o in enumerate(owner):
        intervals = sorted(x for k, x in visits.items() if k[0] % 4 == i)
        assert all(x[1] <= y[0] for x, y in zip(intervals, intervals[1:]))
        o.update(idle=wall-o['wall'], startup=(intervals[0][0]-begin)/1000, tail=(end-intervals[-1][1])/1000)
        o.update(internal=o['idle']-o['startup']-o['tail'])
    def rnd(o):
        return {k: round(v, 3) for k,v in o.items()}
    return dict(chunk_histogram={k:v//16 for k,v in dist.items()}, wall_ms=wall, D=d,
                idle_ms=round(4*wall-totals['wall'],3), ple_gather_ms=round(sum(gathers),3),
                owner_ms=[rnd(o) for o in owner], sum_ms=rnd(totals),
                visit_wall_ms=[round(o['wall']/o['count'],3) for o in stage])


if __name__ == '__main__':
    print(json.dumps(report(sys.argv[1]), indent=2))
