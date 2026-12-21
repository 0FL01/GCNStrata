#!/usr/bin/env python3
"""Where prefill tokens go: true suffix vs checkpoint-grid replay (public D12 receipts)."""
import collections
from baseline import receipt, CELLS
tot = collections.Counter(); per = {}
big = []
for arm, stems in CELLS.items():
    c = collections.Counter()
    for s in stems:
        d = receipt(s); c['wall'] += d['wall']
        for r in d['rows']:
            m = r.get('ram') or {}
            if m.get('computed') is None: continue
            n, lcp, inst, comp = r['n'], m['lcp'], m['installed'], m['computed']
            need, waste = n-lcp, max(0, lcp-inst)
            c['calls'] += 1; c['n'] += n; c['need'] += need; c['waste'] += waste; c['computed'] += comp
            c['s'] += r['engine_prefill_s']; c['save_s'] += m['save_us']/1e6; c['restore_s'] += m['restore_us']/1e6
            c[f'src{m["source"]}'] += 1
            if waste > 2048: big.append((waste, need, n, lcp, inst, s, m['source'], round(r['engine_prefill_s'], 1), (r.get('view') or {}).get('applying')))
    per[arm] = c
print(f'{"arm":9s} calls  prompt-tok  true-suffix  grid-replay  computed  replay%  prefill_s  s/wall  replay_s~  replay/wall  save_s')
for a, c in per.items():
    rs = c['s']*c['waste']/max(1, c['computed'])
    print(f'{a:9s} {c["calls"]:5d} {c["n"]:11d} {c["need"]:12d} {c["waste"]:12d} {c["computed"]:9d} {100*c["waste"]/c["computed"]:7.1f}% {c["s"]:9.1f} {c["s"]/c["wall"]:7.3f} {rs:9.1f} {rs/c["wall"]:11.4f} {c["save_s"]:8.2f}', {k: v for k, v in c.items() if k.startswith('src')})
print('largest grid replays: waste need n lcp installed cell source prefill_s applying')
for x in sorted(big, reverse=True)[:14]: print(*x)
