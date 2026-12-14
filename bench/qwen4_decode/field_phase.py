"""Reduce Field24 V9 cyclic Q8 timings. No clock subtraction across owners."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from full_gdn_state import CUTS
from window_service import quantiles, read, reconcile, require


OWNER = [v % 4 for v, (a, b) in enumerate(zip(CUTS, CUTS[1:])) for _ in range(a, b)]


# Marker IDs are Q4Phase. Nested spans and shared-stream work are NOT additive.
COMMON = {'layer': (10, 30), 'hc0': (11, 12), 'hc1': (19, 20), 'router': (20, 21),
          'shared_work': (50, 51), 'gu_hq': (24, 25), 'down': (26, 27),
          'post_down_join': (27, 28), 'combine': (28, 29)}
GDN = {'gdn': (13, 18), 'gdn_front': (13, 14), 'gdn_rec': (14, 15), 'gdn_out': (15, 18)}
QSA = {'qsa': (13, 18), 'qsa_front': (13, 66), 'qsa_select': (66, 67),
       'qsa_prepare': (67, 16), 'qsa_attn': (16, 17), 'qsa_gate_pack': (17, 69),
       'qsa_out': (69, 18)}


def insert(table, key, value):
    require(key not in table, f'duplicate {key}')
    table[key] = value


def inventory(path):
    with path.open() as f:
        requests = read(f)
    require(len(requests) in (2, 5), 'expected cold seed, warm T1 and optional T4/6/8')
    seen, warm, samples = Counter(), Counter(), {}
    for i, (batch, width) in enumerate(zip(requests, (1, 1, 4, 6, 8))):
        rows = reconcile(batch, 0)
        pos = batch[0][0]
        require(pos == 104362 and (not i or len(rows) >= 25), 'prompt or sample coverage')
        for j, (t, _, delta, *_) in enumerate(rows):
            require(t == (width if j else 1), 'unexpected verified width')
            seen[t] += 1
            if i:
                warm[t] += 1
                if warm[t] <= 24:
                    samples[sum(seen.values())] = t, pos
            pos += delta
    return seen, warm, samples


def reduce_log(path):
    seen, warm, expected = inventory(path)
    cards = [defaultdict(list) for _ in range(4)]
    with path.open() as f:
        for line in f:
            if not line.startswith('Q4PHASE '):
                continue
            _, kind, *items = line.split()
            require(kind in ('meta', 'complete', 'width', 'cal', 'sample', 'rx'), 'observer error')
            r = {k: int(v) for k, v in (x.split('=') for x in items)}
            require(0 <= r['gpu'] < 4, 'owner')
            cards[r['gpu']][kind].append(r)
    out = {}
    for gpu, card in enumerate(cards):
        meta, = card['meta']
        end, = card['complete']
        require(meta['version'] == 9 and meta['warm_only'] == 1 and meta['limit'] == 24 and
                meta['windows'] == sum(seen.values()) and not meta['dropped'] and not end['dropped'] and
                end['count'] == meta['count'] == len(card['sample']), 'incomplete phase records')
        require(sorted(x['T'] for x in card['width']) == list(range(1, 9)), 'width inventory')
        for r in card['width']:
            t = r['T']
            require((r['seen'], r['eligible'], r['sampled']) == (seen[t], warm[t], min(24, warm[t])), 'width census')
        khz = meta['nominal_khz']
        require(khz > 0, 'clock rate')
        us = 1000 / khz
        events, rx = {}, {}
        for kind in ('sample', 'rx'):
            for r in card[kind]:
                w, t, row = r['window'], r['T'], r['row']
                require(expected[w] == (t, r['pos']), 'position or window mismatch')
                if kind == 'sample' and (r['phase'] in (0, 5) or 40 <= r['phase'] <= 44):
                    continue
                require(r['n'] == min(t, 2) and 0 <= row < t and not row % 2, 'group geometry')
                if kind == 'rx':
                    insert(rx, (w, row, r['visit']), r)
                elif r['phase'] != 1:
                    insert(events, (w, row, r['layer'], r['phase']), r['tick'])
        by_width = defaultdict(lambda: defaultdict(list))
        for w, (t, _) in expected.items():
            totals = Counter()
            for row in range(0, t, 2):
                for layer, owner in enumerate(OWNER):
                    if owner != gpu:
                        continue
                    if layer % 4 == 3:
                        # Both paths stamp the same boundaries, in different order for fused projections.
                        begin, end = (events[w, row, layer, p] for p in (13, 18))
                        require(all(begin <= events[w, row, layer, p] <= end for p in range(60, 70)),
                                'missing or misplaced QSA marker')
                    for name, (a, b) in (COMMON | (QSA if layer % 4 == 3 else GDN)).items():
                        dt = events[w, row, layer, b] - events[w, row, layer, a]
                        require(dt >= 0, f'reversed {name}')
                        totals[name] += dt
                for visit in range(gpu, len(CUTS)-1, 4):
                    if visit:
                        x = rx.pop((w, row, visit))
                        start = events[w, row, visit, 8]
                        done = events[w, row, visit, 2]
                        require(start <= x['entered'] <= x['first'] <= x['last'] <= done and
                                0 <= x['longest'] <= x['last'] - x['entered'] and
                                x['ctas'] == min(t, 2)*10, 'invalid receive bracket')
                        totals['rx_longest_cta_wait'] += x['longest']
                        totals['rx_including_copy'] += done - start
                    if visit < 15:
                        publish = events[w, row, visit, 4] - events[w, row, visit, 3]
                        require(publish >= 0, 'reversed publish')
                        totals['publish'] += publish
            for name, ticks in totals.items():
                by_width[t][name].append(ticks * us)
        require(not rx, 'unmatched receive')
        out[gpu] = dict(khz=khz, shared_fork=meta['shared_fork'],
                        widths={t: {name: quantiles(v) for name, v in values.items()}
                                for t, values in by_width.items()})
    return {'units': 'us per owner per window, p10/p50/p90/p99, nested and overlapping', 'cards': out}


if __name__ == '__main__':
    print(json.dumps(reduce_log(Path(sys.argv[1])), indent=2))
