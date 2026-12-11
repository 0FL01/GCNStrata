#!/usr/bin/env python3
"""Read the existing Q4PHASE observer for a complete head-EP4 owner.

This is a component receipt, not the PP4 adaptive/AgentOps reader. Partitions
are per-owner elapsed intervals; transport spans include dependency waiting.
Nested expert seams and maximum-owner service spans are diagnostics only.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import statistics

from adaptive_phase_trace import parse
from phase_clock import Clock, require


def mean_bounds(rows):
    require(bool(rows), 'empty interval population')
    return [statistics.fmean(r[i] for r in rows) for i in (0, 1)]


def expected_sequence(gpu):
    result = [(-1, 0)]
    for layer in range(40):
        result.extend((layer, p) for p in
                      (10, 11, 12, 13, 3, 4, 18, 19, 20, 21, 22, 23,
                       24, 25, 26, 27, 28, 29, 30))
    if gpu == 3:
        result.extend([(-1, 40), (-1, 44)])
    result.append((-1, 5))
    return result


def analyze(text, minimum):
    owners = {}
    for line in text.splitlines():
        if not line.startswith('Q4PHASE_OWNER '):
            continue
        fields = dict(x.split('=', 1) for x in line.split()[1:])
        gpu = int(fields.pop('gpu'))
        require(gpu in range(4) and gpu not in owners, 'unique full40 owner')
        require(fields.get('ownership') == 'head_ep4_all40' and
                fields.get('layer_lo') == '0' and fields.get('layer_hi') == '40' and
                fields.get('routed_scope') == 'plan_quant_gu_hidden_down_weighted',
                'full40 ownership and routed scope marker required')
        owners[gpu] = fields
    require(set(owners) == set(range(4)) and
            len({o['math'] for o in owners.values()}) == 1, 'four matching owners')
    require(len({o.get('transport', 'baseline') for o in owners.values()}) == 1 and
            len({o.get('hc_check', '0') for o in owners.values()}) == 1,
            'matching transport and HC selector scope')
    compact_flags = {o.get('compact_routed', '0') for o in owners.values()}
    require(compact_flags in ({'0'}, {'1'}), 'matching compact routed schedule')
    data = parse(text)
    windows, clocks, route_ids, widths = {}, {}, {}, {}
    for gpu, d in data.items():
        require(len(d['meta']) == len(d['complete']) == 1, 'unique complete observer')
        meta, footer = d['meta'][0], d['complete'][0]
        require(meta['version'] == 5 and meta['shared_fork'] == 0 and
                meta['capacity'] == 32768 and meta['limit'] == 48 and
                meta['dropped'] == footer['dropped'] == 0 and
                meta['count'] == footer['count'] == len(d['sample']) <= meta['capacity'], 'observer census')
        clocks[gpu] = Clock(d['cal'], meta['nominal_khz'], meta['resolution_ns'])
        require(len(d['width']) == 8 and
                {w['T'] for w in d['width']} == set(range(1, 9)), 'width inventory')
        widths[gpu] = {w['T']: w for w in d['width']}
        require(sum(w['seen'] for w in d['width']) == meta['windows'], 'window census')
        grouped = defaultdict(list)
        for sample in d['sample']:
            clocks[gpu].bounds(sample['tick'])
            grouped[sample['window']].append(sample)
        require(list(grouped) == sorted(grouped), 'ordered windows')
        windows[gpu] = {}
        for window, rows in grouped.items():
            require([(r['layer'], r['phase']) for r in rows] == expected_sequence(gpu),
                    'complete ordered full40 phase sequence')
            require(len({(r['pos'], r['T']) for r in rows}) == 1 and
                    rows[0]['T'] in (2, 3) and
                    all(a['tick'] < b['tick'] for a, b in zip(rows, rows[1:])),
                    'phase identity and monotonic clock')
            windows[gpu][window] = (rows[0]['T'], rows[0]['pos'],
                                   {(r['layer'], r['phase']): r['tick'] for r in rows})
        for t in (2, 3):
            count = sum(x[0] == t for x in windows[gpu].values())
            require(count >= minimum and count == widths[gpu][t]['sampled'] ==
                    min(48, widths[gpu][t]['eligible']), 'sample coverage')
        ids = {}
        for row in d['ids']:
            key = row['window'], row['layer']
            require(key not in ids, 'duplicate routing snapshot')
            require(row['window'] in windows[gpu] and
                    (row['T'], row['pos']) == windows[gpu][row['window']][:2],
                    'routing snapshot window identity')
            active = [row['i'+str(i)] for i in range(row['T']*8)]
            require(all(0 <= x < 256 for x in active) and
                    all(len(set(active[i:i+8])) == 8 for i in range(0, len(active), 8)),
                    'valid actual top8 routing')
            ids[key] = active
        require(set(ids) == {(w, l) for w in windows[gpu] for l in range(40)},
                'all40 routing coverage')
        route_keys = [(row['window'], row['layer']) for row in d['route']]
        require(len(route_keys) == len(set(route_keys)) and set(route_keys) == set(ids),
                'unique complete routing census coverage')
        for row in d['route']:
            require((row['T'], row['pos']) == windows[gpu][row['window']][:2],
                    'routing census window identity')
            active = ids[row['window'], row['layer']]
            require(all(row['c'+str(i)] == sum(x % 4 == i for x in active) and
                        row['d'+str(i)] == len({x for x in active if x % 4 == i})
                        for i in range(4)), 'routing census differs from IDs')
        route_ids[gpu] = ids
    require(all(widths[g] == widths[0] and set(windows[g]) == set(windows[0]) and
                route_ids[g] == route_ids[0] for g in range(4)), 'replicated rank census/routing')
    result = {'schema': 'head_ep4_component_phase_v1', 'math': owners[0]['math'],
              'transport': owners[0].get('transport', 'baseline'),
              'hc_check': owners[0].get('hc_check', '0') == '1',
              'compact_routed': compact_flags == {'1'},
              'source_log_sha256': hashlib.sha256(text.encode()).hexdigest(),
              'instrumented': True, 'clean_speed_qualified': False,
              'scopes': {'partition': 'per-owner exclusive elapsed intervals',
                         'exchange': 'includes predecessor/peer waiting; not isolated wire time',
                         'expert_seams': 'nested diagnostics, never added to expert total'},
              'clocks': {g: c.report for g, c in clocks.items()}, 'widths': {}}
    for t in (2, 3):
        selected = [w for w, x in windows[0].items() if x[0] == t]
        report = {'windows': len(selected), 'positions': sorted({windows[0][w][1] for w in selected}),
                  'owners': {}, 'global_envelope_ms': [], 'layers': []}
        layer_service = defaultdict(lambda: defaultdict(list))
        for gpu in range(4):
            per = defaultdict(list)
            for w in selected:
                tt, pos, p = windows[gpu][w]
                require((tt, pos) == windows[0][w][:2], 'cross-rank window identity')
                tick = defaultdict(int)
                for l in range(40):
                    tick['hc'] += p[l, 12]-p[l, 11]+p[l, 20]-p[l, 19]
                    tick['qsa_compute' if l % 4 == 3 else 'gdn_compute'] += p[l, 3]-p[l, 13]
                    for name, a, b in [('mixer_exchange', 3, 4), ('router', 20, 21),
                                       ('shared', 22, 23), ('experts', 24, 27),
                                       ('routed_exchange', 27, 28), ('combine', 28, 29)]:
                        tick[name] += p[l, b]-p[l, a]
                    for name, a, b in [('plan_quant_gu', 24, 25), ('hidden', 25, 26),
                                       ('down_weighted', 26, 27), ('mixer_compute', 13, 3),
                                       ('experts', 24, 27), ('mixer_exchange', 3, 4),
                                       ('routed_exchange', 27, 28)]:
                        layer_service[l][name+':'+str(gpu)].append(clocks[gpu].duration(p[l, a], p[l, b]))
                tick['head'] = p[-1, 44]-p[-1, 40] if gpu == 3 else 0
                total = p[-1, 5]-p[-1, 0]
                tick['other'] = total-sum(tick.values())
                require(tick['other'] >= 0, 'exclusive partition overflow')
                tick['body'] = total
                for name, value in tick.items():
                    per[name].append(clocks[gpu].duration(0, value))
            report['owners'][gpu] = {name: mean_bounds(rows) for name, rows in per.items()}
        for w in selected:
            start = [clocks[g].bounds(windows[g][w][2][-1, 0]) for g in range(4)]
            end = [clocks[g].bounds(windows[g][w][2][-1, 5]) for g in range(4)]
            report['global_envelope_ms'].append([
                float((max(x[0] for x in end)-min(x[1] for x in start))/1000000),
                float((max(x[1] for x in end)-min(x[0] for x in start))/1000000)])
        report['global_envelope_ms'] = mean_bounds(report['global_envelope_ms'])
        for l in range(40):
            routes = [route_ids[0][w, l] for w in selected]
            report['layers'].append({'layer': l, 'kind': 'qsa' if l % 4 == 3 else 'gdn',
                'owner_ms': {name: mean_bounds(rows) for name, rows in layer_service[l].items()},
                'local_unique_mean': [statistics.fmean(len({x for x in ids if x % 4 == g}) for ids in routes) for g in range(4)],
                'local_entries_mean': [statistics.fmean(sum(x % 4 == g for x in ids) for ids in routes) for g in range(4)]})
        # Across layer × window × owner, not a population of distinct
        # prompts. A striding row covers any group above the grid size.
        grid_rows = {2: 8, 3: 12}[t]
        count = [len({x for x in route_ids[0][w, l] if x % 4 == g})
                 for w in selected for l in range(40) for g in range(4)]
        report['compact_grid_model'] = {
            'baseline_rows': t*8, 'compact_rows': grid_rows,
            'owner_layer_windows': len(count), 'groups_histogram': dict(sorted(Counter(count).items())),
            'mean_groups': statistics.fmean(count), 'max_groups': max(count),
            'owner_layer_windows_above_compact_grid': sum(x > grid_rows for x in count),
        }
        result['widths'][t] = report
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('--minimum-windows', type=int, default=4)
    args = parser.parse_args()
    require(args.minimum_windows > 0, 'positive minimum windows')
    print(json.dumps(analyze(args.log.read_text(), args.minimum_windows), indent=2))
