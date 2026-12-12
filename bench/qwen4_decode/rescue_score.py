#!/usr/bin/env python3
"""CPU-only, aggregate-only R7 shadow census. Never pass labels to the drafter."""
import collections
import json
import math
from pathlib import Path
import struct
import sys

RECORD = struct.Struct('<4q2d14i112i112f')


def need(ok, message):
    if not ok:
        raise ValueError(message)


def prefix(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def decode(record):
    p, anchor, width, depth, ask, shadow = record[:6]
    base, alt, ids, logits = record[6:13], record[13:20], record[20:132], record[132:]
    need(1 <= width <= 8 and all(0 <= i < 248320 for i in (*ids, *alt)), 'invalid candidate')
    need(all(math.isfinite(x) for x in (*logits, ask, shadow)) and min(ask, shadow) > 0, 'nonfinite or missing cost')
    ranks, margins, other = [], [], []
    for i, token in enumerate(base):
        start = i * 16
        row = dict(zip(ids[start:start+16], logits[start:start+16]))
        need(len(row) == 16 and token in row, 'bad unary row')
        order = sorted(row, key=row.get, reverse=True)
        best = next(x for x in order if x != token)
        margins.append(struct.unpack('<f', struct.pack('<f', row[token] - row[best]))[0])
        ranks.append(order)
        other.append(best)
    expected = 2 if width >= 3 and margins[1] < margins[0] else 1
    need(depth == expected and alt[:depth] == base[:depth-1] + (other[depth-1],), 'noncausal shadow choice')
    return p, anchor, width, depth, ask, shadow, base, alt, ranks, margins[depth-1], other


def joined(row, records):
    y = row['tokens']
    diag = row['diagnostics']
    d, w = diag['dflash'], diag['widths']
    need(w['cost_mode'] == 'micro4-median' and d['capacity'] == 0 and d['asks'] == d['windows']-1,
         'expected live adaptive MICRO')
    blocks = [decode(next(records)) for _ in range(d['asks'])]
    widths = [b[2] for b in blocks]
    need([widths.count(t) for t in range(1, 9)] == w['noninitial_counts'] and
         sum(t-1 for t in widths) == row['offered'] and len(y) == row['generated'], 'width accounting')
    accepted = pos = 0
    result = []
    for i, (p, anchor, t, depth, ask, shadow, base, alt, ranks, margin, other) in enumerate(blocks):
        need(p == row['n']+pos and pos < len(y)-1 and y[pos] == anchor, 'anchor mismatch')
        truth = y[pos+1:pos+8]
        k = prefix(base[:t-1], truth)
        if i == len(blocks)-1:
            remaining = len(y)-pos-1
            need(remaining <= t and k >= remaining-1 and remaining-1 <= row['accept']-accepted <= t-1,
                 'terminal mismatch')
            break  # clipped terminal window: no inferred labels
        pos += k+1
        accepted += k
        missed = k < t-1
        rank = (ranks[k].index(truth[k])+1 if truth[k] in ranks[k] else 17) if missed else 0
        hit = missed and depth == k+1 and alt[k] == truth[k]
        s = collections.Counter(windows=1, advance=k+1, miss=int(missed), ask_ms=ask, shadow_ms=shadow,
                                verify_ms=w['verify_commit_mean_ms'][t-1], width=t)
        if missed:
            s['miss_depth_'+str(k+1)] = 1
            s['rank_'+(str(rank) if rank <= 16 else 'outside')] = 1
            s['chosen_depth_correct'] = int(depth == k+1)
            s['oracle_depth_best_other'] = int(other[k] == truth[k])
            s['chosen_depth_top16'] = int(depth == k+1 and rank <= 16)
            s['oracle_depth_best_other_perfect_B8'] = (len(truth)-k) if other[k] == truth[k] else 0
            s['chosen_depth_top16_perfect_B8'] = (len(truth)-k) if depth == k+1 and rank <= 16 else 0
            s['any_depth_top16_perfect_B8'] = (len(truth)-k) if rank <= 16 else 0
            s['oracle_first_reuse_T'] = 1 + prefix(base[k+1:t-1], truth[k+1:])
        if depth < t:
            s['fires'] = 1
            s['extra_rows_T'] = t-depth
            s['extra_rows_B8'] = 8-depth
            s['charged_shadow_ms'] = shadow
        if hit:
            s['hit'] = 1
            s['reuse_T'] = 1 + prefix(base[k+1:t-1], truth[k+1:])
            s['conditioned_T'] = prefix(alt[:t-1], truth)-k
            s['conditioned_B8'] = prefix(alt, truth)-k
            s['perfect_T'] = min(t-1, len(truth))-k
            s['perfect_B8'] = len(truth)-k
        result.append((margin, s))
    return result


def score(rows, clean, examples):
    total = collections.Counter()
    for _, s in examples:
        total.update(s)
    def baseline(arm):
        return 1000 * sum(r['generated'] for r in arm) / sum(r['tg_ms'] for r in arm)
    by_width = {}
    for t in range(1, 9):
        bucket = collections.Counter()
        for _, s in examples:
            if s['width'] == t:
                bucket.update(s)
        if bucket:
            by_width[t] = {k: bucket[k] for k in ('windows', 'advance', 'miss', 'hit', 'conditioned_B8', 'perfect_B8')}
            by_width[t]['verify_commit_mean_ms'] = bucket['verify_ms']/bucket['windows']
    speed = baseline(clean)
    ms = 1000 * total['advance'] / speed
    gates = {}
    for label, limit in [('all', math.inf), ('margin_le_0', 0), ('margin_le_1', 1)]:
        selected = collections.Counter()
        for margin, s in examples:
            if margin <= limit and s['fires']:
                selected.update(s)
        charge = selected['charged_shadow_ms']
        gates[label] = dict(fires=selected['fires'], hits=selected['hit'], ask_ms=charge,
                            gains={k: selected[k] for k in ('reuse_T','conditioned_T','conditioned_B8','perfect_T','perfect_B8')},
                            required_gain_200=0.2*(ms+charge)-total['advance'])
        for cap in ('T', 'B8'):
            gain = selected['conditioned_'+cap]
            extra = selected['extra_rows_'+cap]
            gates[label][cap] = dict(extra_verify_rows=extra,
                break_even_ms_per_row=(gain*1000/speed-charge)/extra if extra else None,
                proxy_tps_by_extra_ms_per_row={cost: 1000*(total['advance']+gain)/(ms+charge+cost*extra)
                                               for cost in (0, 1, 2.3)})
    return dict(clean_tps=speed, diagnostic_tps=baseline(rows), counts=dict(total), by_width=by_width, gates=gates)


def main(root):
    def load(arm):
        return [json.loads(line) for line in (root/arm/'requests.private.jsonl').read_text().splitlines()]
    clean, rows = load('clean'), load('shadow')
    need(len(clean) == len(rows) == 4, 'expected seed and three warm requests')
    records = RECORD.iter_unpack((root/'shadow'/'rescue.private.bin').read_bytes())
    examples = []
    for a, b in zip(clean, rows):
        need(all(a[k] == b[k] for k in ('tokens','finish','input_sha256','request_sha256','read_n','reused','cap')),
             'changed committed trajectory')
        examples.append(joined(b, records))
    need(next(records, None) is None, 'trailing records')
    report = {'scope': 'Fixed anchor gains only, not a rescheduled replay. Rank 17=outside unary top16. '
              'Costs use clean pooled ms/token + measured shadow ask + hypothetical incremental verifier row. '
              'No initial/terminal rescue. Width mean includes commit/emit. No gate fitted on holdout.'}
    for label, indices in [('development',[1,3]), ('held_out_long',[2]), ('warm',[1,2,3])]:
        report[label] = score([rows[i] for i in indices], [clean[i] for i in indices],
                              [x for i in indices for x in examples[i]])
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
