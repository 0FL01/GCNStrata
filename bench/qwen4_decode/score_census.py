"""CPU-only all-frontier join and scheduling bound. No inference imports."""
import json
import math
import os
import struct
import sys
from pathlib import Path

ROW = struct.Struct('<qii7i112i112f')
LIVE = struct.Struct('<qqq7i')
WIDTHS = range(1, 9)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def requests(arm):
    return [json.loads(line) for line in (arm/'requests.private.jsonl').read_text().splitlines()]


def timings(r):
    w = r['diagnostics']['widths']
    counts, means = w['noninitial_counts'], w['verify_commit_mean_ms']
    need(len(counts) == len(means) == 8 and all(n >= 0 and (not n or m > 0) for n, m in zip(counts, means)),
         'invalid width measurements')
    return counts, means


def matched(a, b):
    keys = ('case', 'input_sha256', 'request_sha256', 'cap', 'tokens', 'finish', 'prompt', 'reused', 'read_n', 'n')
    need(len(a) == len(b) == 4 and all(x[k] == y[k] for x, y in zip(a, b) for k in keys),
         'matched trajectory, prefix or request count differs')


def join(root):
    clean, diagnostic = requests(root/'clean'), requests(root/'census')
    matched(clean, diagnostic)
    with (root/'census/anchors.private.bin').open('rb') as raw, (root/'census/proposals.private.bin').open('rb') as live:
        joined = []
        for idx, (ref, obs) in enumerate(zip(clean, diagnostic)):
            y = ref['tokens']
            count, = struct.unpack('<q', raw.read(8))
            need(count == len(y)-1 == ref['generated']-1 == obs['generated']-1, 'incomplete request')
            anchors = []
            for i in range(count):
                values = ROW.unpack(raw.read(ROW.size))
                p, token, width = values[:3]
                if width:
                    need(LIVE.unpack(live.read(LIVE.size)) == (p, token, 8, *values[3:10]), 'live B8 record differs')
                anchors.append(dict(p=p, anchor=token, width=width, proposal=values[3:10],
                                    top_ids=values[10:122], unary=values[122:]))
            counts, means = timings(ref)
            d = ref['diagnostics']['dflash']
            need(sum(counts) == d['asks'] == d['windows']-1, 'unexpected clean ask count')
            joined.append(dict(index=idx, n=ref['n'], tokens=y, anchors=anchors, generated=len(y),
                               observed_counts=timings(obs)[0], clean_counts=counts, clean_mean_ms=means,
                               ask_ms=d['ask_mean_ms'], tg_ms=ref['tg_ms']))
        need(not raw.read(1) and not live.read(1), 'unmatched trailing records')
    extra = {}
    for t in WIDTHS:
        if not any(r['clean_counts'][t-1] for r in joined[1:]) and (root/f'fixed{t}').exists():
            rows = requests(root/f'fixed{t}')
            matched(clean, rows)
            extra[str(t)] = [timings(r) for r in rows[1:]]
    data = dict(version=1, requests=joined, supplemental=extra)
    for r in joined:
        validate(r)
    with (root/'joined.private.json').open('x') as out:
        json.dump(data, out, allow_nan=False, separators=(',', ':'))
    return data


def advance(y, i, a, t):
    # The pending anchor is already emitted. A mismatch emits a correction;
    # a full match emits a bonus. Neither may pass the recorded STOP/cap.
    k = 1
    while k < t and i+k < len(y)-1 and a['proposal'][k-1] == y[i+k]:
        k += 1
    return k


def validate(r):
    y, anchors = r['tokens'], r['anchors']
    need(len(anchors)+1 == len(y) == r['generated'] and len(y) > 1, 'missing positions')
    counts = [0]*8
    next_live = 0
    for i, a in enumerate(anchors):
        t = a['width']
        need(a['p'] == r['n']+i and a['anchor'] == y[i] and 0 <= t <= 8 and bool(t) == (i == next_live),
             'position, live width or anchor mismatch')
        need(len(a['proposal']) == 7 and len(a['top_ids']) == len(a['unary']) == 112 and
             all(math.isfinite(x) for x in a['unary']) and all(0 <= x < 248320 for x in a['top_ids']) and
             all(x in a['top_ids'][16*j:16*j+16] for j, x in enumerate(a['proposal'])), 'invalid B8 candidates')
        if t:
            counts[t-1] += 1
            next_live += advance(y, i, a, t)
    need(next_live == len(anchors) and counts == r['observed_counts'], 'live segmentation differs')


def plan(r, costs, fixed=None):
    """Return minimum ms and path of (zero-based output index, width, new outputs)."""
    anchors, y = r['anchors'], r['tokens']
    dp = [0.]*(len(anchors)+1)
    path = [None]*len(anchors)
    for i in reversed(range(len(anchors))):
        a = anchors[i]
        if fixed == 'actual' and not a['width']:
            continue
        options = costs if fixed is None else [a['width'] if fixed == 'actual' else fixed]
        dp[i], t, k = min((costs[t]+dp[i+k], t, k) for t in options for k in [advance(y, i, a, t)])
        path[i] = (i, t, k)
    i, steps = 0, []
    while i < len(anchors):
        steps.append(path[i])
        i += path[i][2]
    return dp[0], steps


def score(data):
    rows = data['requests']
    need(data['version'] == 1 and [r['index'] for r in rows] == list(range(4)), 'wrong matched request set')
    for r in rows:
        validate(r)
    warm = rows[1:]
    target, samples = {}, {}
    for t in WIDTHS:
        pairs = [(r['clean_counts'], r['clean_mean_ms']) for r in warm]
        if not sum(c[t-1] for c, m in pairs):
            pairs = data['supplemental'].get(str(t), [])
        n = sum(c[t-1] for c, m in pairs)
        if n:
            samples[t] = n
            target[t] = sum(c[t-1]*m[t-1] for c, m in pairs)/n
            need(math.isfinite(target[t]) and target[t] > 0, 'invalid calibration')
    missing = sorted(set(WIDTHS)-target.keys())
    generated = sum(r['generated'] for r in warm)
    clean = sum(r['tg_ms'] for r in warm)
    ask = sum(r['ask_ms']*sum(r['clean_counts']) for r in warm)/sum(sum(r['clean_counts']) for r in warm)
    # Keep initial window, context feed, emission overhead and unpriced host time
    # as a single invariant residual. Pooling reproduces clean elapsed time exactly.
    costs = {t: ms+ask for t, ms in target.items()}
    residual = clean-sum(r['clean_counts'][t-1]*ms for r in warm for t, ms in costs.items())
    need(residual >= 0 and ask > 0, 'inconsistent clean timing budget')
    summary = dict(generated=generated, clean_ms=clean, clean_tps=1000*generated/clean, target_ms=target,
                   samples=samples, supplemental=list(data['supplemental']), missing_widths=missing,
                   ask_ms=ask, residual_ms=residual, strategies={})
    for mode in [*target, 'actual', None]:
        if mode == 'actual' and any(r['observed_counts'][t-1] for r in warm for t in missing):
            raise ValueError('uncalibrated actual width')
        runs = [plan(r, costs, mode) for r in warm]
        ms = residual+sum(x for x, _ in runs)
        hist = [0]*8
        for _, steps in runs:
            for _, t, _ in steps:
                hist[t-1] += 1
        label = ('dp_restricted' if missing else 'dp') if mode is None else str(mode)
        summary['strategies'][label] = dict(ms=ms, tps=1000*generated/ms, counts=hist, gap_to_200_ms=ms-5*generated)
    return summary


if __name__ == '__main__':
    os.umask(0o077)
    path = Path(sys.argv[1])
    print(json.dumps(score(join(path) if path.is_dir() else json.loads(path.read_bytes())), indent=2))
