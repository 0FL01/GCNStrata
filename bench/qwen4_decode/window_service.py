"""Reduce a private marked serve log to numeric summaries after exact reconciliation."""
import argparse
import json
from math import ceil
from pathlib import Path
import re


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(log, observer=None):
    batches = []
    for text in log:
        if observer is not None:
            observer.feed(text)
        m = re.search(r'\b(SPAN24|WIN24) ((?:\d+ ){6}\d+)\s*$', text)
        if m is None:
            continue
        data = tuple(map(int, m[2].split()))
        if m[1] == 'SPAN24':
            batches.append((data, []))
        else:
            require(batches, 'orphan span')
            batches[-1][1].append(data)
    return batches


def reconcile(batch):
    (pos, greedy, n, generated, accepted, offered, elapsed), spans = batch
    require(n == len(spans) and n > 0, 'dropped or truncated window trace')
    require(greedy == 1, 'not a greedy AgentOps run')
    rows = []
    prev = last = 0
    for i, (t, a, end, stop, verify, commit, draft) in enumerate(spans):
        require(1 <= t <= 8 and 0 <= a < t and 0 <= end - prev <= a + 1, 'invalid progress')
        require(stop <= elapsed + 1, 'past native wall')
        wall = (elapsed if i + 1 == n else stop) - last
        require(wall >= verify + commit + draft - 2 and wall > 0, 'overlapping spans')
        rows.append((t, a, end-prev, wall, verify, commit, draft))
        prev, last = end, stop
    require(prev == generated and sum(r[3] for r in rows) == elapsed, 'span totals')
    require(sum(r[1] for r in rows) == accepted and sum(r[0]-1 for r in rows) == offered, 'draft totals')
    return rows


def quantiles(a):
    v = sorted(a)
    return [round(v[ceil(p*len(v))-1], 3) for p in (.1, .5, .9, .99)] if v else []


def summary(requests):
    rows = [r for req in requests for r in req]
    g = sum(r[2] for r in rows)
    us = sum(r[3] for r in rows)
    blocks = []
    for req in requests:
        n = dt = 0
        for row in req:
            n += row[2]
            dt += row[3]
            if n >= 128:
                blocks.append(1e6*n/dt)
                n = dt = 0
    noninitial = [r for req in requests for r in req[1:] if r[0] > 1]
    widths = {}
    for t in range(2, 9):
        group = [r for r in noninitial if r[0] == t]
        if group:
            widths[t] = dict(n=len(group), emitted=sum(r[2] for r in group),
                             verify_commit_us=quantiles(r[4]+r[5] for r in group),
                             verify_commit_total_us=sum(r[4]+r[5] for r in group))
    return dict(requests=len(requests), windows=len(rows), generated=g, decode_us=us,
                pooled_tps=1e6*g/us, committed_yield=g/len(rows),
                first_rejections=sum(not r[1] for r in noninitial), first_tested=len(noninitial),
                le1_us=sum(r[3] for r in rows if r[2] <= 1), blocks=len(blocks),
                block_tps=quantiles(blocks), widths=widths)


def report(folder, observer=None):
    with (folder/'server.log').open(errors='replace') as f:
        spans = iter(read(f, observer))
    run = json.loads((folder/'run/run.json').read_text())
    result = {'quantiles': 'nearest rank p10/p50/p90/p99; complete >=128-token blocks per request'}
    solved, failed = [], []
    for task in run['results']:
        rows = []
        for turn in task['turns']:
            # A reasoning-budget wrap issues a second GEN under one HTTP
            # request. Match all three integer counters and additive wall.
            totals = [0, 0, 0, 0]
            calls = 0
            while calls == 0 or totals[0] < turn['engine_generated']:
                batch = next(spans)
                rows.append(reconcile(batch))
                if observer is not None:
                    observer.add(batch[0], rows[-1])
                totals = [x+y for x, y in zip(totals, batch[0][3:])]
                calls += 1
            require(totals[:3] == [turn[k] for k in (
                'engine_generated', 'draft_accepted', 'draft_offered')], 'usage mismatch')
            require(abs(turn['decode_ms']*1000 - totals[3]) <= calls*51, 'wall mismatch')
        result[task['task_id']] = dict(status=task['status'], **summary(rows))
        (solved if task['status'] == 'success' else failed).extend(rows)
    require(next(spans, None) is None, 'unpaired requests')
    if observer is not None:
        return observer.summary()
    for name, group in [('solved', solved), ('failed', failed)]:
        if group:
            result[name] = summary(group)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    print(json.dumps(report(parser.parse_args().folder), indent=2))
