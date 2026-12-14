"""Paired T1 diagnostic with separate off/on V9 observers: use the same native ELF and prompt in each arm."""
from collections import Counter
from statistics import median
import re
import time

import field_phase as phase
import full_gdn_state as full
import native_protocol as q
from window_service import quantiles, read, reconcile, require

ARMS = ('control', 'candidate', 'phase_off', 'phase')
WIDTHS = (1, 1)
GUARDS = (4, 6, 8)
OBSERVED = ('phase_off', 'phase')
ENABLED = ('candidate', 'phase')


def environment(mode):
    require(mode in ARMS, 'unexpected arm')
    on = str(int(mode in ENABLED))
    flags = dict(STRATA_NUMERIC_WINDOWS='1', STRATA_FIELD_1468='1',
                 STRATA_STATE_HASH='1', STRATA_STATE_HASH_ALL_OWNERS='1',
                 STRATA_STATE_HASH_GDN_FULL='1', STRATA_SWIFT_TOPK_LONG='1', STRATA_QSA_OCTET='1',
                 STRATA_QSA_T1=on, STRATA_QSA_FRONT='1', STRATA_Q4_INDEX512='1',
                 STRATA_Q4_Q8_POLICY='1', STRATA_SWIFT_ROPE2='1', STRATA_GFX906_QSA_ROW='1')
    if mode in OBSERVED:
        flags.update(STRATA_Q4_PHASE_TRACE='1', STRATA_Q4_PHASE_TRACE_WARM_ONLY='1')
    return flags


def request(native, ids, index):
    require(len(ids) == 104363, 'review length')
    cap = 1536 if index else 1
    line = q.native_request_line(ids, cap, 1, None)
    old = 'temperature=0 top_k=1 top_p=1 seed=1234'
    require(line.count(old) == 1, 'sampling format')
    line = line.replace(old, 'temperature=1 top_k=20 top_p=0.95 seed=42')
    observer = full.Observer('1')
    until = time.monotonic() + 480

    def take():
        item = native.take(until)
        observer.feed(item[1])
        return item

    start = time.monotonic_ns()
    native.send(line)
    row = observer.finish(q.receive(take, native.send, ids, cap, 'review', True, started=start))
    require(row['generated'] == cap and row['finish'] == 'length', 'incomplete review')
    require(row['reused'] == (104359 if index else 0), 'unexpected cache frontier')
    return row


def activation(path, mode, widths=WIDTHS):
    require(mode in ARMS and widths in (WIDTHS, WIDTHS + GUARDS), 'arm or width plan')
    dispatch, captures, octet = set(), set(), set()
    layers, front, rope, rows = set(), set(), set(), set()
    marked = sampled = False
    with path.open() as stream:
        for line in stream:
            if line.startswith('FIELD_DISPATCH '):
                f = q.fields(line)
                dispatch.add((f['op'], int(f['owner']), int(f['n'])))
            elif line.startswith('QSA_LONG capture '):
                f = q.fields(line)
                require(int(f['scratch']) >= 9216, 'long workspace')
                captures.add((int(f['owner']), int(f['T'])))
            elif line.startswith('QSA_OCTET dispatch '):
                f = q.fields(line)
                octet.add((int(f['nq']), int(f['group'])))
            elif line.startswith('FIELD_ONE '):
                f = q.fields(line)
                require(all(f[k] == str(int(mode in ENABLED)) for k in ('front', 'rope', 'row_requested')),
                        'T1 graph took wrong path')
                layers.add((int(f['owner']), int(f['layer'])))
            elif line.startswith(('QSA_FRONT capture ', 'SWIFT_ROPE2 capture ')):
                f = q.fields(line)
                if line.startswith('QSA_FRONT'):
                    require(f['qkv'] == f['index'] == f['gate'] == '1', 'incomplete front')
                if f['T'] == '1':
                    require(f['groups'] == '1', 'bad T1 groups')
                    (front if line.startswith('QSA_FRONT') else rope).add(int(f['dev']))
            elif line.startswith('strata qsa: STRATA_GFX906_QSA_ROW=1 active '):
                m = re.search(r'device(\d+) G8 INT8 nq=1 ', line)
                if m:
                    rows.add(int(m[1]))
            elif line.startswith('SAMPLE_TP4 enabled '):
                require(line.strip() == 'SAMPLE_TP4 enabled audit=0 k=20', 'wrong TP4 sampler')
                sampled = True
            elif line.startswith('Q4PHASE '):
                marked = True
    require(sampled and marked == (mode in OBSERVED), 'missing TP4 or unexpected observer activation')
    owners = set(range(4))
    require(layers == {(phase.OWNER[l], l) for l in range(3, 40, 4)}, 'T1 layer coverage')
    require(front == rope == rows == (owners if mode in ENABLED else set()), 'T1 dispatch coverage')
    require({(d, t) for d in owners for t in widths} <= captures, 'long graph coverage')
    sizes = {min(2, t) for t in widths}
    require({(n, n) for n in sizes} <= octet, 'missing octet geometry')
    require({(op, d, n) for op in ('long', 'octet') for d in owners for n in sizes} <= dispatch,
            'missing long or octet dispatch')
    return dict(graph_captures=sorted(captures), dispatch=sorted(dispatch), octet=sorted(octet), marked=marked,
                layers=sorted(layers), front=sorted(front), rope=sorted(rope), rows=sorted(rows), sampled=sampled)


def timing(rows):
    result = {'n': len(rows)}
    for key, values in [('wall', [x[3] for x in rows]), ('verify', [x[4] for x in rows]),
                        ('commit', [x[5] for x in rows]), ('draft', [x[6] for x in rows]),
                        ('verify_commit', [x[4]+x[5] for x in rows])]:
        result[key] = dict(p10=quantiles(values)[0], median=median(values), total=sum(values))
    return result


def summarize(path, mode, requests, reference, sha, widths=WIDTHS):
    phase.inventory(path)
    with path.open() as stream:
        batches = read(stream)
    require(len(requests) == len(batches) == len(widths), 'request count')
    rows = []
    for i, (r, batch, t) in enumerate(zip(requests, batches, widths)):
        spans = reconcile(batch, 0)
        require(batch[0][3:6] == (r['generated'], r['accept'], r['offered']) and
                abs(batch[0][-1] - r['tg_ms'] * 1000) < 1100, 'native totals')
        trajectory = [x[:3] for x in spans]
        if mode == 'control':
            reference.append((r, trajectory))
        else:
            control, expected = reference[i]
            q.compare(control, r)  # includes exact token list, cache counts and committed owner state
            require(full.compare(control, r), 'missing canonical layer state')
            require(expected == trajectory, 'width/accept/emission sequence mismatch')
        if not i:
            continue
        rows.append(dict(mode=mode, T=t, sha=sha, generated=r['generated'], decoded=r['tg_ms'],
                         prefill=r['pp_ms'], tps=r['tg_tps'], reuse=r['reused'], read=r['read_n'],
                         accepted=r['accept'], offered=r['offered'], windows=len(spans),
                         widths=dict(Counter(x[0] for x in spans)), accepts=dict(Counter(x[1] for x in spans)),
                         steady_us=timing(spans[1:-1]), after_anchor_us=timing(spans[1:]),
                         observed_slice_us=timing(spans[:24] if t == 1 else spans[1:25])))
    return rows
