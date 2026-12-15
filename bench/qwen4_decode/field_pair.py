"""Three-arm Field24 review diagnostic: use the same native ELF and prompt in each arm."""
from collections import Counter
from statistics import median
import time

import field_phase as phase
import full_gdn_state as full
import native_protocol as q
from window_service import quantiles, read, reconcile, require

ARMS = ('control', 'candidate', 'phase')
WIDTHS = (1, 1, 4, 6, 8)


def environment(mode):
    require(mode in ARMS, 'unexpected arm')
    on = '0' if mode == 'control' else '1'
    flags = dict(STRATA_NUMERIC_WINDOWS='1', STRATA_FIELD_1468='1',
                 STRATA_STATE_HASH='1', STRATA_STATE_HASH_ALL_OWNERS='1',
                 STRATA_STATE_HASH_GDN_FULL='1', STRATA_SWIFT_TOPK_LONG=on, STRATA_QSA_OCTET=on)
    if mode == 'phase':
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


def activation(path, mode):
    dispatch, captures, octet = set(), set(), set()
    marked = False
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
            elif line.startswith('Q4PHASE '):
                marked = True
    require(marked == (mode == 'phase'), 'unexpected observer activation')
    if mode == 'control':
        require(not (captures or octet or dispatch), 'candidate path in control')
    else:
        require({(d, t) for d in range(4) for t in (*WIDTHS, 3)} <= captures, 'long graph coverage')
        require({(1, 1), (3, 1), (4, 2), (6, 2), (8, 2)} <= octet, 'missing octet geometry')
        require(dispatch == {(op, d, n) for op in ('long', 'octet') for d in range(4) for n in (1, 3, 4, 6, 8)},
                'missing long or octet dispatch')
    return dict(graph_captures=sorted(captures), dispatch=sorted(dispatch), octet=sorted(octet), marked=marked)


def timing(rows):
    result = {'n': len(rows)}
    for key, values in [('wall', [x[3] for x in rows]), ('verify', [x[4] for x in rows]),
                        ('commit', [x[5] for x in rows]), ('draft', [x[6] for x in rows]),
                        ('verify_commit', [x[4]+x[5] for x in rows])]:
        result[key] = dict(p10=quantiles(values)[0], median=median(values), total=sum(values))
    return result


def summarize(path, mode, requests, reference, sha):
    phase.inventory(path)
    with path.open() as stream:
        batches = read(stream)
    require(len(requests) == len(batches) == 5, 'request count')
    rows = []
    for i, (r, batch, t) in enumerate(zip(requests, batches, WIDTHS)):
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
