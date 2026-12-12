"""One fixed epoch, two fixed arms. Reproduce external donors README #2, seed 1601."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path('/home/radneon/strata-rd/swift17-strict')
PILOT = ROOT.parent/'swift16-hidden'
CODE = 'cc12c99682038c52e9b1c29cac22099cf220789d273edc021d0c8935a65555bb'
TRAIN = {'pilot/hidden.bin': 'a0fa020640ec80fe01fef862fc43c57ed1415d08905e3c75757891ba7cd52bd0',
         'pilot/asks.bin': '7cf195d0b79c4394f7a991fc3d64111dbbcd5e9c0adb5aec8ba1ce2c08e19e12',
         'arm/requests.private.jsonl': '23378156e89e18951cb9c6635c662120508b376d20634a43baa53718353f385e'}
assert __debug__ and hashlib.sha256((PILOT/'swift16_hidden.py').read_bytes()).hexdigest() == CODE
sys.path.insert(0, str(PILOT))
import swift16_hidden as r


def export(m):
    return b''.join(a.astype('<f4').tobytes() for a in (m['mean'], m['inv'], m['down'].T, m['depth'], m['up']))


def train():
    os.umask(0o077)
    assert Path.cwd() == ROOT and os.environ['OPENBLAS_NUM_THREADS'] == '2'
    dest = ROOT/'frozen'
    assert not dest.exists() and not (ROOT/'fresh.private.jsonl').exists()
    for key, sha in TRAIN.items():
        assert r.sha(PILOT/'train'/key) == sha
    tape, gold, req, rows = r.read('train')
    val = [i for i, x in enumerate(rows) if x['family'] in ('bookstore', 'melody')]
    r.disjoint([x for i, x in enumerate(rows) if i not in val], [rows[i] for i in val])
    valid = np.isin(req, val)
    fit = np.flatnonzero(~valid[:, None] & (gold >= 0))
    tv, gv = tape[valid], gold[valid]
    assert len(rows) == 96 and len(val) == 16 and len(fit) == 61489 and len(tv) == 1786
    data = r.head()
    # Detached gold transition only where both endpoints exist in the recorded shortlist.
    edge = np.zeros_like(tape['u'])
    strict = np.zeros_like(gold, bool)
    i, t = np.divmod(fit, 7)
    hits = tape['ids'][i, t] == gold[i, t, None]
    prev = tape['ids'][i, t-1] == gold[i, t-1, None]
    strict[i, t] = hits.any(1) & ((t == 0) | prev.any(1))
    b = i[t == 0]
    edge[b, 0] = tape['first'][b]-tape['u'][b, 0]
    a = t > 0
    edge[i[a], t[a]] = tape['tail'][i[a], t[a]-1, prev[a].argmax(1)]-tape['u'][i[a], t[a]]
    assert strict.sum() == 47073 and (~hits.any(1)).sum() == 10875
    # Keep exact pilot initialization, permutation, batching, STE and optimizer.
    src = inspect.getsource(r.fit)
    key = '            grad[b, y] -= 1'
    assert src.count(key) == 1 and 'default_rng(1601)' in src
    src = src.replace(key, key+'''
            zscores = score[:, :16] + .75*edge[i, t]
            psel = np.exp(zscores-zscores.max(1, keepdims=True))
            psel /= psel.sum(1, keepdims=True)
            psel -= match
            grad[:, :16] += .5*strict[i, t, None]*psel''')
    scope = dict(vars(r), edge=edge, strict=strict)
    exec(compile(src, '<strict_aux>', 'exec'), scope)
    pin = dict(source=CODE, train=TRAIN, seed=1601, threads=2, epoch=1, gain=.5, scale=.75,
               code=r.sha(__file__), inputs=r.PINS['train'], arms={})
    assert r.metrics(tv, gv, tv['u'], 1)[0]['total'] == 5117
    assert r.metrics(tv, gv, tv['u'], .75)[0]['total'] == 5230
    dest.mkdir()
    for name, fn, expected in [('base', r.fit, 5392), ('strict', scope['fit'], 5415)]:
        epoch, model = next(fn(tape, gold, fit, data))
        scores = r.corrected(tv, data, model, .5)
        stats, streak = r.metrics(tv, gv, scores, .75)
        print(name, stats, flush=True)
        assert epoch == 1 and stats['total'] == expected
        raw = export(model)
        assert len(raw) == 1065856
        (dest/(name+'.bin')).write_bytes(raw)
        np.savez(dest/(name+'.npz'), **model, scale=.75, gain=.5)
        digest = hashlib.sha256(raw).hexdigest()
        if name == 'base':
            assert digest == '29a18c3518c940ed8b2c13483af5dbb2bdb5dd39e912e55c5cf987cf7efba3ff'
        v = 14695981039346656037
        for byte in raw:
            v = ((v ^ byte)*1099511628211) & ((1 << 64)-1)
        pin['arms'][name] = dict(raw=digest, fnv=hex(v), npz=r.sha(dest/(name+'.npz')), calibration=stats,
                                 per_request=[int(streak[req[valid] == j].sum()) for j in val])
    (dest/'pin.json').write_text(json.dumps(pin, sort_keys=True))
    print(pin['arms'], r.sha(dest/'pin.json'))


if __name__ == '__main__':
    train()
