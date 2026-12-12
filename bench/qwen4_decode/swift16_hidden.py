"""Synthetic B8 final-hidden adapter. Fixed shortlist and selector, no speed claims. Train / freeze / eval are separate processes."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path('/home/radneon/strata-rd/swift16-hidden')
INPUT = ROOT.parent/'swift13-teacher/inputs'
PINS = {'train': 'fc3492e70a28ed3c9c8dfd4e9d2a92b37b8323cd529e9f645d0f3441ff0d4ab2',
        'heldout': '0cfe64df3b13bba0ef147a062a9088023cd824a1cca1776b31df3300e2e06e87'}
ELF = '059a8833781fa2438738faf4966219529c2ac6667b579806ef33adb440950e74'
LIVE = np.dtype([('pos', '<i8'), ('anchor', '<i8'), ('B', '<i8'), ('proposal', '<i4', 7)])
TRACE = np.dtype([('pos', '<i8'), ('anchor', '<i4'), ('ids', '<i4', (7, 16)),
                  ('u', '<f4', (7, 16)), ('first', '<f4', 16), ('tail', '<f4', (6, 16, 16)),
                  ('h', '<f4', (8, 2048))])


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def ids_sha(ids):
    return hashlib.sha256(np.asarray(ids, dtype='<i4').tobytes()).hexdigest()


def inputs(split):
    p = INPUT/(split+'.private.jsonl')
    need(sha(p) == PINS[split], 'synthetic pin')
    rows = list(map(json.loads, p.read_text().splitlines()))
    n = 96 if split == 'train' else 32
    need(len(rows) == len({r['input_sha256'] for r in rows}) == n and
         all(r['input_sha256'] == ids_sha(r['ids']) and r['cap'] == 512 for r in rows), 'input identity')
    return rows


def disjoint(a, b):
    for key in ('family', 'input_sha256', 'request_sha256'):
        need(not {r[key] for r in a}.intersection(r[key] for r in b), 'split overlap: '+key)


def read(split):
    rows = inputs(split)
    if split == 'heldout':
        disjoint(inputs('train'), rows)
    arm = ROOT/split
    stats = json.loads((arm/'stats.json').read_text())
    need(stats['elf'] == ELF and stats['split'] == split, 'wrong arm')
    results = list(map(json.loads, (arm/'arm/requests.private.jsonl').read_text().splitlines()))
    live = np.frombuffer((arm/'pilot/asks.bin').read_bytes(), LIVE)
    trace = np.memmap(arm/'pilot/hidden.bin', TRACE, 'r')
    need(len(trace) == len(live) == stats['asks'] and (live['B'] == 8).all() and
         all(np.array_equal(trace[k], live[k]) for k in ('pos', 'anchor')), 'tape join')
    gold, req = [], []
    j = 0
    for i, (src, r) in enumerate(zip(rows, results, strict=True)):
        y = r['tokens']
        need(r['input_sha256'] == src['input_sha256'] and r['n'] == len(src['ids']) and
             ids_sha(y) == r['output_sha256'] and len(y) == r['generated'] and
             all(0 <= token < 248320 for token in y), 'request join')
        count = r['diagnostics']['dflash']['asks']
        prev = -1
        for k in range(count):
            at = int(live[j]['pos']) - r['n']
            need((at == 0 if not k else prev < at <= prev+8) and 0 <= at < len(y) and
                 live[j]['anchor'] == y[at], 'bad anchor')
            if k:
                need(list(live[j-1]['proposal'][:at-prev-1]) == y[prev+1:at], 'noncausal advance')
            # Supervise only observed successors; never extrapolate past STOP.
            gold.append((y[at+1:at+8]+[-1]*7)[:7])
            req.append(i)
            prev = at
            j += 1
    need(j == len(trace), 'trailing data')
    need(np.array_equal(walk(trace, trace['u'], 1)[0], live['proposal']), 'native replay')
    return trace, np.array(gold), np.array(req), rows


def collect(split, run):
    # Reuse the pinned private pilot's config, input checks, receive callback,
    # mount and one_arm. Never run its adapter, tap dump or comparison arms.
    src = ROOT.parent/'swift13-pilot/synthetic.py'
    need(sha(src) == '6abd4b89f00a5412397aa50ba2678b79e64f1494bc34ef40d93655a587d2fbc7', 'pilot changed')
    text = src.read_text()
    def part(a, b):
        return text[text.index(a):text.index(b, text.index(a))]
    code = text[:text.index('if mode[0].isdigit()')].replace("here=R/'swift13-pilot'", 'here=Path.cwd()')
    code += f"w.ELF=here/'build/strata';sha='{ELF}'\n"
    code += part('profile.pinned(w.ELF', 'if trace:env.update')
    # R12 teacher config plus the R13/R14/R15 fast paths of the composed ELF.
    code += """env.update(STRATA_SWIFT16_HIDDEN=split, STRATA_HC_FORWARD_DIRECT='1',
    STRATA_Q4_ROUTE_PAIR='1', STRATA_Q4_ROUTE_DPP='1', STRATA_GDN_FRONT_DPP='1',
    STRATA_Q4_GU_SLICE='1', STRATA_EXPERT_DOWN_DPP='1', STRATA_EXPERT_GU_DPP='1',
    STRATA_Q4_HC_SHORT_INJECT='1')
"""
    code += part('fn=inspect.getsource', 'if trace:\n')
    code += "assert (out/'pilot/hidden.bin').stat().st_size==asks*"+str(TRACE.itemsize)+'\n'
    code += text[text.index('z=dict(mode='):]
    sys.argv = [str(src), 'trace' if split == 'train' else 'clean']+([split] if run else [])
    exec(compile(code, str(src), 'exec'), {})


def head():
    # Pinned trunk40 GGUF output.weight [248320,2048], native Q8_0 (no requant).
    path = ROOT.parent.parent/'models-nvme/swift-qwen4-derived-r12-20261212/trunk40.gguf'
    data = np.memmap(path, [('d', '<f2'), ('q', 'i1', 32)], 'r', offset=11012736+22169457152,
                     shape=(248320, 64))
    need(hashlib.sha256(data).hexdigest() ==
         'c0bd8d532ca57258b513c9319e69cbdb4e0c712213e18c830cceca0ce0b3d29b', 'Q8 head')
    return data


def weights(data, ids):
    raw = data[ids]
    return (raw['q']*raw['d'].astype('f')[..., None]).reshape(*ids.shape, 2048)


def q8(x):
    z = x.reshape(len(x), 64, 32)
    d = np.abs(z).max(2, keepdims=True)/127
    return (np.rint(z/np.where(d > 0, d, 1))*d).reshape(x.shape)


def logits(h, w):
    return np.einsum('bi,bki->bk', q8(h), w)


def walk(tape, unary, scale):
    # Preserve selector projections on the unmodified branch. No teacher forcing.
    b = np.arange(len(tape))
    pred = np.empty((len(b), 7), 'i')
    order = np.empty_like(tape['ids'])
    for t in range(7):
        edge = tape['first'] if not t else tape['tail'][b, t-1, prev]
        score = edge if scale == 1 and np.shares_memory(unary, tape) else (
            unary[:, t] + scale*(edge-tape['u'][:, t]))
        prev = score.argmax(1)
        pred[:, t] = tape['ids'][b, t, prev]
        order[:, t] = np.take_along_axis(tape['ids'][:, t], np.argsort(-score, stable=True), 1)
    return pred, order


def metrics(tape, gold, unary, scale):
    pred, order = walk(tape, unary, scale)
    hit = pred == gold
    rank = (order == gold[..., None])/(1+np.arange(16))
    streak = np.logical_and.accumulate(hit, 1).sum(1)
    n = int((gold >= 0).sum())
    return dict(n=n, top1=float(hit.sum()/n), mrr16=float(rank.sum()/n),
                leading=float(streak.mean()), total=int(streak.sum())), streak


def batches(rows, size=384):
    for i in range(0, len(rows), size):
        yield np.divmod(rows[i:i+size], 7)


def audit(tape, data):
    ids = tape['ids']
    need(((ids >= 0) & (ids < len(data))).all() and (np.diff(np.sort(ids)) > 0).all(), 'ids')
    for key in ('h', 'u', 'first', 'tail'):
        need(np.isfinite(tape[key]).all(), 'bad tape: '+key)
    # Quantization ties may differ between HIP fast math and NumPy.
    i, t = np.divmod(np.linspace(0, len(tape)*7-1, 768, dtype=int), 7)
    err = np.abs(logits(tape['h'][i, t+1], weights(data, ids[i, t]))-tape['u'][i, t])
    print('Q8 replay MAE/max', float(err.mean()), float(err.max()), flush=True)
    need(err.mean() < .005 and err.max() < .5, 'frozen projection mismatch')


def features(tape, stats, i, t):
    h = tape['h']
    # All rows are simultaneously available at the same live ask. Mix local,
    # preceding and anchor context, never target taps or generated future tokens.
    def norm(row):
        return ((h[i, row]-stats['mean'])*stats['inv']).clip(-5, 5)
    return np.concatenate((norm(t+1), .5*norm(t), .5*norm(0)), axis=1)


def forward(x, t, m):
    z = np.tanh(x @ m['down'] + m['depth'][t])
    return z, z @ m['up']


def fit(tape, gold, rows, data):
    rng = np.random.default_rng(1601)
    rank = 32
    params = dict(down=rng.normal(0, .016, (6144, rank)).astype('f'),
                  depth=np.zeros((7, rank), 'f'), up=np.zeros((rank, 2048), 'f'))
    avg, var = ({k: np.zeros_like(v) for k, v in params.items()} for _ in range(2))
    h = tape['h'][np.unique(rows//7)]
    std = h.std((0, 1), dtype='d').astype('f')
    stats = dict(mean=h.mean((0, 1), dtype='d').astype('f'), inv=1/np.maximum(std, 1e-5))
    del h
    # Decode just the fit vocabulary once, in RAM. No validation labels in the cache.
    i, t = np.divmod(rows, 7)
    used = np.union1d(tape['ids'][i, t], gold[i, t])
    lookup = np.full(len(data), -1, 'i')
    lookup[used] = np.arange(len(used))
    cache = weights(data, used)
    step = 0
    for epoch in range(1, 9):
        loss = misses = 0
        for i, t in batches(rng.permutation(rows)):
            x = features(tape, stats, i, t)
            z, delta = forward(x, t, params)
            ids, target = tape['ids'][i, t], gold[i, t]
            match = ids == target[:, None]
            present = match.any(1)
            misses += int((~present).sum())
            y = np.where(present, match.argmax(1), 16)
            w = cache[lookup[np.column_stack((ids, target))]]
            # Straight-through Q8, frozen vocabulary; no duplicate positive.
            score = logits(tape['h'][i, t+1]+delta, w)
            score[present, -1] = -np.inf
            score -= score.max(1, keepdims=True)
            grad = np.exp(score)
            den = grad.sum(1)
            b = np.arange(len(i))
            loss += float((np.log(den)-score[b, y]).sum())
            grad /= den[:, None]
            grad[b, y] -= 1
            dh = np.einsum('bk,bki->bi', grad, w)/len(i)
            dz = (dh @ params['up'].T)*(1-z*z)
            g = dict(up=z.T @ dh, down=x.T @ dz, depth=np.zeros_like(params['depth']))
            np.add.at(g['depth'], t, dz)
            step += 1
            for k, a in params.items():
                avg[k] = .9*avg[k]+.1*g[k]
                var[k] = .999*var[k]+.001*g[k]**2
                lr = .001 if k == 'down' else .004
                a -= lr*(avg[k]/(1-.9**step)/(np.sqrt(var[k]/(1-.999**step))+1e-7)+.01*a)
        print('fit', epoch, len(rows), 'outside16', misses, 'CE', loss/len(rows), flush=True)
        yield epoch, dict(**params, **stats)


def corrected(tape, data, model, gain):
    out = np.empty_like(tape['u'])
    for i, t in batches(np.arange(len(tape)*7)):
        x = features(tape, model, i, t)
        delta = forward(x, t, model)[1]
        h = tape['h'][i, t+1]
        w = weights(data, tape['ids'][i, t])
        # Anchor to exact observed unary; gain zero is identically native.
        out[i, t] = tape['u'][i, t]+(logits(h+gain*delta, w)-logits(h, w))
    need(np.isfinite(out).all(), 'nonfinite prediction')
    return out


def report(tape, gold, req, data, model, scale, gain):
    out = corrected(tape, data, model, gain)
    results, streaks = {}, {}
    for key, u, s in [('native', tape['u'], 1), ('calibrated', tape['u'], scale),
                      ('adapter', out, scale), ('unary', tape['u'], 0), ('adapted_unary', out, 0)]:
        results[key], streaks[key] = metrics(tape, gold, u, s)
    delta = streaks['adapter']-streaks['calibrated']
    results.update(asks=len(req), wins=int((delta > 0).sum()), losses=int((delta < 0).sum()),
                   paired_request_totals=[int(delta[req == i].sum()) for i in np.unique(req)])
    return results


def freeze():
    dest = ROOT/'frozen'
    need(not dest.exists() and not (ROOT/'heldout').exists(), 'not a fresh fit')
    tape, gold, req, rows = read('train')
    val = [i for i, r in enumerate(rows) if r['family'] in ('bookstore', 'melody')]
    need(len(val) == 16, 'validation domains')
    disjoint([r for i, r in enumerate(rows) if i not in val], [rows[i] for i in val])
    valid = np.isin(req, val)
    train = np.flatnonzero(~valid[:, None] & (gold >= 0))
    data = head()
    audit(tape, data)
    tv, gv = tape[valid], gold[valid]
    # Tune native selector contribution first, then hold fixed in both arms.
    def key(u, scale):
        m = metrics(tv, gv, u, scale)[0]
        return m['total'], m['top1'], m['mrr16']
    scale = max((1, 0, .25, .5, .75, 1.25, 1.5, 2), key=lambda s: key(tv['u'], s))
    print('validation baseline', scale, key(tv['u'], scale), flush=True)
    best = (-1,)
    for epoch, model in fit(tape, gold, train, data):
        if epoch not in (1, 2, 4, 8):
            continue
        for gain in (.25, .5, 1.):
            score = key(corrected(tv, data, model, gain), scale)
            print('validation', epoch, gain, score, flush=True)
            if score > best:
                best, chosen, strength = score, epoch, gain
                params = {k: v.copy() for k, v in model.items()}
    print('selected', json.dumps(report(tv, gv, req[valid], data, params, scale, strength)))
    dest.mkdir()
    np.savez(dest/'adapter.npz', **params, scale=scale, gain=strength)
    pin = dict(sha=sha(dest/'adapter.npz'), code=sha(__file__), epoch=chosen, train_rows=len(train),
               scale=scale, gain=strength, elf=ELF, train_input=PINS['train'])
    (dest/'pin.json').write_text(json.dumps(pin))
    print('frozen', pin)


def frozen():
    dest = ROOT/'frozen'
    pin = json.loads((dest/'pin.json').read_text())
    need(pin['sha'] == sha(dest/'adapter.npz') and pin['code'] == sha(__file__) and pin['elf'] == ELF, 'freeze pin')
    with np.load(dest/'adapter.npz', allow_pickle=False) as f:
        return dict(f)


def test():
    rng = np.random.default_rng(16)
    data = np.zeros((20, 64), [('d', '<f2'), ('q', 'i1', 32)])
    data['d'] = .001
    data['q'] = rng.integers(-32, 33, data['q'].shape)
    tape = np.zeros(48, TRACE)
    tape['h'] = rng.normal(size=tape['h'].shape)
    tape['ids'] = np.arange(16)
    tape['u'] = logits(tape['h'][:, 1:].reshape(-1, 2048),
                       weights(data, tape['ids'].reshape(-1, 16))).reshape(-1, 7, 16)
    tape['first'] = tape['u'][:, 0]
    tape['tail'] = tape['u'][:, 1:, None]
    audit(tape, data)
    gold = rng.integers(20, size=(len(tape), 7))
    gold[:, -1] = -1
    rows = np.flatnonzero(gold >= 0)
    gen = fit(tape, gold, rows, data)
    _, model = next(gen)
    need(np.array_equal(corrected(tape, data, model, 0), tape['u']), 'zero residual')
    prev = model['down'].copy()
    next(gen)
    need(not np.array_equal(prev, model['down']), 'backprop through head')
    z = report(tape, gold, np.arange(len(tape)), data, model, 1, 1)
    need(z['native']['n'] == len(rows) and z['adapter']['total'] <= len(rows), 'stop mask')
    print('fixture OK', TRACE.itemsize)


if __name__ == '__main__':
    os.umask(0o077)
    _, action = sys.argv
    if action == 'test':
        test()
    else:
        need(Path.cwd() == ROOT and __debug__, 'run from research root without -O')
        if action in ('preflight', 'train'):
            head()
            inputs('train')
            collect('train', action == 'train')
        elif action == 'freeze':
            freeze()
        elif action == 'heldout':
            frozen()
            disjoint(inputs('train'), inputs('heldout'))
            collect('heldout', True)
        elif action == 'eval':
            model = frozen()
            tape, gold, req, _ = read('heldout')
            data = head()
            audit(tape, data)
            print('heldout', json.dumps(report(tape, gold, req, data, model, float(model['scale']), float(model['gain']))))
        else:
            raise SystemExit('test | preflight | train | freeze | heldout | eval')
