"""Synthetic B8 live-frontier reranking. Train / freeze / eval are separate processes."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path('/home/radneon/strata-rd/swift13-rerank')
INPUT = ROOT.parent/'swift13-teacher/inputs'
PINS = {'train': 'fc3492e70a28ed3c9c8dfd4e9d2a92b37b8323cd529e9f645d0f3441ff0d4ab2',
        'heldout': '0cfe64df3b13bba0ef147a062a9088023cd824a1cca1776b31df3300e2e06e87'}
ELF = 'bb7da5e0eaa7bf88aed25632fbacf4069fdcfaa1228b5b21873d7f2790d4b680'
LIVE = np.dtype([('pos', '<i8'), ('anchor', '<i8'), ('B', '<i8'), ('proposal', '<i4', 7)])
TRACE = np.dtype([('pos', '<i8'), ('anchor', '<i4'), ('ids', '<i4', (7, 16)),
                  ('u', '<f4', (7, 16)), ('first', '<f4', 16), ('tail', '<f4', (6, 16, 16))])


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
    trace = np.frombuffer((arm/'pilot/rank.bin').read_bytes(), TRACE)
    need(len(trace) == len(live) == stats['asks'] and (live['B'] == 8).all() and
         all(np.array_equal(trace[k], live[k]) for k in ('pos', 'anchor')), 'tape join')
    hist, gold, req = [], [], []
    j = 0
    for i, (src, r) in enumerate(zip(rows, results, strict=True)):
        y = r['tokens']
        need(r['input_sha256'] == src['input_sha256'] and r['n'] == len(src['ids']) and
             ids_sha(y) == r['output_sha256'] and len(y) == r['generated'], 'request join')
        count = r['diagnostics']['dflash']['asks']
        prev = -1
        for k in range(count):
            at = int(live[j]['pos']) - r['n']
            need((at == 0 if not k else prev < at <= prev+8) and 0 <= at < len(y) and
                 live[j]['anchor'] == y[at], 'bad anchor')
            if k:
                need(list(live[j-1]['proposal'][:at-prev-1]) == y[prev+1:at], 'noncausal advance')
            # Never include anything past the current pending anchor, even near STOP.
            hist.append(([-1]*128 + src['ids'] + y[:at+1])[-128:])
            gold.append((y[at+1:at+8]+[-1]*7)[:7])
            req.append(i)
            prev = at
            j += 1
    need(j == len(trace), 'trailing data')
    return trace, live['proposal'], np.array(hist), np.array(gold), np.array(req), rows


def logp(x):
    z = x-x.max(-1, keepdims=True)
    return z-np.log(np.exp(z).sum(-1, keepdims=True))


def prepare(trace, live, hist):
    ids, u = trace['ids'], trace['u']
    n = len(ids)
    edges = np.empty((n, 7, 16, 16), 'f')
    edges[:, 0] = trace['first'][:, None]
    edges[:, 1:] = trace['tail']
    need(np.isfinite(edges).all() and np.isfinite(u).all() and
         ((ids >= 0) & (ids < 248320)).all() and (np.diff(np.sort(ids)) > 0).all(), 'invalid candidates')
    # Exact max-sum suffix in the row-normalized top16 chain. Native is greedy, NOT Viterbi.
    suffix = np.zeros_like(u)
    for t in range(5, -1, -1):
        suffix[:, t] = (logp(edges[:, t+1])+suffix[:, t+1, None]).max(-1)
    d = ids, u, edges, suffix, hist
    need(np.array_equal(walk(d, 'native'), live), 'native replay differs')
    return d


def relative(x):
    return x-x.max(-1, keepdims=True)


def features(d, t, prev, prefix):
    ids, u, edges, suffix, h = d
    b = np.arange(len(ids))
    tok, unary = ids[:, t], u[:, t]
    e = edges[b, t, prev]
    bonus = e-unary
    value = e+suffix[:, t]
    winner = e.argmax(1)
    # Signed unary margin of the native local winner against its best competitor.
    margin = unary[b, winner, None]-np.where(np.arange(16) == winner[:, None], -np.inf, unary).max(1, keepdims=True)
    hist = np.concatenate((h, prefix), axis=1)[:, -128:]
    eq = tok[:, :, None] == hist[:, None, :]
    pair = eq[:, :, 1:] & (hist[:, None, :-1] == hist[:, None, -1:])
    triple = pair[:, :, 1:] & (hist[:, None, :-2] == hist[:, None, -2:-1])
    f = [relative(unary), relative(e), relative(value), relative(suffix[:, t]), bonus,
         bonus-bonus.mean(1, keepdims=True), np.exp(logp(e)), np.exp(logp(unary)),
         unary == unary.max(1, keepdims=True), e == e.max(1, keepdims=True),
         value == value.max(1, keepdims=True), margin, margin < 0, t/6, t == 0, t == 1,
         np.log1p(eq.sum(2)), eq[:, :, -1], eq[:, :, -8:].any(2),
         np.log1p(pair.sum(2)), triple.any(2), tok == h[:, -1:],
         tok < 94, (tok >= 15) & (tok <= 24), (tok >= 94) & (tok < 256),
         tok < 1024, tok >= 16384, tok >= 248000]
    return np.stack(np.broadcast_arrays(*f), axis=-1).astype('f').clip(-10, 10)


def walk(d, model):
    ids, _, edges, suffix, _ = d
    n = len(ids)
    b, prev = np.arange(n), np.zeros(n, int)
    out = np.empty((n, 7), int)
    for t in range(7):
        score = edges[b, t, prev]
        if isinstance(model, dict):
            x = features(d, t, prev, out[:, :t])
            score += np.tanh(x @ model['w']+model['b']) @ model['v']
        elif model == 'viterbi':
            score += suffix[:, t]
        prev = score.argmax(1)
        out[:, t] = ids[b, t, prev]
    return out


def training(d, gold):
    # Conditional on still being correct; the previous gold is exactly the
    # proposed prefix on that event. At evaluation always feed our own choices.
    hits = d[0] == gold[:, :, None]
    reachable = np.logical_and.accumulate(hits.any(2), axis=1)
    target = hits.argmax(2)
    xs, ys = [], []
    for t in range(7):
        m = reachable[:, t]
        prev = target[m, t-1] if t else np.zeros(m.sum(), int)
        xs.append(features(tuple(a[m] for a in d), t, prev, gold[m, :t]))
        ys.append(target[m, t])
    return np.concatenate(xs), np.concatenate(ys)


def fit(x, y):
    rng = np.random.default_rng(1307)
    model = dict(w=rng.normal(0, .13, (x.shape[-1], 16)).astype('f'), b=np.zeros(16, 'f'), v=np.zeros(16, 'f'))
    m, s = ({k: np.zeros_like(a) for k, a in model.items()} for _ in range(2))
    step = 0
    for epoch in range(12):
        for idx in np.array_split(rng.permutation(len(y)), 1+len(y)//256):
            step += 1
            z = x[idx]
            h = np.tanh(z @ model['w']+model['b'])
            grad = np.exp(logp(z[:, :, 1]+h @ model['v']))
            grad[np.arange(len(idx)), y[idx]] -= 1
            grad /= len(idx)
            dh = grad[:, :, None]*model['v']*(1-h*h)
            g = dict(v=(grad[:, :, None]*h).sum((0, 1)), b=dh.sum((0, 1)),
                     w=z.reshape(-1, z.shape[-1]).T @ dh.reshape(-1, 16))
            for k, a in model.items():
                m[k] = .9*m[k]+.1*g[k]
                s[k] = .999*s[k]+.001*g[k]**2
                a -= .004*(m[k]/(1-.9**step)/(np.sqrt(s[k]/(1-.999**step))+1e-7)+.001*a)
        if epoch in (1, 3, 7, 11):
            yield epoch+1, model


def streak(hit):
    return np.logical_and.accumulate(hit, axis=1).sum(1)


def report(d, gold, req, model):
    scores = {k: streak(walk(d, v) == gold) for k, v in
              [('native', 'native'), ('viterbi', 'viterbi'), ('rank', model)]}
    scores['oracle16'] = streak((d[0] == gold[:, :, None]).any(2))
    delta = scores['rank']-scores['viterbi']
    result = {k: dict(mean=float(v.mean()), total=int(v.sum()), hist=np.bincount(v, minlength=8).tolist())
              for k, v in scores.items()}
    result.update(asks=len(req), wins=int((delta > 0).sum()), losses=int((delta < 0).sum()),
                  request_deltas=[int(delta[req == i].sum()) for i in np.unique(req)])
    return result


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
    code += "env['STRATA_DFLASH2_RERANK_TRACE']='/pilot/rank.bin'\n"
    code += part('fn=inspect.getsource', 'if trace:\n')
    code += "assert (out/'pilot/rank.bin').stat().st_size==asks*"+str(TRACE.itemsize)+'\n'
    code += text[text.index('z=dict(mode='):]
    sys.argv = [str(src), 'trace' if split == 'train' else 'clean']+([split] if run else [])
    exec(compile(code, str(src), 'exec'), {})


def freeze():
    need(not (ROOT/'heldout').exists(), 'heldout exists before freeze')
    trace, live, hist, gold, req, rows = read('train')
    val = [i for i, r in enumerate(rows) if r['family'] in ('bookstore', 'melody')]
    need(len(val) == 16, 'validation domains')
    disjoint([r for i, r in enumerate(rows) if i not in val], [rows[i] for i in val])
    valid = np.isin(req, val)
    d = prepare(trace, live, hist)
    x, y = training(tuple(a[~valid] for a in d), gold[~valid])
    dv = tuple(a[valid] for a in d)
    best, params = -1, None
    for epoch, model in fit(x, y):
        z = report(dv, gold[valid], req[valid], model)
        print('validation', epoch, json.dumps(z), flush=True)
        if z['rank']['total'] > best:
            best, chosen = z['rank']['total'], epoch
            params = {k: v.copy() for k, v in model.items()}
    dest = ROOT/'frozen'
    dest.mkdir()
    np.savez(dest/'rank.npz', **params)
    pin = dict(sha=sha(dest/'rank.npz'), code=sha(__file__), epoch=chosen, train_rows=len(y), elf=ELF)
    (dest/'pin.json').write_text(json.dumps(pin))
    print('frozen', pin)


def frozen():
    dest = ROOT/'frozen'
    pin = json.loads((dest/'pin.json').read_text())
    need(pin['sha'] == sha(dest/'rank.npz') and pin['code'] == sha(__file__) and pin['elf'] == ELF, 'freeze pin')
    with np.load(dest/'rank.npz', allow_pickle=False) as f:
        return dict(f)


def test():
    rng = np.random.default_rng(42)
    n = 64
    trace = np.zeros(n, TRACE)
    trace['ids'] = np.arange(16)
    trace['first'][:, 0] = 1
    trace['tail'][:, 0, 1, 1] = 10
    hist = rng.integers(16, size=(n, 128))
    d = prepare(trace, np.zeros((n, 7)), hist)
    need((walk(d, 'viterbi')[:, :2] == 1).all(), 'Viterbi lookahead')
    gold = rng.integers(16, size=(n, 7))
    gold[:, 3] = -1
    x, y = training(d, gold)
    need(len(y) == n*3 and np.isfinite(x).all(), 'prefix masking')
    _, model = next(fit(x, y))
    pred = walk(d, model)
    a = report(d, gold, np.arange(n), model)
    gold[:] = -1
    need(np.array_equal(walk(d, model), pred) and a['oracle16']['total'] == n*3, 'label isolation')
    for key in ('family', 'input_sha256', 'request_sha256'):
        left = dict(family='a', input_sha256='b', request_sha256='c')
        right = dict(family='d', input_sha256='e', request_sha256='f')
        right[key] = left[key]
        try:
            disjoint([left], [right])
        except ValueError:
            continue
        raise AssertionError('overlap not rejected')
    print('CPU fixture OK')


if __name__ == '__main__':
    os.umask(0o077)
    _, action = sys.argv
    if action == 'test':
        test()
    else:
        need(Path.cwd() == ROOT and __debug__, 'run from research root without -O')
        if action in ('preflight', 'train'):
            collect('train', action == 'train')
        elif action == 'freeze':
            freeze()
        elif action == 'heldout':
            frozen()
            disjoint(inputs('train'), inputs('heldout'))
            collect('heldout', True)
        elif action == 'eval':
            model = frozen()
            trace, live, hist, gold, req, _ = read('heldout')
            print('heldout', json.dumps(report(prepare(trace, live, hist), gold, req, model)))
        else:
            raise SystemExit('test | preflight | train | freeze | heldout | eval')
