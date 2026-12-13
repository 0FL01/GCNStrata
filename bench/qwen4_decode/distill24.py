"""CPU only. Train/freeze separately from heldout fixed-anchor replay. No speed claims."""
import json
import os
import sys

import numpy as np

# R23 advanced measured mean verify+emit plus pooled ask/other overhead, ms.
# nc-lab ttcr-advanced-yield-cpu-20261213-GYlpxX/yield_risk_objective.json
WIDTH = np.array([1, 2, 4, 6, 8])
PRICE = np.array([15.602129617793691, 15.208602443880647, 16.830376239415312,
                  17.582721836813864, 19.358184132274104])
ARMS = ('ce', 'price', 'risk')
GAINS = (0., .25, .5, 1.)


def softmax(x):
    z = np.exp(x-x.max(-1, keepdims=True))
    return z/z.sum(-1, keepdims=True)


def objective(logits, y, valid, rejected, bias, arm):
    """CE plus smooth width utility. rejected is native wrong candidate index or -1."""
    b = len(y)
    ii, jj = np.arange(b)[:, None], np.arange(7)
    p = softmax(logits)
    ce = -np.log(np.maximum(p[ii, jj, y], 1e-300))[valid].mean()
    p[ii, jj, y] -= 1
    grad = p * (valid / valid.sum())[..., None]
    if arm == 'ce':
        return ce, grad
    scores = logits + bias
    label = scores[ii, jj, y]
    scores[ii, jj, y] = -np.inf
    rival = np.where(rejected >= 0, rejected, scores.argmax(-1))
    assert np.all(rival != y)
    margin = (label-scores[ii, jj, rival])/.7
    q = valid/(1+np.exp(-margin.clip(-40, 40)))
    survive = np.cumprod(q, axis=1)
    mask = (np.arange(1, 8) < WIDTH[:, None]).astype(float)
    utility = (1 + survive @ mask.T)*(20/PRICE)
    rate_mix = softmax(utility/.12)
    value = .12*np.logaddexp.reduce(utility/.12, axis=1)
    ds = (rate_mix*(20/PRICE)) @ mask
    if arm == 'risk':
        # Equal mix of rate and soft minimum expected price times inverse progress.
        j = np.arange(1, 8)
        risk_mask = mask/(j*(j+1))
        risk = (1-survive @ risk_mask.T)*(PRICE/20)
        value = .5*(value + .08*np.logaddexp.reduce(-risk/.08, axis=1))
        ds = .5*(ds + (softmax(-risk/.08)*(PRICE/20)) @ risk_mask)
    tail = np.cumsum((ds*survive)[:, ::-1], axis=1)[:, ::-1]
    dm = (-.75/b/.7)*tail*(1-q)*(np.abs(margin) < 40)
    grad[ii, jj, y] += dm
    grad[ii, jj, rival] -= dm
    return ce-.75*value.mean(), grad


def read(split, head):
    root = ROOT/split
    stats = json.loads((root/'stats.json').read_text())
    assert stats['elf'] == ELF and stats['config'] == CFG and stats['split'] == split
    tape = np.memmap(root/'pilot/hidden.bin', r.TRACE, 'r')
    live = np.fromfile(root/'pilot/asks.bin', r.LIVE)
    pos, width, accept = np.fromfile(root/'pilot/verdict.bin', '<i8').reshape(-1, 3).T
    assert len(tape) == len(live) == len(pos) == stats['asks'] and (live['B'] == 8).all()
    assert np.array_equal(pos, tape['pos']) and ((width >= 1) & (width <= 8)).all()
    assert ((accept >= 0) & (accept < width)).all()
    assert all(np.array_equal(live[k], tape[k]) for k in ('pos', 'anchor'))
    r.audit(tape, head)
    pred = r.walk(tape, tape['u'], 1)[0]
    assert np.array_equal(pred, live['proposal'])
    results = list(map(json.loads, (root/'arm/requests.private.jsonl').read_text().splitlines()))
    rows = inputs(split)
    info = []
    j = 0
    for n, (src, res) in enumerate(zip(rows, results, strict=True)):
        y = res['tokens']
        assert src['input_sha256'] == res['input_sha256'] and src['sampled'] == res['sampled']
        assert res['n'] == len(src['ids']) and len(y) == res['generated'] and r.ids_sha(y) == res['output_sha256']
        assert all(0 <= t < 248320 for t in y)
        d = res['diagnostics']['dflash']
        end = j+d['asks']
        assert d['windows'] == d['asks']+1 and accept[j:end].sum() == res['accept']
        assert (width[j:end]-1).sum() == res['offered']
        at = 0
        while j < end:
            assert pos[j] == res['n']+at and live[j]['anchor'] == y[at]
            gold = (y[at+1:at+8]+[-1]*7)[:7]
            emit = min(int(accept[j])+1, len(y)-at-1)
            assert emit >= 1
            info.append((n, src['family'], src['sampled'], gold, emit, len(y)-at-1))
            at += emit
            j += 1
        assert at == len(y)-1
    assert j == len(tape) and sum(x['generated'] for x in results) == stats['generated']
    req, family, sampled, gold, emit, available = map(np.array, zip(*info))
    a = (pred == gold).cumprod(1).sum(1)
    assert np.array_equal(np.minimum.reduce([a+1, width, available]), emit)
    assert np.array_equal(np.minimum(a, width-1), np.minimum(accept, (gold >= 0).sum(1)))
    corr = (accept < width-1) & (emit > accept)
    rejected = np.full(gold.shape, -1, 'i')
    i = np.flatnonzero(corr)
    t = accept[i]
    wrong = tape['ids'][i, t] == pred[i, t, None]
    assert wrong.any(1).all() and (pred[i, t] != gold[i, t]).all()
    rejected[i, t] = wrong.argmax(1)
    return dict(tape=tape, gold=gold, req=req, family=family, sampled=sampled, width=width,
                rejected=rejected, emit=emit, available=available)


def subset(d, mask):
    return {k: v[mask] for k, v in d.items()}


def fit(d, head, arm):
    # R16 rank32 adapter, STE Q8 frozen vocabulary; one epoch, identical batch order.
    tape, gold = d['tape'], d['gold']
    rng = np.random.default_rng(1601)
    params = dict(down=rng.normal(0, .016, (6144, 32)).astype('f'),
                  depth=np.zeros((7, 32), 'f'), up=np.zeros((32, 2048), 'f'))
    avg, var = ({k: np.zeros_like(v) for k, v in params.items()} for _ in range(2))
    h = tape['h']
    stats = dict(mean=h.mean((0, 1), dtype='d').astype('f'),
                 inv=1/np.maximum(h.std((0, 1), dtype='d').astype('f'), 1e-5))
    used = np.union1d(tape['ids'], gold[gold >= 0])
    lookup = np.full(len(head), -1, 'i')
    lookup[used] = np.arange(len(used))
    cache = r.weights(head, used)
    order = rng.permutation(len(tape))
    for step, start in enumerate(range(0, len(tape), 48), 1):
        batch = order[start:start+48]
        i, t = np.repeat(batch, 7), np.tile(np.arange(7), len(batch))
        x = r.features(tape, stats, i, t)
        z, delta = r.forward(x, t, params)
        ids, target = tape['ids'][i, t], gold[i, t]
        match = ids == target[:, None]
        present = match.any(1)
        y = np.where(present, match.argmax(1), 16)
        # Always include the actual teacher correction, even outside the native 16.
        w = cache[lookup[np.column_stack((ids, np.where(target >= 0, target, ids[:, 0])))]]
        score = r.logits(h[i, t+1]+delta, w)
        score[present, -1] = -np.inf
        # Detached strict selector only on representable transitions, as in R17.
        edge = np.zeros_like(score)
        first = (t == 0) & present
        edge[first, :16] = tape['first'][i[first]]-tape['u'][i[first], 0]
        prev = tape['ids'][i, t-1] == gold[i, t-1, None]
        keep = (t > 0) & present & prev.any(1)
        edge[keep, :16] = tape['tail'][i[keep], t[keep]-1, prev[keep].argmax(1)]-tape['u'][i[keep], t[keep]]
        loss, grad = objective(score.reshape(-1, 7, 17).astype('d'), y.reshape(-1, 7),
                               gold[batch] >= 0, d['rejected'][batch], edge.reshape(-1, 7, 17), arm)
        assert np.isfinite(loss)
        dh = np.einsum('bk,bki->bi', grad.reshape(-1, 17).astype('f'), w)
        dz = (dh @ params['up'].T)*(1-z*z)
        g = dict(up=z.T @ dh, down=x.T @ dz, depth=np.zeros_like(params['depth']))
        np.add.at(g['depth'], t, dz)
        for k, a in params.items():
            avg[k] = .9*avg[k]+.1*g[k]
            var[k] = .999*var[k]+.001*g[k]**2
            lr = .001 if k == 'down' else .004
            a -= lr*(avg[k]/(1-.9**step)/(np.sqrt(var[k]/(1-.999**step))+1e-7)+.01*a)
    return dict(**params, **stats)


def progress(d, head, model=None, gain=0.):
    tape = d['tape']
    u = r.corrected(tape, head, model, gain) if gain else tape['u']
    pred = r.walk(tape, u, 1)[0]
    streak = (pred == d['gold']).cumprod(1).sum(1)
    emitted = np.minimum.reduce([streak+1, d['width'], d['available']])
    if not gain:
        assert np.array_equal(emitted, d['emit'])
    return emitted


def metrics(d, out, mask):
    # Block boundaries fixed by native generated tokens. Never join separate requests.
    # Cold exploration can also exercise T3, T5 and T7. Keep every
    # observation; price unmodeled widths at the next even width.
    cost = PRICE[np.searchsorted(WIDTH, d["width"])]
    blocks = []
    for req in np.unique(d['req'][mask]):
        count = tokens = 0
        ms = 0.
        for i in np.flatnonzero(d['req'] == req):
            count += d['emit'][i]
            tokens += out[i]
            ms += cost[i]
            if count >= 128:
                blocks.append(1000*tokens/ms)
                count = tokens = 0
                ms = 0.
    offered = mask & (d['width'] > 1) & (d['available'] > 1)
    base = d['emit']
    return dict(asks=int(mask.sum()), progress=int(out[mask].sum()), native_progress=int(base[mask].sum()),
                mean=float(out[mask].mean()), modeled_per_s=float(1000*out[mask].sum()/cost[mask].sum()),
                blocks=len(blocks), p10_modeled_per_s=float(np.quantile(blocks, .1, method='inverted_cdf')) if blocks else None,
                first_reject=float((out[offered] == 1).mean()), eligible=int(offered.sum()),
                fixes=int((offered & (base == 1) & (out > 1)).sum()), damage=int((offered & (base > 1) & (out == 1)).sum()))


def pin():
    return dict(elf=ELF, config=CFG, code=r.sha(__file__), capture=r.sha('distill24_capture.py'), inputs=r.PINS,
                train={p: r.sha(ROOT/'train'/p) for p in ['stats.json', 'pilot/hidden.bin', 'pilot/asks.bin',
                                                         'pilot/verdict.bin', 'arm/requests.private.jsonl']})


def train(head):
    dest = ROOT/'frozen'
    assert not dest.exists()
    d = read('train', head)
    val = np.isin(d['family'], ['bookstore', 'melody'])
    train, cal = subset(d, ~val), subset(d, val)
    assert len(np.unique(train['req'])) == 80 and len(np.unique(cal['req'])) == 16
    del d
    dest.mkdir(mode=0o700)
    all_cal = np.ones(len(cal['gold']), bool)
    freeze = dict(pin=pin(), train_asks=len(train['gold']), corrections=int((train['rejected'] >= 0).sum()), arms={})
    for arm in ARMS:
        m = fit(train, head, arm)
        path = dest/(arm+'.npz')
        np.savez(path, **m)
        scores = [metrics(cal, progress(cal, head, m, gain), all_cal) for gain in GAINS]
        # Calibration only. Tie: prefer lower gain. Zero allows rejection of an arm.
        best = max(range(len(GAINS)), key=lambda j: scores[j]['progress'])
        freeze['arms'][arm] = dict(sha=r.sha(path), gain=GAINS[best], calibration=scores)
        print(arm, GAINS[best], [s['progress'] for s in scores], flush=True)
    with (dest/'pin.json').open('x') as out:
        json.dump(freeze, out, indent=2)
    print('freeze', r.sha(dest/'pin.json'))


def evaluate(head, expected):
    dest = ROOT/'frozen'
    assert r.sha(dest/'pin.json') == expected
    freeze = json.loads((dest/'pin.json').read_text())
    assert freeze['pin'] == pin() and set(freeze['arms']) == set(ARMS)
    r.disjoint(inputs('train'), inputs('heldout'))
    models = {}
    for arm, info in freeze['arms'].items():
        path = dest/(arm+'.npz')
        assert r.sha(path) == info['sha']
        with np.load(path, allow_pickle=False) as z:
            models[arm] = dict(z)
    d = read('heldout', head)
    report = dict(freeze=expected, scope='matched native anchors, fixed widths, frozen top16; not live throughput', arms={})
    masks = dict(all=np.ones(len(d['gold']), bool), greedy=~d['sampled'], sampled=d['sampled'])
    for arm in ('native', *ARMS):
        gain = 0 if arm == 'native' else freeze['arms'][arm]['gain']
        out = progress(d, head, models.get(arm), gain)
        report['arms'][arm] = {k: metrics(d, out, mask) for k, mask in masks.items()}
    with (dest/'heldout.json').open('x') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report))


def check():
    rng = np.random.default_rng(24)
    x = rng.normal(size=(3, 7, 5))
    y = rng.integers(5, size=x.shape[:2])
    valid = np.arange(7) < np.array([[7], [5], [1]])
    bad = np.full_like(y, -1)
    bad[:, 0] = (y[:, 0]+2) % 5
    bias = rng.normal(size=x.shape)
    for arm in ARMS:
        def f(a):
            return objective(a, y, valid, bad, bias, arm)
        _, grad = f(x)
        errors = []
        for idx in np.ndindex(x.shape):
            delta = np.zeros_like(x)
            delta[idx] = 1e-6
            errors.append(abs((f(x+delta)[0]-f(x-delta)[0])/2e-6-grad[idx]))
        assert max(errors) < 1e-7 and not grad[~valid].any()
        print(arm, len(errors), max(errors))


if __name__ == '__main__':
    assert __debug__
    os.umask(0o077)
    if sys.argv[1:] == ['check']:
        check()
    else:
        from distill24_capture import ROOT, r, inputs, ELF, CFG
        assert os.environ['OPENBLAS_NUM_THREADS'] == '2'
        if sys.argv[1:] == ['train']:
            train(r.head())
        elif len(sys.argv) == 3 and sys.argv[1] == 'eval':
            evaluate(r.head(), sys.argv[2])
        else:
            sys.exit('check | train | eval FREEZE_SHA256')
