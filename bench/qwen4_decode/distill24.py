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
ARMS = ('draft', 'shuffle', 'bridge')
GAINS = (0., .25, .5, 1.)


def softmax(x):
    z = np.exp(x-x.max(-1, keepdims=True))
    return z/z.sum(-1, keepdims=True)


def objective(logits, y, valid, rejected, bias):
    """CE plus smooth prefix utility. rejected is native wrong candidate index or -1."""
    b = len(y)
    ii, jj = np.arange(b)[:, None], np.arange(7)
    p = softmax(logits)
    ce = -np.log(np.maximum(p[ii, jj, y], 1e-300))[valid].mean()
    p[ii, jj, y] -= 1
    grad = p * (valid / valid.sum())[..., None]
    scores = logits + bias
    label = scores[ii, jj, y]
    scores[ii, jj, y] = -np.inf
    rival = np.where(rejected >= 0, rejected, scores.argmax(-1))
    assert np.all(rival != y)
    margin = (label-scores[ii, jj, rival])/.7
    q = valid/(1+np.exp(-margin.clip(-40, 40)))
    survive = np.cumprod(q, axis=1)
    # Synthetic prefix utility only. No qualification prices in optimization.
    value = survive.sum(1)
    tail = np.cumsum(survive[:, ::-1], axis=1)[:, ::-1]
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
    bridge = np.fromfile(root/'pilot/bridge.bin', BRIDGE)
    gate, prior, extra, contrast = align(bridge, req, sampled, width, accept, pred, tape, head)
    return dict(tape=tape, gold=gold, req=req, family=family, sampled=sampled, width=width,
                rejected=rejected, emit=emit, available=available, gate=gate, prior=prior,
                extra=extra, contrast=contrast, depth=bridge['rows'])


BRIDGE = np.dtype([('pos', '<i8'), ('rows', '<i8'), ('correction', '<i8'), ('wrong', '<i8'),
                   ('blocks', [('d', '<f2'), ('sum', '<f2'), ('q', 'i1', 32)], 64)])


def align(b, req, sampled, width, accept, pred, tape, head):
    # Each new ask follows the PREVIOUS verdict. Only use the last valid
    # input row: row zero for first rejection, row one for second rejection.
    assert BRIDGE.itemsize == 2336 and len(b) == len(req)
    gate = np.zeros(len(req), bool)
    gate[1:] = ((req[1:] == req[:-1]) & ~sampled[1:] & np.isin(width[:-1], [4, 6, 8]) & (accept[:-1] < 2))
    assert np.array_equal(b['rows'] != 0, gate) and gate.any()
    assert not b[~gate].view('u1').any()
    i = np.flatnonzero(gate)
    dep = accept[i-1]+1
    assert np.array_equal(b['rows'][i], dep)
    assert np.array_equal(b['pos'][i], tape['pos'][i-1])
    assert np.array_equal(b['pos'][i]+dep, tape['pos'][i])
    assert np.array_equal(b['correction'][i], tape['anchor'][i])
    assert np.array_equal(b['wrong'][i], pred[i-1, dep-1])
    assert (b['correction'][i] != b['wrong'][i]).all()
    q = b['blocks'][i]
    target = (q['q']*q['d'].astype('f')[..., None]).reshape(len(i), 2048)
    assert np.isfinite(target).all() and (np.linalg.norm(target, axis=1) > 0).all()
    diff = r.weights(head, b['correction'][i])-r.weights(head, b['wrong'][i])
    # Q8_0 head vs actual Q8_1 row, independently check the winner margin.
    assert (np.einsum('ij,ij->i', target, diff) >= -0.01).all()
    prior, extra, contrast = (np.zeros((len(req), 2048), 'f') for _ in range(3))
    prior[i] = tape['h'][i-1, dep]
    extra[i] = target
    contrast[i] = diff
    return gate, prior, extra, contrast


def condition(d, arm, donors=None):
    # Same width and parameters. All arms get the rejected draft latent,
    # correction-minus-rejection output vectors and the current ask. The last
    # slot is previous draft successor, unrelated PP0 row, or aligned PP0 row.
    i = np.flatnonzero(d['gate'])
    if arm == 'draft':
        x = d['tape']['h'][i-1, d['depth'][i]+1]
    elif arm == 'shuffle':
        x = np.empty_like(d['extra'][i])
        rng = np.random.default_rng(2424)
        for depth in (1, 2):
            at = np.flatnonzero(d['depth'][i] == depth)
            if donors is None:
                order = rng.permutation(at)
                assert len(order) > 1
                x[order] = d['extra'][i[np.roll(order, 1)]]
            else:
                bank = donors['bank'+str(depth)]
                x[at] = bank[rng.integers(len(bank), size=len(at))]
    else:
        assert arm == 'bridge'
        x = d['extra'][i]
    z = subset(d, d['gate'])
    z['side'] = np.hstack((z['prior'], z['contrast'], x-z['prior']))
    return z


def features(d, stats, i, t):
    side = ((d['side'][i]-stats['side_mean'])*stats['side_inv']).clip(-5, 5)
    return np.hstack((r.features(d['tape'], stats, i, t), .5*side))


def subset(d, mask):
    return {k: v[mask] for k, v in d.items()}


def mix(x, t, params):
    z, raw = r.forward(x, t, params)
    alpha = 1/(1+np.exp(-(z*params['gate'][t]).sum(1, keepdims=True)))
    return z, raw, alpha


def fit(d, head):
    # R16 rank32 adapter, STE Q8 frozen vocabulary; one epoch, identical batch order.
    tape, gold = d['tape'], d['gold']
    rng = np.random.default_rng(1601)
    params = dict(down=rng.normal(0, .016, (12288, 32)).astype('f'),
                  depth=np.zeros((7, 32), 'f'), gate=np.zeros((7, 32), 'f'), up=np.zeros((32, 2048), 'f'))
    avg, var = ({k: np.zeros_like(v) for k, v in params.items()} for _ in range(2))
    h = tape['h']
    stats = dict(mean=h.mean((0, 1), dtype='d').astype('f'),
                 inv=1/np.maximum(h.std((0, 1), dtype='d').astype('f'), 1e-5))
    stats.update(side_mean=d['side'].mean(0, dtype='d').astype('f'),
                 side_inv=1/np.maximum(d['side'].std(0, dtype='d').astype('f'), 1e-5))
    used = np.union1d(tape['ids'], gold[gold >= 0])
    lookup = np.full(len(head), -1, 'i')
    lookup[used] = np.arange(len(used))
    cache = r.weights(head, used)
    order = rng.permutation(len(tape))
    for step, start in enumerate(range(0, len(tape), 48), 1):
        batch = order[start:start+48]
        i, t = np.repeat(batch, 7), np.tile(np.arange(7), len(batch))
        x = features(d, stats, i, t)
        z, raw, alpha = mix(x, t, params)
        delta = raw*alpha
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
                               gold[batch] >= 0, d['rejected'][batch], edge.reshape(-1, 7, 17))
        assert np.isfinite(loss)
        dh = np.einsum('bk,bki->bi', grad.reshape(-1, 17).astype('f'), w)
        da = (dh*raw).sum(1, keepdims=True)*alpha*(1-alpha)
        dr = dh*alpha
        dz = (dr @ params['up'].T + da*params['gate'][t])*(1-z*z)
        g = dict(up=z.T @ dr, down=x.T @ dz, depth=np.zeros_like(params['depth']),
                 gate=np.zeros_like(params['gate']))
        np.add.at(g['gate'], t, da*z)
        np.add.at(g['depth'], t, dz)
        for k, a in params.items():
            avg[k] = .9*avg[k]+.1*g[k]
            var[k] = .999*var[k]+.001*g[k]**2
            lr = .001 if k == 'down' else .004
            a -= lr*(avg[k]/(1-.9**step)/(np.sqrt(var[k]/(1-.999**step))+1e-7)+.01*a)
    return dict(**params, **stats)


def progress(d, head, arm, model=None, gain=0.):
    if gain:
        z = condition(d, arm, model)
        tape = z['tape']
        u = tape['u'].copy()
        for i, t in r.batches(np.arange(len(tape)*7)):
            _, raw, alpha = mix(features(z, model, i, t), t, model)
            delta = raw*alpha
            h = tape['h'][i, t+1]
            w = r.weights(head, tape['ids'][i, t])
            u[i, t] += r.logits(h+gain*delta, w)-r.logits(h, w)
        assert np.isfinite(u).all()
        out = d['emit'].copy()
        pred = r.walk(tape, u, 1)[0]
        streak = (pred == z['gold']).cumprod(1).sum(1)
        out[d['gate']] = np.minimum.reduce([streak+1, z['width'], z['available']])
        return out
    tape = d['tape']
    u = tape['u']
    pred = r.walk(tape, u, 1)[0]
    streak = (pred == d['gold']).cumprod(1).sum(1)
    emitted = np.minimum.reduce([streak+1, d['width'], d['available']])
    if not gain:
        assert np.array_equal(emitted, d['emit'])
    return emitted


def metrics(d, out, mask, us=0):
    # Block boundaries fixed by native generated tokens. Never join separate requests.
    # Cold exploration can also exercise T3, T5 and T7. Keep every
    # observation; price unmodeled widths at the next even width.
    cost = PRICE[np.searchsorted(WIDTH, d["width"])]
    cost += d['gate']*(us/1000.)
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
    gated = mask & d['gate']
    net = out[gated]-base[gated]
    return dict(charged_us=us, gated=int(gated.sum()), net_per_gate=float(net.mean()) if len(net) else None,
                gained=int(net[net>0].sum()), lost=int(-net[net<0].sum()),
                prefix_net=[int(((out[gated]>j).sum()-(base[gated]>j).sum())) for j in range(1, 8)],
                asks=int(mask.sum()), progress=int(out[mask].sum()), native_progress=int(base[mask].sum()),
                mean=float(out[mask].mean()), modeled_per_s=float(1000*out[mask].sum()/cost[mask].sum()),
                blocks=len(blocks), p10_modeled_per_s=float(np.quantile(blocks, .1, method='inverted_cdf')) if blocks else None,
                first_reject=float((out[offered] == 1).mean()), eligible=int(offered.sum()),
                fixes=int((offered & (base == 1) & (out > 1)).sum()), damage=int((offered & (base > 1) & (out == 1)).sum()))


def pin():
    return dict(elf=ELF, config=CFG, code=r.sha(__file__), capture=r.sha('distill24_capture.py'), inputs=r.PINS,
                train={p: r.sha(ROOT/'train'/p) for p in ['stats.json', 'pilot/hidden.bin', 'pilot/asks.bin',
                                                         'pilot/verdict.bin', 'pilot/bridge.bin', 'arm/requests.private.jsonl']})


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
        m = fit(condition(train, arm), head)
        if arm == 'shuffle':
            for depth in (1, 2):
                m['bank'+str(depth)] = train['extra'][train['depth'] == depth]
        path = dest/(arm+'.npz')
        np.savez(path, **m)
        scores = [metrics(cal, progress(cal, head, arm, m, gain), all_cal) for gain in GAINS]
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
        out = progress(d, head, arm, models.get(arm), gain)
        report['arms'][arm] = {k: [metrics(d, out, mask, us) for us in ((0, 100, 300) if gain else (0,))]
                               for k, mask in masks.items()}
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
    def f(a):
        return objective(a, y, valid, bad, bias)
    _, grad = f(x)
    errors = []
    for idx in np.ndindex(x.shape):
        delta = np.zeros_like(x)
        delta[idx] = 1e-6
        errors.append(abs((f(x+delta)[0]-f(x-delta)[0])/2e-6-grad[idx]))
    assert max(errors) < 1e-7 and not grad[~valid].any()
    print('prefix', len(errors), max(errors))


def smoke(head):
    # No captured data. Exercise both depths, odd widths, sampled and reset.
    rng = np.random.default_rng(42)
    n = 144
    tape = np.zeros(n, r.TRACE)
    tape['h'] = rng.normal(size=tape['h'].shape)
    tape['ids'] = np.arange(112).reshape(7, 16)
    pred = r.walk(tape, tape['u'], 1)[0]
    req = np.arange(n)//48
    sampled = req == 2
    width = np.resize([6, 8, 4, 3, 2, 6], n)
    accept = np.resize([0, 1, 0, 1, 0, 1], n)
    tape['pos'][1:] = np.cumsum(accept[:-1]+1)
    tape['anchor'] = 150
    b = np.zeros(n, BRIDGE)
    i = np.flatnonzero((np.arange(n)%48 != 0) & ~sampled & (np.roll(width, 1) >= 4))
    b['rows'][i] = accept[i-1]+1
    b['pos'][i] = tape['pos'][i-1]
    b['correction'][i] = 150
    b['wrong'][i] = pred[i-1, accept[i-1]]
    diff = r.weights(head, b['correction'][i])-r.weights(head, b['wrong'][i])
    b['blocks']['d'][i] = .01
    b['blocks']['q'][i] = np.sign(diff.reshape(-1, 64, 32))*80
    args = (req, sampled, width, accept, pred, tape, head)
    gate, prior, extra, contrast = align(b, *args)
    for key in ('rows', 'pos', 'wrong', 'correction'):
        bad = b.copy()
        bad[key][i[0]] += 1
        try:
            align(bad, *args)
        except AssertionError:
            continue
        raise AssertionError('accepted invalid bridge field: '+key)
    d = dict(tape=tape, gold=pred+1, req=req, sampled=sampled, width=width,
             rejected=np.full((n, 7), -1), emit=np.ones(n, int), available=np.full(n, 7),
             gate=gate, prior=prior, extra=extra, contrast=contrast, depth=b['rows'])
    for arm in ARMS:
        model = fit(condition(d, arm), head)
        for depth in (1, 2):
            model['bank'+str(depth)] = extra[b['rows'] == depth]
        out = progress(d, head, arm, model, .5)
        assert (out[~gate] == 1).all() and np.isfinite(model['gate']).all()
        priced = [metrics(d, out, ~sampled, us)['modeled_per_s'] for us in (0, 100, 300)]
        assert priced[0] > priced[1] > priced[2]
    print('synthetic smoke passed', n, int(gate.sum()), ARMS)


if __name__ == '__main__':
    assert __debug__
    os.umask(0o077)
    if sys.argv[1:] == ['check']:
        check()
    else:
        from distill24_capture import ROOT, r, inputs, ELF, CFG
        assert os.environ['OPENBLAS_NUM_THREADS'] == '2'
        if sys.argv[1:] == ['smoke']:
            smoke(r.head())
        elif sys.argv[1:] == ['train']:
            train(r.head())
        elif len(sys.argv) == 3 and sys.argv[1] == 'eval':
            evaluate(r.head(), sys.argv[2])
        else:
            sys.exit('check | smoke | train | eval FREEZE_SHA256')
