"""Frozen pp10 selector experiment. Only the earlier continuation supplies fit labels."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct

import numpy as np
import score_census as c

ELF_SHA = '5c951ce798670dfa674c58c5c4a08c388047a0ebd966d7a6e2054791d7458fc6'
BASE = Path('/home/radneon/strata-rd/pp9-census/census01')
PINS = {'joined.private.json': '04cc8b25d0a09b9ee8c8f7605ee23883dee3996dea0e7c638709b6e7cbdd8cc9',
        'pins.private.json': '128b1dbe201f31ec2d46d8bbdf8508124df04d0f94fc948ea5b64f57e06be387',
        'clean/requests.private.jsonl': '34507bbae3384dcbac52647543ea0b350cd4f6e39b1e1815ffcd5a92d9be34a7',
        'fixed7/requests.private.jsonl': 'a2cf89880f910a31e2cc5bce1ff58581275681531b03a7afe1a19f4a96ae04a4'}
EDGE = struct.Struct('<qi1552f')


def retained():
    for name, sha in PINS.items():
        c.need(hashlib.sha256((BASE/name).read_bytes()).hexdigest() == sha, 'retained identity differs')
    data = json.loads((BASE/'joined.private.json').read_bytes())
    c.need([r['generated'] for r in data['requests']] == [51, 43, 1407, 106], 'unexpected split')
    clock = c.score(data)
    c.need(not clock['missing_widths'], 'incomplete timing calibration')
    return data['requests'], clock


def read_request(raw, edges, live, r, observed):
    # Align both binary streams with pp9. Width may vary with clock noise;
    # the complete original candidate IDs, scores and proposals must not.
    n = len(r['anchors'])
    for f in (raw, edges):
        c.need(struct.unpack('<q', f.read(8))[0] == n, 'incomplete edge coverage')
    rows = []
    blocks = np.empty((n, 7, 16, 16), dtype=np.float64)
    for i, a in enumerate(r['anchors']):
        b = c.ROW.unpack(raw.read(c.ROW.size))
        e = EDGE.unpack(edges.read(EDGE.size))
        c.need(b[:2] == e[:2] == (a['p'], a['anchor']) and
               b[3:] == (*a['proposal'], *a['top_ids'], *a['unary']), 'frontier differs from pp9')
        if b[2]:
            c.need(c.LIVE.unpack(live.read(c.LIVE.size)) == (*b[:2], 8, *b[3:10]), 'live tape mismatch')
        rows.append(dict(a, width=b[2]))
        blocks[i, 0] = e[2:18]  # broadcast the sole valid predecessor
        blocks[i, 1:] = np.reshape(e[18:], (6, 16, 16))
    c.validate(dict(r, anchors=rows, observed_counts=c.timings(observed)[0]))
    ids = np.array([a['top_ids'] for a in rows]).reshape(n, 7, 16)
    unary = np.array([a['unary'] for a in rows]).reshape(n, 7, 16)
    c.need(np.isfinite(blocks).all() and (np.diff(np.sort(ids), axis=-1) > 0).all(), 'invalid candidates')
    proposal = decode(ids, blocks, 1, 'local')[0]
    c.need(np.array_equal(proposal, [a['proposal'] for a in rows]), 'edge walk differs from original B8')
    return ids, unary, blocks


def load(root, rows):
    arm = root/'census'
    observed = c.requests(arm)
    c.matched(c.requests(BASE/'clean'), observed)
    c.need(len({r['request_sha256'] for r in observed}) == 4, 'request overlap')
    with (arm/'anchors.private.bin').open('rb') as raw, (arm/'edges.private.bin').open('rb') as edges, \
            (arm/'proposals.private.bin').open('rb') as live:
        features = [read_request(raw, edges, live, r, o) for r, o in zip(rows, observed)]
        c.need(not any(f.read(1) for f in (raw, edges, live)), 'unmatched trailing records')
    return features


def lse(x):
    m = x.max(axis=-1, keepdims=True)
    return m + np.log(np.exp(x-m).sum(axis=-1, keepdims=True))


def potentials(features, scale, temperature):
    _, unary, edges = features
    if scale == 1:
        return edges/temperature
    u = unary[:, :, None, :]
    return (u + scale*(edges-u))/temperature


def decode(ids, logits, horizon, mode):
    """No target IDs, lengths-to-go or live decisions. Walk each B8 independently."""
    logp = logits-lse(logits)
    # Full row normalization makes sum-product backward mass identically one.
    # For mass variants retain raw row offsets, with a common per-depth shift.
    potential = logits if mode == 'mass' else logp
    batch = np.arange(len(ids))
    prev = np.zeros(len(ids), dtype=int)
    pred, confidence = [], []
    for d in range(7):
        future = 0.
        for k in range(min(7, d+horizon)-1, d, -1):
            value = potential[:, k]+future
            future = lse(value) if mode == 'mass' else value.max(axis=-1, keepdims=True)
            future = future.transpose(0, 2, 1)
        q = potential[:, d, :, :]+future
        q = q[batch, prev]
        if mode == 'mass':
            conditional = q-lse(q)
        else:
            conditional = logp[batch, d, prev]
        # Raw argmax preserves float ties in the native first-index selector.
        prev = (logits[batch, d, prev] if mode == 'local' else q).argmax(axis=-1)
        confidence.append(np.exp(conditional[batch, prev]))
        pred.append(ids[batch, d, prev])
    return np.stack(pred, axis=1), np.stack(confidence, axis=1)


def gold_matrix(y):
    return np.lib.stride_tricks.sliding_window_view(np.pad(np.array(y[1:]), (0, 6), constant_values=-1), 7)


def calibration(features, gold, scale, temperature):
    # Teacher forcing is diagnostic only. Score transitions conditional on both
    # endpoints represented; also count missing successors separately.
    ids = features[0]
    found = ids == gold[:, :, None]
    index = found.argmax(axis=-1)
    valid = found.any(axis=-1)
    pred = np.pad(index[:, :-1], ((0, 0), (1, 0)))
    tested = (gold >= 0) & np.pad(valid[:, :-1], ((0, 0), (1, 0)), constant_values=True)
    i, d = np.nonzero(tested & valid)
    z = potentials(features, scale, temperature)[i, d, pred[i, d]]
    ll = (z-lse(z))[np.arange(len(i)), index[i, d]]
    hit = z.argmax(axis=-1) == index[i, d]
    out = {}
    for name, mask in [('root', d == 0), ('chain', d > 0)]:
        total = tested[:, 0].sum() if name == 'root' else tested[:, 1:].sum()
        c.need(mask.any(), 'no calibration support')
        out[name] = dict(tested=int(total), represented=int(mask.sum()), nll=float(-ll[mask].mean()),
                         top1=float(hit[mask].mean()), confidence=float(np.exp((z-lse(z))[mask].max(axis=1)).mean()))
    return out


def fit(features, earlier_labels):
    # Fixed grid, identity-first ties. One scalar temperature and transition
    # multiplier, then one pooled conditional survival correction per method.
    gold = gold_matrix(earlier_labels)
    grid = [(a, t) for a in (1., .75, 1.25, .5, 1.5, 0.) for t in (1., .8, 1.25, 1.5, 2.)]
    a, t = min(grid, key=lambda x: calibration(features, gold, *x)['chain']['nll'])
    specs = {'native': (1., 1., 1, 'local'), 'unary': (0., 1., 1, 'local'),
             'half_edge': (.5, 1., 1, 'local'), 'strong_edge': (1.5, 1., 1, 'local'),
             'scaled': (a, t, 1, 'local'), 'look2': (a, t, 2, 'max'),
             'viterbi': (a, t, 7, 'max'), 'mass2': (a, t, 2, 'mass'), 'mass7': (a, t, 7, 'mass')}
    frozen = {}
    for name, spec in specs.items():
        pred, confidence = predict(features, spec)
        prefix = (pred == gold).cumprod(axis=1)
        mask = gold >= 0
        def loss(factor):
            prob = np.minimum(confidence*factor, 1.).cumprod(axis=1)
            return np.mean(np.square(prob[mask]-prefix[mask]))
        factor = min((1., .9, .8, .7, 1.1, 1.2), key=loss)
        frozen[name] = (spec, factor)
    return frozen


def predict(features, spec):
    a, t, horizon, mode = spec
    return decode(features[0], potentials(features, a, t), horizon, mode)


def prices(clock):
    return np.array([clock['target_ms'][t]+clock['ask_ms'] for t in c.WIDTHS])


def select(features, frozen, costs):
    spec, factor = frozen
    pred, confidence = predict(features, spec)
    survival = np.minimum(confidence*factor, 1.).cumprod(axis=1)
    expected = 1+np.pad(survival.cumsum(axis=1), ((0, 0), (1, 0)))
    return pred, survival, (expected/costs).argmax(axis=1)+1


def simulate(matches, widths, costs, residual):
    i, ms = 0, residual
    counts = [0]*8
    while i < len(matches):
        t = int(widths[i])
        c.need(1 <= t <= 8, 'missing schedule position')
        counts[t-1] += 1
        ms += costs[t-1]
        i += min(1+int(matches[i].sum()), t, len(matches)-i)
    return dict(ms=float(ms), tps=float(1000*(len(matches)+1)/ms), widths=counts)


def nominate(features, train_y, frozen, costs):
    # Precommit the two primary comparisons using request 1 alone. Fixed method
    # order gives native precedence on ties. Do not rank-select on request 2.
    gold = gold_matrix(train_y)
    keys = {}
    for name, spec in frozen.items():
        pred, _, widths = select(features, spec, costs)
        matches = (pred == gold).cumprod(axis=1)
        keys[name] = (float(matches[gold[:, -1] >= 0].sum(axis=1).mean()),
                      simulate(matches, widths, costs, 0.)['ms'])
    return dict(acceptance=max(keys, key=lambda k: keys[k][0]),
                priced=min(keys, key=lambda k: keys[k][1]))


def evaluate(features, row, frozen, clock):
    costs = prices(clock)
    # Freeze all outputs before opening the held-out answers. No terminal clipping
    # in the scheduler. Only the simulator can use stop/cap and matched prefixes.
    decisions = {k: select(features, spec, costs) for k, spec in frozen.items()}
    gold = gold_matrix(row['tokens'])
    valid = gold >= 0
    native = (decisions['native'][0] == gold).cumprod(axis=1)
    # Attribute fixed overhead per request with its own clean measurements, not
    # as a fraction of candidate windows. Width and ask prices remain pooled.
    residual = row['tg_ms']-np.dot(row['clean_counts'], np.array(row['clean_mean_ms'])+row['ask_ms'])
    c.need(residual >= 0, 'negative timing residual')
    out = dict(clean_ms=row['tg_ms'], fixed_overhead_ms=float(residual),
               actual=simulate(native, [a['width'] for a in row['anchors']], costs, residual),
               calibration={k: calibration(features, gold, *frozen[k][0][:2]) for k in ('native', 'scaled')},
               methods={})
    for name, (pred, survival, widths) in decisions.items():
        matches = (pred == gold).cumprod(axis=1)
        delta = (matches-native).sum(axis=1)
        # Common full-depth support for paired changes. At each depth use all
        # anchors with that many outputs, never normalize by chosen path length.
        full = valid[:, -1]
        out['methods'][name] = dict(prefix_rate=(matches.sum(axis=0)/valid.sum(axis=0)).tolist(),
            mean_prefix7=float(matches[full].sum(axis=1).mean()), better=int((delta[full] > 0).sum()),
            worse=int((delta[full] < 0).sum()), brier=float(np.square(survival-matches)[valid].mean()),
            predicted_prefix=(np.where(valid, survival, 0.).sum(axis=0)/valid.sum(axis=0)).tolist(),
            priced=simulate(matches, widths, costs, residual),
            native_width_control=simulate(matches, decisions['native'][2], costs, residual),
            fixed={t: simulate(matches, np.full(len(matches), t), costs, residual) for t in c.WIDTHS})
    return out


def main(root):
    rows, clock = retained()
    pins = json.loads((root/'pins.private.json').read_bytes())
    c.need(pins == dict(elf=ELF_SHA, retained=PINS),
           'observer identity mismatch')
    features = load(root, rows)
    frozen = fit(features[1], rows[1]['tokens'])
    primary = nominate(features[1], rows[1]['tokens'], frozen, prices(clock))
    result = dict(retained=PINS, train=1, heldout=2, frozen=frozen, primary=primary,
                  edge_prices_ms=prices(clock).tolist(),
                  samples=clock['samples'], **evaluate(features[2], rows[2], frozen, clock))
    with (root/'analysis.private.json').open('x') as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print('prespecified from request 1:', primary)
    print('held-out: method mean_prefix7 paired_better/worse Brier priced_tps control_tps')
    for name, m in result['methods'].items():
        print(name, round(m['mean_prefix7'], 4), f"{m['better']}/{m['worse']}", round(m['brier'], 5),
              round(m['priced']['tps'], 2), round(m['native_width_control']['tps'], 2))
    print('retained R8 modeled', round(result['actual']['tps'], 2))


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    main(parser.parse_args().root)
