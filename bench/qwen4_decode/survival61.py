"""Distil prefix hit probabilities on the Cal28 development capture (not user data).

OPENBLAS_NUM_THREADS=1 python3 -B survival61.py /path/to/cal28 /fresh/output
Only the first ten prompts contribute labels. The last four are masked before
feature normalization and gradient updates. The output is lab-only, little-endian
float64 parameters for src/program/survival61.hpp, not a production model.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def load(root):
    trace = root / 'set1' / '0trace'
    inputs = json.loads((root / 'inputs.json').read_bytes())
    assert len(inputs) == 14
    pair = [('id', '<i4'), ('score', '<f4')]
    blocks = np.fromfile(trace / 'target.bin', dtype=[
        ('pos', '<u8'), ('n', '<u8'), ('top', pair, (6, 20)), ('out', '<i4', 6)])
    asks = np.fromfile(trace / 'edges.bin', dtype=[
        ('pos', '<i8'), ('anchor', '<i8'), ('steps', '<i8'),
        ('ids', '<i4', (7, 16)), ('edges', '<f4', (7, 16, 16))])
    assert np.all(blocks['n'] == 6) and np.all(asks['steps'] == 7)
    totals, frontier, teachers, tokens = [0], 0, [], []
    for key, prompt in inputs.items():
        count = json.loads((trace / (key + '.json')).read_bytes())['offered'] // 5
        out = np.array(json.loads((trace / (key + '.ids')).read_bytes()))
        n = len(out) - 1
        current = asks[totals[-1]:totals[-1] + n]
        assert np.array_equal(current['anchor'], out[:-1])
        assert np.array_equal(current['pos'], len(prompt) + np.arange(n))
        window = blocks[frontier:frontier + count]
        offsets = window['pos'].astype(int) - len(prompt)
        assert offsets[0] == 0
        for row, start, end in zip(window, offsets, np.r_[offsets[1:], n], strict=True):
            kept = end - start
            assert 0 < kept <= 6
            assert np.array_equal(row['out'][:kept], out[start + 1:end + 1])
            # Never include logits from a rejected suffix.
            teachers.append(row['top'][:kept])
        tokens.append(np.r_[out, [-1] * 7][np.arange(n)[:, None] + np.arange(1, 8)])
        totals.append(totals[-1] + n)
        frontier += count
    assert frontier == len(blocks) == 3891 and totals[-1] == len(asks) == 10738
    return asks, np.concatenate(teachers), np.concatenate(tokens), totals


def extract(root):
    asks, top, truth, start = load(root)
    rows = np.arange(len(asks))
    prev = np.zeros(len(rows), int)
    cols, picked = [], []
    for step in range(7):
        logits = asks['edges'][rows, step, prev].astype(float)
        prev = logits.argmax(1)
        picked.append(asks['ids'][rows, step, prev])
        g = np.sort(logits, axis=1)[:, -1::-1]
        g -= g[:, :1].copy()
        odds = -np.log(np.exp(g[:, 1:]).sum(1)).clip(-8, 8)
        cols.append([np.minimum(-g[:, 1], 8), odds, np.minimum(3, -g[:, 2]+g[:, 1]), np.log1p(prev)])
    c = np.stack(cols, 1).transpose(2, 1, 0)
    y = np.cumprod(truth == np.stack(picked, 1), axis=1)
    # The teacher used Gumbel-max. Draw a uniform conditional on its chosen
    # token to obtain the equivalent inverse-CDF training pair, not a new token.
    eq = top['id'] == truth[:, 0, None]
    assert eq.any(1).all()
    score = top['score'].astype(float)
    p = np.exp(score - score.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    p[:, 1:] *= p.cumsum(1)[:, :-1] < np.float32(.95)
    p /= p.sum(1, keepdims=True)
    hi = p.cumsum(1)[rows, eq.argmax(1)]
    mass = p[rows, eq.argmax(1)]
    assert (mass > 0).all()
    valid = np.ones_like(y, bool)
    for end in start[1:]:
        for i in range(6):
            valid[end - 1 - i, i+1:] = False
    valid[start[10]:] = False
    return c, y, hi, mass, valid


def features(dataset, random):
    c, _, hi, mass, _ = dataset
    index = np.arange(len(c))[:, None] + np.arange(7)
    u = np.r_[hi-mass*random, np.ones(7)*.5][index]
    rank = np.log((1.01-u)/(.01+u))
    gap, odds, crowd, pos = c.transpose(2, 0, 1)
    depth = np.arange(7)[None, :]
    risk = -np.logaddexp(0, -(.55*odds+.4*rank))
    # Only draft features see the entire seven-step proposal. No future
    # target data cross the masked request boundary through cumulative terms.
    values = [gap, odds, crowd, pos, rank, rank*odds/4, risk, np.maximum(0, odds-3),
              np.minimum(0, odds), depth, np.sqrt(depth), risk.cumsum(1), pos.cumsum(1),
              np.minimum.accumulate(odds, 1), np.minimum.accumulate(rank, 1),
              np.minimum.accumulate(risk, 1), gap.mean(1, keepdims=True),
              pos.mean(1, keepdims=True), odds.mean(1, keepdims=True)]
    return np.stack(np.broadcast_arrays(*values), -1)


def fit(data):
    rng = np.random.default_rng(591718)
    _, y, _, _, valid = data
    target = y[valid]
    x = features(data, rng.random(len(y)))[valid]
    mean, sd = x.mean(0), x.std(0).clip(.05)
    w = rng.normal(size=(len(mean), 16)) * .15
    b, v = np.zeros(16), np.zeros(16)
    params = [w, b, v]
    m, s = [p*0 for p in params], [p*0 for p in params]
    for epoch in range(24):
        x = (features(data, rng.random(len(y)))[valid]-mean)/sd
        for batch in np.array_split(rng.permutation(len(x)), 120):
            xx = x[batch]
            h = np.tanh(xx @ w + b)
            delta = (1/(1+np.exp(-(h @ v).clip(-30, 30))) - target[batch])/len(batch)
            dh = delta[:, None]*v*(1-h*h)
            for i, grad in enumerate([xx.T @ dh, dh.sum(0), h.T @ delta]):
                m[i] = m[i]*.9 + .1*grad
                s[i] = s[i]*.99 + .01*grad*grad
                params[i] -= (.004 if epoch < 18 else .001)*m[i]/(np.sqrt(s[i])+1e-6)
    return np.concatenate([a.ravel() for a in (mean, sd, *params)]).astype('<f8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('requires checked assertions')
    model = fit(extract(args.capture))
    assert len(model) == 374 and np.all(np.isfinite(model))
    with args.output.open('xb') as f:
        f.write(model.tobytes())
    print(hashlib.sha256(model.tobytes()).hexdigest())
