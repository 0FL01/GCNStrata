"""Causal bonus-token lens. Synthetic Swift teacher only, no qualification labels.

Input: separate train or evaluation arm with taps.bin and asks.bin from
native diagnostics. Freeze ridge heads before opening evaluation. The
provided boundary is retrospective, hence not a proposal success rate.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

D = 2048
ROW = np.dtype([('pos', '<i8'), ('tap', '<i4'), ('width', '<i4'), ('x', '<f4', D)])
ASK = np.dtype([('pos', '<i8'), ('anchor', '<i8'), ('B', '<i8'), ('tokens', '<i4', 7)])
SPLITS = {'fit': 'fc3492e70a28ed3c9c8dfd4e9d2a92b37b8323cd529e9f645d0f3441ff0d4ab2',
          'score': '0cfe64df3b13bba0ef147a062a9088023cd824a1cca1776b31df3300e2e06e87'}


def require(ok):
    if not ok:
        raise ValueError('incomplete or misaligned independent trajectory')


def read_arm(path, inputs, mode):
    data = inputs.read_bytes()
    require(hashlib.sha256(data).hexdigest() == SPLITS[mode])
    src = list(map(json.loads, data.splitlines()))
    res = list(map(json.loads, (path/'arm/requests.private.jsonl').read_text().splitlines()))
    a = np.memmap(path/'pilot/taps.bin', mode='r', dtype=ROW)
    asks = np.memmap(path/'pilot/asks.bin', mode='r', dtype=ASK)
    require(len(a) < 500000 and (a['width'] == D).all() and (asks['B'] == 8).all())
    indices = np.stack([np.flatnonzero(a['tap'] == k) for k in range(5)])
    require(indices.size == len(a))
    off = cursor = samples = 0
    rows, labels, boundaries, advances = [], [], [], []
    for r, ref in zip(res, src, strict=True):
        require(r['input_sha256'] == ref['input_sha256'] and r['case'] == ref['case'])
        n, g = r['n'], r['generated']
        require(g == len(r['tokens']) and n == len(ref['ids']) and not r['reused'])
        # Last emitted symbol is pending. Input n-1 (final prompt row)
        # predicts generated symbol 0; input n predicts symbol 1.
        end = off + n + g - 1
        require((a['pos'][indices[:, off:end]] == np.arange(n+g-1)).all())
        rows.append(indices[:, off+n-1:end])
        labels.extend(r['tokens'])
        count = r['diagnostics']['dflash']['asks']
        prev = None
        for ask in asks[cursor:cursor+count]:
            j = int(ask['pos']) - n
            require(0 <= j < g and ask['anchor'] == r['tokens'][j])
            if prev is not None:
                start = int(prev['pos']) - n
                k = j - start
                require(1 <= k <= 8 and list(prev['tokens'][:k-1]) == r['tokens'][start+1:j])
                boundaries.append(samples + j)
                advances.append(k)
            prev = ask
        samples += g
        off, cursor = end, cursor + count
    require(off == indices.shape[1] and cursor == len(asks) and len(boundaries))
    return a, np.concatenate(rows, axis=1), np.array(labels), np.array(boundaries), np.array(advances)


def features(a, ids, layers):
    x = np.concatenate([a['x'][ids[i]] for i in layers], axis=1)
    require(np.isfinite(x).all())
    return x


def run(mode, arm, inputs, out):
    a, ids, y, at, advances = read_arm(arm, inputs, mode)
    if mode == 'fit':
        out.mkdir(mode=0o700)
    result = dict(mode=mode, generated=len(y), transitions=len(at), heads={})
    # Fixed before evaluation. No later representations, true token IDs,
    # prompt features or request indices are available to the predictor.
    for name, layers in [('L28', [2]), ('PP2', [0,1,2])]:
        path = out/(name+'.npz')
        x = features(a, ids, layers)
        if mode == 'fit':
            tokens, inv = np.unique(y, return_inverse=True)
            mean = x.mean(axis=0, dtype=np.float64).astype('f')
            scale = x.std(axis=0, dtype=np.float64).astype('f').clip(min=1e-5)
            x -= mean
            x /= scale
            gram = x.T @ x
            gram.flat[::gram.shape[0]+1] += 0.1 * len(y)
            rhs = np.zeros((len(tokens), x.shape[1]), np.float32)
            np.add.at(rhs, inv, x)
            weights = np.linalg.solve(gram, rhs.T)
            prior = (np.bincount(inv) / len(y)).astype('f')
            require(np.isfinite(weights).all())
            np.savez(path, weights=weights, mean=mean, scale=scale, prior=prior, tokens=tokens)
            result['heads'][name] = dict(classes=len(tokens), bytes=path.stat().st_size,
                                         sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        else:
            freeze = json.loads((out/'fit.json').read_text())['heads'][name]
            require(hashlib.sha256(path.read_bytes()).hexdigest() == freeze['sha256'])
            with np.load(path,allow_pickle=False) as model:
                x -= model['mean']
                x /= model['scale']
                scores = x @ model['weights'] + model['prior']
                tokens = model['tokens']
            require(np.isfinite(scores).all())
            top = np.argpartition(-scores, 3, axis=1)[:,:4]
            first = tokens[scores.argmax(axis=1)] == y
            four = (tokens[top] == y[:,None]).any(axis=1)
            known = np.isin(y, tokens)
            def counts(rows):
                return dict(rows=len(rows), known=int(known[rows].sum()),
                            top1=int(first[rows].sum()), top4=int(four[rows].sum()))
            result['heads'][name] = dict(all_tokens=counts(np.arange(len(y))),
                                         at_known_depth=counts(at), full8=counts(at[advances==8]))
    if mode == 'fit':
        (out/'fit.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode', choices=SPLITS)
    ap.add_argument('arm', type=Path)
    ap.add_argument('inputs', type=Path)
    ap.add_argument('out', type=Path)
    print(json.dumps(run(**vars(ap.parse_args()))))
