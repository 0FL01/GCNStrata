"""Fit per-channel predictors of the two late Swift block inputs.

Input is the training-only STRATA_DFLASH2_TAPS_DUMP in emission order.
Do not join by position: it resets across requests. Reject divergent tap
streams before fitting. No held-out or qualification data is needed here.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

D = 2048
ROW = np.dtype([('pos', '<i8'), ('tap', '<i4'), ('width', '<i4'), ('x', '<f4', D)])


def aligned(path):
    if not path.stat().st_size or path.stat().st_size % ROW.itemsize:
        raise ValueError('empty or partial dump')
    a = np.memmap(path, dtype=ROW, mode='r')
    if len(a) > 500000 or np.any(a['width'] != D) or np.any((a['tap'] < 0) | (a['tap'] >= 5)):
        raise ValueError('not a small Q4 Lite teacher dump')
    ids = np.stack([np.flatnonzero(a['tap'] == i) for i in range(5)])
    pos = a['pos'][ids]
    if (pos < 0).any() or (pos != pos[0]).any():
        raise ValueError('unaligned teacher taps')
    return a, ids


def fit(path, out):
    a, ids = aligned(path)
    gram = np.zeros((D, 6, 6), dtype=np.float64)
    for i in range(0, ids.shape[1], 256):
        # [20,24,28,bias] -> [32,36]. Every channel is independent.
        x = a['x'][ids[:, i:i+256]].astype(np.float64)
        if not np.isfinite(x).all():
            raise ValueError('nonfinite teacher')
        block = np.concatenate([x[:3], np.ones_like(x[:1]), x[3:]])
        gram += np.einsum('itc,jtc->cij', block, block)
    xx, xy = gram[:, :4, :4], gram[:, :4, 4:]
    ridge = np.maximum(1e-8, xx.diagonal(axis1=1,axis2=2)[:, :3].mean(axis=1) * 0.001)
    coef = np.linalg.solve(xx + np.diag([1.,1.,1.,0.]) * ridge[:,None,None], xy)
    if not np.isfinite(coef).all():
        raise ValueError('nonfinite adapter')
    data = coef.transpose(2,1,0).astype('<f4')
    with out.open('xb') as f:
        data.tofile(f)
    yy = gram[:, 4:, 4:]
    def error(w):
        loss = yy - 2 * w.swapaxes(1,2) @ xy + w.swapaxes(1,2) @ xx @ w
        return np.sqrt(np.maximum(0, loss.sum(axis=0).diagonal()) / yy.sum(axis=0).diagonal()).tolist()
    copy = np.zeros_like(coef)
    copy[:,2,:] = 1
    return dict(rows=ids.shape[1], train_copy_rel_l2=error(copy), train_fit_rel_l2=error(coef),
                sha256=hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('synthetic_training_dump', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    print(json.dumps(fit(args.synthetic_training_dump, args.out)))
