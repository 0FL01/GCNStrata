"""Freeze a full affine Swift 20/24/28 -> 32/36 predictor on train01 only."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from depth_tap_fit import D, aligned


def fit(path, out):
    a, ids = aligned(path)
    pos = a['pos'][ids[0]]
    if (len(pos) != 55302 or pos[0] or np.count_nonzero(pos == 0) != 96 or
            np.any((pos[1:] != 0) & (np.diff(pos) != 1))):
        raise ValueError('expected 96 ordered training trajectories')
    n = 3 * D
    xx = np.zeros((n, n))
    xy = np.zeros((n, 2 * D))
    total = np.zeros(5 * D)
    yy = np.zeros(2)

    def blocks():
        for i in range(0, len(pos), 2048):
            z = np.concatenate(a['x'][ids[:, i:i+2048]], axis=1).astype(np.float64)
            if not np.isfinite(z).all():
                raise ValueError('nonfinite teacher')
            yield z[:, :n], z[:, n:]

    for x, y in blocks():
        xx += x.T @ x
        xy += x.T @ y
        total[:n] += x.sum(axis=0)
        total[n:] += y.sum(axis=0)
        yy += (y*y).reshape(-1, 2, D).sum(axis=(0, 2))
    mx, my = np.split(total / len(pos), [n])
    xx -= np.outer(total[:n], mx)
    xy -= np.outer(total[:n], my)
    # Shrink toward copying block 28, leaving the intercept unpenalized.
    ridge = 0.03 * xx.trace() / n
    xx.flat[::n+1] += ridge
    c = np.arange(2*D)
    xy[2*D + c % D, c] += ridge
    w = np.linalg.solve(xx, xy).T.astype('<f2', order='C')
    wf = w.astype(np.float64)
    b = (my - wf @ mx).astype('<f4')
    if not np.isfinite(w).all() or not np.isfinite(b).all():
        raise ValueError('nonfinite adapter')
    loss = np.zeros(2)
    for x, y in blocks():
        err = x @ wf.T + b - y
        loss += (err*err).reshape(-1, 2, D).sum(axis=(0, 2))
    with out.open('xb') as f:
        w.tofile(f)
        b.tofile(f)
    return dict(rows=len(pos), ridge=float(ridge), train_fit_rel_l2=np.sqrt(loss/yy).tolist(),
                sha256=hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('synthetic_training_dump', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    print(json.dumps(fit(args.synthetic_training_dump, args.out)))
