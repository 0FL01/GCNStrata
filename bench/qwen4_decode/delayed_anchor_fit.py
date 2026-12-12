"""Fit a token-indexed hidden delta on independent teacher data only.

Input: PILOT13 records from synthetic training prompts, never qualification
trajectories. Freeze both cuts before measuring on disjoint complete prompts.
An unseen anchor must use the fresh path, not a held-out prototype.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROW = np.dtype([('anchor','<i4'), ('embedding','<f4',(2048,)), ('x','<f4',(2,2,8,2048))])


def fit(path, out):
    if not path.stat().st_size or path.stat().st_size % ROW.itemsize:
        raise ValueError('empty or partial teacher trace')
    rows = np.memmap(path, dtype=ROW, mode='r')
    keys, counts = np.unique(rows['anchor'], return_counts=True)
    if keys.min() < 0 or keys.max() >= 248320 or len(keys) > 16384:
        raise ValueError('invalid token dictionary')
    # Group only by pending token. Every position, including proposal rows,
    # gets its own expected residual. Do not mix contexts into the lookup key.
    delta = np.empty((len(keys), 2, 8, 2048), np.float32)
    signal = np.zeros((2,8))
    residual = np.zeros_like(signal)
    for i, key in enumerate(keys):
        records = rows[rows['anchor'] == key]
        if not (records['embedding'] == records['embedding'][0]).all():
            raise ValueError('anchor embedding mismatch')
        dx = records['x'][:,1] - records['x'][:,0]
        if not np.isfinite(dx).all():
            raise ValueError('nonfinite observations')
        delta[i] = dx.mean(axis=0, dtype=np.float64)
        if len(dx) > 1:
            # In-sample leave-one-observation-out diagnostic, not generalization.
            signal += np.square(dx, dtype=np.float64).sum(axis=(0,3))
            residual += np.square((dx-delta[i])*(len(dx)/(len(dx)-1)), dtype=np.float64).sum(axis=(0,3))
    out.mkdir(mode=0o700)
    meta = dict(records=len(rows), tokens=len(keys), singletons=int((counts == 1).sum()),
                sha256=hashlib.sha256(rows).hexdigest(),
                repeated_only_loo_relative_l2=np.sqrt(residual / np.maximum(signal,1e-30)).tolist(), cuts={})
    for cut in (1,2):
        p = out / f'cut{cut}.bin'
        with p.open('xb') as f:
            np.array([cut,len(keys)], dtype='<i4').tofile(f)
            for i, token in enumerate(keys):
                np.array(token, dtype='<i4').tofile(f)
                delta[i,cut-1].astype('<f4',copy=False).tofile(f)
        meta['cuts'][cut] = hashlib.sha256(p.read_bytes()).hexdigest()
    (out/'stats.json').write_text(json.dumps(meta,indent=2)+'\n')
    return meta


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('independent_training_trace', type=Path)
    ap.add_argument('new_output_directory', type=Path)
    args = ap.parse_args()
    print(json.dumps(fit(args.independent_training_trace, args.new_output_directory)))
