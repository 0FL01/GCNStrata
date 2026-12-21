#!/usr/bin/env python3
"""Fit accepted/rejected token prices from the pinned public D12 receipts.
Read-only: git show at a fixed SHA. Regression over calls, not kernel timing."""
import json, subprocess, sys
import numpy as np
CP = '/home/opencode/ai/strata-mi50-lain/.wt/d12-cp'
REV = 'b3fa51682937406731b64440e75a95b9dbc023b3'
CELLS = {
    'd10': ['cv1-base', 'pk1-base', 'cv2-base'],
    't1': ['cv1-t1-stock', 'pk1-t1-stock', 'cv2-t1-stock'],
    't1-think': ['acv1-t1-think', 'apk1-t1-think'],
    't2': ['cv1-t2-stock', 'pk1-t2-stock', 'cv2-t2-stock'],
    't2-think': ['cv1-t2-think', 'pk1-t2-think', 'cv2-t2-think'],
}
def receipt(stem):
    return json.loads(subprocess.check_output(['git', '--no-optional-locks', '-C', CP, 'show',
        f'{REV}:artifacts/nemo-d12-20261221/{stem}.jsonl']))
def fit(rows):
    # decode = hit*accepted + miss*(ids-accepted) + call overhead
    A = np.array([[r['accepted'], r['ids'] - r['accepted'], 1.] for r in rows], float)
    y = np.array([r['decode'] for r in rows]) * 1e3
    w = 1 / np.sqrt(np.maximum(A[:, 0] + A[:, 1], 1))
    c, *_ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
    res = y - A @ c
    return c, res.std() / y.mean()
def main():
    print(f'{"arm":10s} {"ids":>7s} {"acc":>6s} {"ms/id":>6s} {"hit":>6s} {"miss":>6s} {"call":>6s}'
          f' {"miss share":>10s} {"decode/wall":>11s} {"prefill/wall":>12s}')
    for arm, stems in CELLS.items():
        docs = [receipt(s) for s in stems]
        rows = [r for d in docs for r in d['rows'] if r['ids'] >= 8]
        (h, m, k), _ = fit(rows)
        ids = sum(r['ids'] for r in rows); acc = sum(r['accepted'] for r in rows)
        dec = sum(r['decode'] for r in rows) * 1e3
        wall = sum(d['wall'] for d in docs)
        pre = sum(r['prefill'] for d in docs for r in d['rows'])
        print(f'{arm:10s} {ids:7d} {acc/ids:6.3f} {dec/ids:6.3f} {h:6.3f} {m:6.3f} {k:6.2f}'
              f' {m*(ids-acc)/dec:10.3f} {dec/1e3/wall:11.3f} {pre/wall:12.3f}')
if __name__ == "__main__": main()
