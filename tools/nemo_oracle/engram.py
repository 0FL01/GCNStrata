"""Independent NumPy V3 reference for public samples from nemo-engram."""
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np

PIN = 'a4b95bbabaaa4d95b4cba3642d9ec34ac1f1c7d3381f53ec331beeb3f335601c'
TAU = np.float32(.705)
SAMPLE = np.dtype([('pos', '<u4'), ('raw', '<f4'), ('gate', '<f4'),
                   ('q', [('d', '<f2'), ('x', 'i1', 32)], 192),
                   ('h', '<f4', 3072), ('delta', '<f4', 3072)])


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def bf16(x):
    u = x.view(np.uint32)
    return ((u + 0x7fff + ((u >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)


def norm(x, gain):
    inv = np.float32(1) / np.sqrt((x * x).mean(axis=1, keepdims=True) + np.float32(1e-5))
    return x * inv * gain


def compare(root, path):
    with path.open('rb') as f:
        magic, count = struct.unpack('<8sI', f.read(12))
        require(magic == b'ENGRAMV3' and 3 <= count <= 21, 'bad probe header')
        s = np.fromfile(f, SAMPLE, count)
        require(len(s) == count and not f.read(1), 'bad probe length')
    require(len(np.unique(s['pos'])) == count, 'duplicate position')
    img = (root / 'adapter/nemochonk95b_engram_l1_graft_v3.safetensors').read_bytes()
    require(hashlib.sha256(img).hexdigest() == PIN, 'wrong V3 SHA256')
    base = 8 + struct.unpack_from('<Q', img)[0]
    hdr = json.loads(img[8:base])

    def tensor(name):
        info = hdr['layer1.engram_graft.' + name]
        lo, hi = info['data_offsets']
        view = memoryview(img)[base + lo:base + hi]
        if info['dtype'] == 'BF16':
            x = np.frombuffer(view, '<u2').astype(np.uint32)
            x <<= 16
            return x.view(np.float32).reshape(info['shape'])
        return np.frombuffer(view, '<f4').reshape(info['shape'])

    q = s['q']
    valid = np.any(q.copy().view('u1'), axis=1)
    e = (q['d'].astype(np.float32)[..., None] * q['x']).reshape(count, 6144)
    x = bf16(norm(e, tensor('norm_e.weight')))
    k = bf16(x @ tensor('w_key.weight').T)
    v = bf16(x @ tensor('w_val.weight').T)
    h_n = norm(s['h'], tensor('norm_h.weight'))
    k_n = norm(k, tensor('norm_k.weight'))
    z = (h_n * k_n).sum(axis=1) / np.sqrt(np.float32(3072)) + tensor('gate_bias')
    raw = np.float32(1) / (np.float32(1) + np.exp(-z))
    on = valid & (raw >= TAU)
    gate = np.where(on, raw, np.float32(0))
    delta = (gate * tensor('gamma'))[:, None] * v
    for a in (s['h'], s['raw'], s['gate'], s['delta'], x, k, v, raw, delta):
        require(np.isfinite(a).all(), 'nonfinite oracle or GPU data')
    require(on.any() and (valid & ~on).any() and (~valid).any(), 'missing gate coverage')
    err = np.abs(s['raw'] - raw)
    diff = s['delta'][on] - delta[on]
    rel = np.linalg.norm(diff, axis=1) / np.linalg.norm(delta[on], axis=1)
    peak = np.max(np.abs(diff), axis=1) / np.max(np.abs(delta[on]), axis=1)
    print(f'samples={count} fired={on.sum()} max_gate_err={err.max():.7g} '
          f'max_delta_rel_l2={rel.max():.7g} max_delta_rel_peak={peak.max():.7g}')
    for mask in (valid & ~on, on):
        i = np.argmin(np.where(mask, np.abs(raw - TAU), np.inf))
        print(f"nearest pos={s['pos'][i]} cpu={raw[i]:.8f} gpu={s['raw'][i]:.8f}")
    require(np.array_equal(s['gate'], np.where(valid & (s['raw'] >= TAU), s['raw'], 0)),
            'wrong applied GPU gate')
    require(np.array_equal(on, s['gate'] != 0), 'CPU/GPU threshold flip')
    require(not s['delta'][~on].any(), 'nonzero rejected delta')
    require(err.max() <= 5e-4 and rel.max() <= 1e-3 and peak.max() <= 8e-3,
            'BF16 projection or gate outside tolerance')
    print('NumPy V3 PASS')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('usage: engram.py BUNDLE_ROOT samples.bin')
    with np.errstate(divide='raise', invalid='raise', over='raise'):
        compare(Path(sys.argv[1]), Path(sys.argv[2]))
