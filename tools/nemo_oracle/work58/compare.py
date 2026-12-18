"""Conditional CPU vs GPU bridge58 (GPU prefix not verified). Check required tensors even when absent from BOTH runs."""
import argparse
import hashlib
from pathlib import Path
import numpy as np

END = 350000
PRE = END - 3
HEADER = [0x3933424e, 1, PRE, END, 44, PRE-1]
STATE_BYTES = (24 + END*4 + 3072*4 + 44*8 + 32*(3*16896+196608)*4 + (9*PRE-1)*1280)
DSA = {5, 9, 14, 19, 24, 29, 34, 38}
DENSE = {1, 3, 41, 43}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(root, name, count, ext='f32'):
    path = root / f'{name}.{ext}'
    dtype = {'f32': '<f4', 'f16': '<f2', 'u32': '<u4'}[ext]
    require(path.stat().st_size == count * np.dtype(dtype).itemsize, f'bad size {path}')
    v = np.fromfile(path, dtype=dtype)
    require(v.size == count and np.isfinite(v).all(), f'bad values {path}')
    return v if ext == 'u32' else v.astype(np.float64)


def selection(cpu, gpu, pre, il, n):
    tag = f'{il:02}'
    a = read(cpu, pre+'sel'+tag, 2048, 'u32')
    b = read(gpu, pre+'sel'+tag, 2048, 'u32')
    keys = read(gpu, pre+'keys'+tag, n, 'u32')
    sc = read(cpu, pre+'score'+tag, n)
    for ids in a, b:
        require(ids.max() < n and np.unique(ids).size == 2048, f'{pre}{tag}: invalid IDs')
    # ds4 sorts; GPU compacts, so only compare sets. Equal scores prefer earlier IDs.
    require(np.array_equal(a, np.argsort(-sc, kind='stable')[:2048]), f'{pre}{tag}: CPU topk')
    require(np.array_equal(np.sort(b), np.sort(np.argsort(~keys, kind='stable')[:2048])),
            f'{pre}{tag}: GPU topk')
    bits = np.where(keys >> 31, keys ^ np.uint32(0x80000000), ~keys)
    gs = bits.view('<f4').astype(np.float64)
    require(np.isfinite(gs).all(), f'{pre}{tag}: nonfinite score')
    only_cpu, only_gpu = np.setdiff1d(a, b), np.setdiff1d(b, a)
    diff = np.concatenate((only_cpu, only_gpu))
    gpu_cut = gs[b].min()
    gap = np.abs(sc[diff] - sc[a[-1]]).max(initial=0.)
    print(f'{pre}sel{tag} n={n} overlap={2048-len(only_cpu)}/2048 self={int(n-1 in a)}/{int(n-1 in b)} '
          f'cutCPU={sc[a[-1]]:.7g} cutGPU={gpu_cut:.7g} disputedMaxDistCPU={gap:.7g} '
          f'disputedMaxDistGPU={np.abs(gs[diff]-gpu_cut).max(initial=0.):.7g} '
          f'cpuOnly={only_cpu.tolist()} gpuOnly={only_gpu.tolist()}')
    return sc, gs


def compare(args):
    cpu, gpu = args.cpu, args.gpu
    require((gpu/'state.bin').stat().st_size == STATE_BYTES, 'snapshot size')
    with (gpu/'state.bin').open('rb') as f:
        header = np.fromfile(f, '<i4', 6)
        ids = np.fromfile(f, '<i4', END)
    require(header.tolist() == HEADER, 'header')
    expected = list(map(int, args.ids.read_text().split()[:END]))
    require(len(expected) == END and np.all((0 <= ids) & (ids < 262144)) and ids.tolist() == expected, 'wrong input IDs')
    print('ids_le_i32_sha256', hashlib.sha256(ids.tobytes()).hexdigest(), 'suffix', expected[-3:])
    limits = {'b': args.max_block, 'mqa': args.max_mqa, 'kl': args.max_kl}
    failures, peaks = [], {}

    def metric(kind, name, a, b):
        d = a-b
        ref = np.sqrt(np.sum(a*a))
        rel = np.sqrt(np.sum(d*d))/max(ref, 1e-30)
        peak = np.max(np.abs(d))
        peaks[kind] = max(peaks.get(kind, (-1, '')), (rel, name))
        if limits.get(kind) is not None and rel > limits[kind]:
            failures.append(name)
        extra = ''
        if kind in ('logits', 'mtp'):
            x, y = a-a.max(), b-b.max()
            p = np.exp(x)
            kl = np.sum(p*(x-y))/p.sum()+np.log(np.exp(y).sum()/p.sum())
            extra = f' top1={a.argmax()}/{b.argmax()} KL={kl:.9g}'
            if args.require_top1 and a.argmax() != b.argmax():
                failures.append(name+':top1')
            if args.max_kl is not None and kl > args.max_kl:
                failures.append(name+':KL')
        print(f'{name} relL2={rel:.8g} maxAbs={peak:.8g} refL2={ref:.8g}{extra}')

    for pos in range(PRE, END):
        pre = f'p{pos}_'

        def pair(kind, size, il=None, fmt='f32'):
            name = pre+kind+('' if il is None else f'{il:02}')
            metric(kind, name, read(cpu, name, size), read(gpu, name, size, fmt))

        pair('embed', 9216)
        for il in range(45):
            if il in DSA or il == 44:
                n = pos + (il != 44)
                if n > 2048:
                    metric('score', pre+f'score{il:02}', *selection(cpu, gpu, pre, il, n))
                pair('kv', 512, il, 'f16')
                pair('ik', 128, il, 'f16')
                pair('mqa', 4096, il)
            elif il not in DENSE and pos == END-1:
                name = pre+f'matrix{il:02}'
                mat = read(gpu, name, 196608).reshape(24, 64, 128)
                metric('matrix', name, read(cpu, name, mat.size), mat.transpose(0, 2, 1).ravel())
                hist = read(gpu, pre+f'history{il:02}', 3*16896).reshape(3, -1)
                for kind, v in zip(('qh', 'kh', 'vh'), np.split(hist, [3072, 12288], axis=1)):
                    name = pre+kind+f'{il:02}'
                    metric(kind, name, read(cpu, name, v.size), v.ravel())
            if il < 44:
                if il not in DENSE:
                    pair('wo', 3072, il)
                    pair('mix', 9216, il)
                pair('b', 9216, il)
        pair('norm', 3072)
        pair('logits', 262144)
        pair('mtp', 262144)
    for kind, (v, name) in sorted(peaks.items()):
        print(f'max_relL2 {kind} {v:.9g} {name}')
    if failures:
        raise SystemExit('numeric failures: '+', '.join(failures))
    print('complete: 132 blocks, 24 trunk + 3 MTP MQA, 27 sparse sets, 6 full-vocab logits (KL CPU||GPU);',
          'limits', limits, 'require_top1', args.require_top1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ('cpu', 'gpu', 'ids'):
        ap.add_argument(arg, type=Path)
    for arg in ('block', 'mqa', 'kl'):
        ap.add_argument('--max-'+arg, type=float)
    ap.add_argument('--require-top1', action='store_true')
    args = ap.parse_args()
    for v in (args.max_block, args.max_mqa, args.max_kl):
        if v is not None and not (0 <= v < float('inf')):
            ap.error('expected finite nonnegative limits')
    compare(args)
