"""CPU-only audit, or generate projection specializations from the actual HC5 TU."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path


def audit(pack):
    import numpy as np
    index = {x[0]: x for line in (pack / 'index.txt').read_text().splitlines()
             if (x := line.split()) and not x[0].startswith('#')}
    # Table keyed by every BF16 bit pattern; compare sign-preserving FP32 bits.
    raw = np.arange(65536, dtype=np.uint32) << 16
    with np.errstate(all='ignore'):
        h = raw.view(np.float32).astype(np.float16)
        ok = np.isfinite(h) & (h.astype(np.float32).view(np.uint32) == raw)
    hist = np.zeros(65536, dtype=np.int64)
    count = 0
    for layer in range(40):
        for half in ('attn', 'ffn'):
            for proj, k, m in [('down', 8192, 256), ('inject', 8192, 4), ('up', 256, 8192)]:
                name = f'blk.{layer}.hc_{half}_{proj}.weight'
                x = index[name]
                file, kind, offset, size = map(int, x[1:5])
                if (kind, size, int(x[7]), int(x[8])) != (4, k*m*2, k, m):
                    raise ValueError(name)
                path = pack / {0: 'dense.bin', 3: 'extra.bin'}[file]
                w = np.fromfile(path, dtype='<u2', count=k*m, offset=offset)
                if w.size != k*m:
                    raise ValueError('short read ' + name)
                bins = np.bincount(w, minlength=65536)
                if bins[~ok].sum():
                    print(name, int(bins[~ok].sum()), 'non-exact')
                hist += bins
                count += 1
    sub = (np.abs(h) < np.finfo(np.float16).tiny) & (h != 0)
    print(json.dumps(dict(kind='mix7_audit', tensors=count, weights=int(hist.sum()),
                          unique=int((hist > 0).sum()), nonexact=int(hist[~ok].sum()),
                          negative_zero=int(hist[32768]), zeros=int(hist[raw.view(np.float32) == 0].sum()),
                          subnormals=int(hist[sub].sum()))))
    if hist[~ok].sum():
        raise SystemExit(1)


def isa(path):
    """Check static dot chains even when clang interleaves independent dots."""
    text = path.read_text()
    for tag, expected in [('gr_one_kernelILi2ELb1ELi1ELb1', 0), ('gr_mix7ILi2ELb1ELi1ELb1ELb0', 4),
                          ('gr_mix7ILi2ELb1ELi1ELb1ELb1', 12)]:
        start = re.search(r'^_Z\w*' + tag + r'\w*:', text, re.M)
        if not start:
            raise ValueError('missing kernel ' + tag)
        code = text[start.end():].split('.end_amdhsa_kernel', 1)[0]
        for mode in ('32', '16_64'):
            if '.amdhsa_float_denorm_mode_' + mode + ' 3' not in code:
                raise ValueError('denorm mode ' + mode)
        ops = Counter(re.findall(r'^\s*(v_\w+)\s', code, re.M))
        live = {}
        dots = 0
        for line in code.splitlines():
            if 'v_fma_mix_f32' not in line:
                continue
            op = re.fullmatch(r'v_fma_mix_f32 (v\d+), (v\d+), v\d+, (0|v\d+) '
                              r'(op_sel:\[1,0,0\] )?op_sel_hi:\[1,0,0\]', line.strip())
            if not op:
                raise ValueError('unexpected selector ' + line)
            dst, w, acc, high = op.groups()
            n, last = (0, None) if acc == '0' else live.pop(acc)
            if bool(high) != bool(n % 2) or (high and last != w) or dst in live:
                raise ValueError('broken dot chain ' + line)
            if n == 7:
                dots += 1
            else:
                live[dst] = (n+1, w)
        if live or dots != expected or any('dot2' in op or 'cvt_f32_f16' in op for op in ops):
            raise ValueError('unexpected projection lowering ' + tag)
        print(json.dumps(dict(kind='mix7_isa', kernel=tag, dot8_chains=dots,
                              mix=ops['v_fma_mix_f32'], and32=ops['v_and_b32_e32'],
                              shift32=ops['v_lshlrev_b32_e32'], add32=ops['v_add_f32_e32'],
                              mul32=ops['v_mul_f32_e32'], mov32=ops['v_mov_b32_e32'])))


def generate():
    src = (Path(__file__).resolve().parents[2] / 'src/kernels/cuda/fused_gr.cu').read_text()
    def body(name):
        pos = src.index(' ' + name + '(')
        return src[src.rindex('template <', 0, pos):src.index('\n}', pos)+2]
    def sub(s, old, new, n=1):
        if s.count(old) != n:
            raise ValueError('HC5 source changed: ' + old)
        return s.replace(old, new)
    down = sub(body('down_staged_body'), 'down_staged_body', 'mix_down')
    down = sub(down, 'const Bf16x8 wvq = unpack8(wv[q]);', 'const uint4 wvq = wv[q];')
    down = sub(down, 'dot8u(', 'mix8u(')
    up = sub(body('up_fast_body'), 'up_fast_body', 'mix_up')
    up = sub(up, 'dot8(', 'mix8(', 5)
    one = sub(body('gr_one_kernel'), 'gr_one_kernel', 'gr_mix7')
    one = sub(one, 'bool UCOL = true', 'bool UCOL, bool MixUp')
    one = sub(one, 'down_staged_body<', 'mix_down<', 2)
    line = next(x for x in one.splitlines() if 'up_fast_body<true, UPT>' in x).strip()
    one = sub(one, line, 'if constexpr (MixUp) ' + line.replace('up_fast_body', 'mix_up') + '\n        else ' + line)
    print('// Generated from fused_gr.cu by hc_mix7.py', down, up, one, sep='\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--isa', type=Path, metavar='GFX906_ASM')
    group.add_argument('--audit', type=Path, metavar='PACK')
    args = parser.parse_args()
    if args.audit:
        audit(args.audit)
    elif args.isa:
        isa(args.isa)
    else:
        generate()
