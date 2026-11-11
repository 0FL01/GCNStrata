#!/usr/bin/env python3
"""Parse iteration-4 micro evidence and apply the frozen usefulness rule."""
import json, re, statistics
from pathlib import Path

I4 = Path('/home/radneon/strata-rd/iq4nl-20261111-iter4')
E = I4 / 'evidence'
LINE = re.compile(
    r'layer\s+(\d+)\s+(\S+)\s*/\s*(\S+)\s+G\s+(\d+)\s+T\s+(\d+)\s+\|\s+'
    r'mode\s+(\d+):\s+all\s+([\d.]+)\s+us\s+gu\s+([\d.]+)\s+us.*?down\s+([\d.]+)\s+us\s+\([^)]*\)\s+\|\s+'
    r'mode\s+(\d+):\s+all\s+([\d.]+)\s+us\s+gu\s+([\d.]+)\s+us.*?down\s+([\d.]+)\s+us\s+\([^)]*\)\s+\|\s+(.+)$')

def cells(gpu):
    out = []
    for f in sorted(E.glob('micro-g%d-L*-T*.out' % gpu)):
        m = re.search(r'micro-g%d-L(\d+)-T(\d+)\.out$' % gpu, f.name)
        L, T = int(m.group(1)), int(m.group(2))
        text = f.read_text()
        hit = None
        for line in text.splitlines():
            mm = LINE.search(line)
            if mm:
                hit = mm
        assert hit, f
        ref_mode, cand_mode = int(hit.group(6)), int(hit.group(10))
        down_ref, down_cand = float(hit.group(9)), float(hit.group(13))
        label = hit.group(14).strip()
        assert ref_mode == 16 and cand_mode == 17, f
        nxt = E / ('micro-g%d-L%d-T%d.err' % (gpu, L, T))
        rc_err = nxt.stat().st_size if nxt.exists() else -1
        out.append({'layer': L, 'T': T, 'gu_type': hit.group(2), 'd_type': hit.group(3),
                    'down16_us': down_ref, 'down17_us': down_cand,
                    'speedup_pct': (1.0 - down_cand / down_ref) * 100.0,
                    'bitwise_equal': label == 'bitwise equal', 'nonfinite': 'NONFINITE' in text,
                    'bench_exit_ok': '0 differing' in text, 'stderr_bytes': rc_err})
    return out

def parse_mixed(gpu):
    out = []
    for f in sorted(E.glob('micro-g%d-L*-mixedT8.out' % gpu)):
        m = re.search(r'micro-g%d-L(\d+)-mixedT8\.out$' % gpu, f.name)
        L = int(m.group(1))
        text = f.read_text()
        hit = None
        for line in text.splitlines():
            mm = LINE.search(line)
            if mm: hit = mm
        assert hit, f
        out.append({'layer': L, 'T': 8, 'mixed': True,
                    'down16_us': float(hit.group(9)), 'down17_us': float(hit.group(13)),
                    'speedup_pct': (1.0 - float(hit.group(13)) / float(hit.group(9))) * 100.0,
                    'bitwise_equal': hit.group(14).strip() == 'bitwise equal',
                    'nonfinite': 'NONFINITE' in text, 'bench_exit_ok': '0 differing' in text})
    return out

def ctest(gpu):
    f = E / ('micro-g%d-ctest17.out' % gpu)
    t = f.read_text() if f.exists() else ''
    ok = '100% tests passed' in t and 'tests failed' not in t and ' Passed ' in t
    return {'passed': ok, 'summary': [l for l in t.splitlines() if 'tests passed' in l or 'tests failed' in l]}

res = {'rule': 'median down-phase speedup over T2/T3/T4 cells on both GPUs >= 1.0% and exceeds the '
               'largest absolute T1 (singleton, unpatched) down-phase delta; all cells finite and bitwise equal',
       'per_gpu': {}, 'verdict': None}
all_ok = True
medians = {}
t1max = {}
for gpu in (0, 1):
    c = cells(gpu)
    mixed = parse_mixed(gpu)
    assert len(c) == 12, (gpu, len(c))
    t234 = [x for x in c if x['T'] in (2, 3, 4)]
    t1 = [x for x in c if x['T'] == 1]
    med = statistics.median(x['speedup_pct'] for x in t234)
    t1d = max(abs(x['speedup_pct']) for x in t1)
    medians[gpu] = med
    t1max[gpu] = t1d
    ok = all(x['bitwise_equal'] and x['nonfinite'] is False and x['bench_exit_ok'] and x.get('stderr_bytes', 0) == 0
             for x in c + mixed)
    all_ok = all_ok and ok
    ct = ctest(gpu)
    all_ok = all_ok and ct['passed']
    res['per_gpu'][str(gpu)] = {'cells': c, 'mixed_t8': mixed, 'ctest_mode17': ct,
                                'median_down_speedup_pct_t2_t3_t4': round(med, 4),
                                'max_abs_t1_down_delta_pct': round(t1d, 4),
                                'all_bitwise_finite_exit_ok': ok}
res['all_parity_ok'] = all_ok
res['useful_micro_gain'] = all(m >= 1.0 and m > t1max[g] for g, m in medians.items())
res['verdict'] = ('PASS: proceed to bounded C17 prefix' if res['useful_micro_gain'] and all_ok
                  else 'REJECT: no useful measured micro gain under the frozen rule; no prefix/long runs')
print(json.dumps(res, indent=2))
(I4 / 'evidence' / 'micro-decision.json').write_text(json.dumps(res, indent=2) + '\n')
