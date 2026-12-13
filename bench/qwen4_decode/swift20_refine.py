"""amude only, in ~/strata-rd/swift20-refine. Supply the expected ELF SHA256.
CPU: python3 -B source/bench/qwen4_decode/swift20_refine.py SHA check
With inherited exclusive leases 9/8: replace check by NEW_DIR warm.
No service control. Private native logs contain token IDs. Never publish them.
"""
from collections import Counter
import hashlib
import math
from pathlib import Path
import re
import sys


def progress(proposals, truth, width):
    # The pending anchor is consumed, but the terminal output never becomes
    # an anchor. Do not count unobservable matches beyond STOP or length.
    for i, (x, y) in enumerate(zip(proposals[:width-1], truth), 1):
        if x != y:
            return i
    return min(width, len(truth))


def score(rows, log, clean_ms):
    records = iter(line.split()[1:] for line in log.splitlines() if line.startswith('SWIFT20 '))
    stats = Counter()
    for index, row in enumerate(rows):
        tokens = row['tokens']
        next_anchor = 1
        counts = [0] * 8
        for _ in range(row['diagnostics']['dflash']['asks']):
            record = next(records)
            assert len(record) == 20
            offset, pos, anchor, width = map(int, record[:4])
            extra, sham = map(float, record[4:6])
            assert all(math.isfinite(x) and x > 0 for x in (extra, sham))
            ordinary, refined = list(map(int, record[6:13])), list(map(int, record[13:]))
            assert offset == next_anchor < len(tokens) and anchor == tokens[offset-1]
            assert pos == row['read_n'] + row['reused'] + offset - 1
            assert ordinary[0] == refined[0] and 1 <= width <= 8
            counts[width-1] += 1
            truth = tokens[offset:offset+8]
            next_anchor += progress(ordinary, truth, width)
            if index:  # seed checked, excluded from economics
                stats.update(asks=1, extra_ms=extra, sham_ms=sham, changed=int(ordinary != refined))
                for name, w in [('offered', width), ('b8', 8)]:
                    a, b = (progress(seq, truth, w) for seq in (ordinary, refined))
                    stats[name+'_base'] += a
                    stats[name+'_refined'] += b
                    stats[name+'_longer'] += int(b > a)
                    stats[name+'_shorter'] += int(b < a)
        assert next_anchor == len(tokens) and counts == row['diagnostics']['widths']['noninitial_counts']
    assert next(records, None) is None
    n = sum(r['generated'] for r in rows[1:])
    assert stats['offered_base'] == n - len(rows) + 1 and clean_ms > 0
    stats['extra_mean_ms'] = stats['extra_ms'] / stats['asks']
    stats['sham_mean_ms'] = stats['sham_ms'] / stats['asks']
    # Marginal screen only: price each saved token at the entire clean average,
    # ignoring width changes and extra verification. Not a counterfactual walk.
    stats['break_even_extra_tokens'] = stats['extra_ms'] * n / clean_ms
    stats['delta_offered'] = stats['offered_refined'] - stats['offered_base']
    stats['delta_b8'] = stats['b8_refined'] - stats['b8_base']
    return dict(stats)


def setup():
    if not __debug__ or Path.cwd() != Path('/home/radneon/strata-rd/swift20-refine'):
        raise SystemExit('wrong lab or optimized Python')
    home = Path.cwd()
    donor = home.parent/'swift19-final'
    for name, sha in {
        'swift19_final.py': '9e6d86cfa5096c737318e8879c72f3f6bbf08020c74fc9c1c835cb0e6003649f',
        'swift19_abba.py': 'f0c36db3eb99e1d3d15aa75ffc2edf8e51488ccd5e634326c3f18cc5ec4bf11e',
        'swift19_ids.py': '744793934852bd8da94e7bce264dca618971116baffa22eccb9f3f7fc578b439',
    }.items():
        assert hashlib.sha256((donor/name).read_bytes()).hexdigest() == sha
    sys.path.insert(0, str(donor))
    elf = sys.argv.pop(1)
    assert re.fullmatch('[a-f0-9]{64}', elf)
    assert sys.argv[1:] == ['check'] or (len(sys.argv) == 3 and sys.argv[2] == 'warm')
    # Run the pinned native setup verbatim except lab and expected binary.
    # Includes both lease checks, config, weights, rows and reference pins.
    prefix, marker, _ = (donor/'swift19_final.py').read_text().partition('    results = {')
    assert marker
    prefix = prefix.replace("HOME = RD/'swift19-final'", 'HOME = Path.cwd()')
    prefix = re.sub(r"^ELF = '[a-f0-9]{64}'$", f"ELF = '{elf}'", prefix, flags=re.M)
    ns = dict(__file__=str(donor/'swift19_final.py'), __name__='__main__')
    exec(prefix, ns)
    assert ns['HOME'] == home and ns['ELF'] == elf
    return ns


def main():
    s = setup()
    w, q, profile, cfg = (s[k] for k in ('w', 'q', 'profile', 'cfg'))
    ref = s['reference']
    report = dict(elf=s['ELF'], config=s['CONFIG'])
    for variant in ('control', 'shadow'):
        arm = s['out']/variant
        env = cfg['env'].copy()
        assert 'STRATA_SWIFT20_SHADOW' not in env
        if variant == 'shadow':
            env['STRATA_SWIFT20_SHADOW'] = '1'
        s['pin'](s['ids'], s['SHA'])
        s['pin'](w.ELF, s['ELF'])
        w.gpu_guard(9)
        rows, _ = w.one_arm(arm, 'clean', 0, cfg['args'], env, s['rows'])
        profile.compare(ref, rows, warm=True)
        ref = rows
        log = (arm/'native.private.log').read_text()
        s['dual']['activation'](log, 'swift19', rows)
        assert log.count('DFlash2 HEAD4 active: Q8 owners=0,1,2,3 rows=24576 ') == 1
        assert log.count('DFlash2 HEAD4 shortlist=98304 backoff_positions=32') == 1
        counts = re.findall(r'^DFlash2 HEAD4 compact=(\d+) backoff=(\d+) misses=(\d+)$', log, re.M)
        for r, count in zip(rows, counts, strict=True):
            d = r['diagnostics']['dflash']
            widths = r['diagnostics']['widths']
            compact, backoff, misses = map(int, count)
            assert compact + backoff == d['asks'] and misses <= backoff and bool(misses) == bool(backoff)
            r.update(compact=compact, backoff=backoff, misses=misses)
            assert d['capacity'] == 0 and widths['cost_mode'] == 'micro4-median'
            assert d['asks'] == d['windows']-1 == sum(widths['noninitial_counts'])
            assert r['generated'] == len(r['tokens']) and r['output_sha256'] == q.ids_sha(r['tokens'])
        z = s['price'](rows[1:], s['allowed'])
        assert (z['generated'], z['read_n'], z['reused']) == (1235, 2761, 4126) and z['compact'] > 0
        report[variant] = z
        if variant == 'control':
            assert 'SWIFT20 ' not in log
            clean_ms = sum(r['tg_ms'] for r in rows[1:])
        else:
            report['screen'] = score(rows, log, clean_ms)
            print('Paired baseline anchors, NOT end-to-end speed:', report['screen'])
    q.dump(s['out']/'summary.json', report)


if __name__ == '__main__':
    main()
