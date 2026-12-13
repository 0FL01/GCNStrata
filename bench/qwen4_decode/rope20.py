"""Swift20 paired QSA RoPE; derived from swift20-tiles/tile20.py.
CPU: python3 -B rope20.py check. With both inherited lab leases:
python3 -Bu rope20.py OUT guard|warm (guard is never a timing arm).
"""

import fcntl
import swift19_abba as abba
from swift19_abba import RD, FRESH, KEY, INPUTS, pin, price
from collections import Counter
import json
import os
from pathlib import Path
import re
import runpy
from swift19_ids import SHA, verify
import sys

HOME = RD/'swift20-rope-r1'
ELF = 'd4c15b0ef18b55c6fc1f173f2cc5e9eabf47d301572302a3a2f30657def8feb2'
CONFIG = 'd4ff69c4deee9bbf4fba1dd935e86fcbe32155e94dbf7902a667328739c9ffe5'


def guard_census(log, rows):
    # R19 starts each request at T1. Compare actual paired issues against
    # adaptive native window counts, not against graph-capture messages.
    pattern = (r'^SWIFT_ROPE2 PASS dev=([0-3]) T=([2468]) pos0=(\d+) pairs=(\d+) '
               r'owners=(\d+),(\d+),(\d+) words=(\d+),(\d+),(\d+)$')
    seen = [Counter() for _ in range(4)]
    pairs = 0
    assert 'SWIFT_ROPE2 FAIL' not in log
    for record in re.findall(pattern, log, re.M):
        dev, t, pos, n, q, k, i, rq, rk, ri = map(int, record)
        assert n > 0 and n % (t // 2) == 0
        assert (q, k, i) == (16*n, 2*n, 4*n)
        assert (rq, rk, ri) == (512*q, 512*k, 256*i)
        seen[dev][t, pos] += 1
        pairs += n
    assert all(card == seen[0] for card in seen)
    expected = {t: sum(row['diagnostics']['widths']['noninitial_counts'][t-1] for row in rows)
                for t in (2, 4, 6, 8)}
    assert log.count('SWIFT_ROPE2 PASS') == 4 * sum(expected.values())
    assert all(sum(count for (width, _), count in seen[0].items() if width == t) == n
               for t, n in expected.items())
    assert pairs == 10 * sum(t//2 * n for t, n in expected.items()) > 0
    return dict(windows=expected, pairs=pairs, words=[8192*pairs, 1024*pairs, 1024*pairs])


if __name__ == '__main__':
    if not __debug__ or Path.cwd() != HOME:
        raise SystemExit('run without -O in the final lab')
    os.umask(0o077)
    check = sys.argv[1:] == ['check']
    if not check:
        assert len(sys.argv) == 3 and sys.argv[2] in ('guard', 'warm')
        assert re.fullmatch('[a-zA-Z0-9_-]+', sys.argv[1])
        out = HOME/sys.argv[1]
        for fd, lock in ((9, RD/'gpu.lock'), (8, RD.parent/'gpu.lock')):
            assert os.path.samestat(os.fstat(fd), lock.stat())
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    dual = runpy.run_path(str(pin(RD/'swift18-dual/screen.py',
                                  '2271d7f4a860e338e512ec91c535246f5474ac42f2c57e0285ad0dd3d51cce63')))
    donor = pin(RD/'swift13-fixed/bound-fd.py', dual['DONOR']).read_text()
    pin(RD/'warm-oracle/warm_oracle.py', dual['ORACLE'])
    readers = RD/'swift13-fixed/source/bench/qwen4_decode'
    pin(readers/'profile_native.py', '2bf284e92e15deead1929b51f6594776f95bd392cca8ef6563751754fec10077')
    pin(readers/'native_protocol.py', 'e6006ae87922db4c15b5a82a4ddbd7c70dec622414fc55190624dcf751e7a715')
    # Reuse the pinned Swift native controls only. Never load the schedule wrapper.
    ns = dict(__file__=__file__)
    exec(donor.split('prior = R /')[0], ns)
    w, q, profile = (ns[k] for k in ('w', 'q', 'profile'))
    w.ELF = pin(HOME/'build/strata', ELF)
    abba.profile, abba.q = profile, q
    cfg = json.loads(pin(RD/'pp-screen-r1/swift19.json', CONFIG).read_bytes())
    profile.validate_cache_policy(cfg['args'], True)
    assert cfg['exe'] == '/qualified-strata'
    draft = pin(Path(cfg['env']['STRATA_DFLASH2']), dual['PINS']['mix18'][1])
    ids = pin(Path(cfg['env'][KEY]), SHA)
    allowed = {'original': verify(ids)}
    synthetic = list(map(json.loads, pin(INPUTS/'fresh.private.jsonl', FRESH).read_text().splitlines()))
    assert len(synthetic) == 13 and all(q.ids_sha(r['ids']) == r['input_sha256'] for r in synthetic)
    assert [r['case'] for r in synthetic[1:3]] == ['ru-beekeeping', 'ru-restoration']
    if check:
        print('pins OK', CONFIG, ELF, SHA, 'warm rows', len(ns['rows']), 'fresh', len(synthetic))
        sys.exit()
    model, scope = 'swift19', sys.argv[2]
    w.MOUNTS += (draft, ids)
    guard = scope == 'guard'
    rows, reference = ns['rows'], ns['refs']['swift']
    out.mkdir(mode=0o700)
    schedule = ('guard',) if guard else ('off', 'on', 'on', 'off')
    results = {v: [] for v in schedule}
    for i, variant in enumerate(schedule):
        env = cfg['env'].copy()
        pin(ids, SHA)
        assert not any(key.startswith('STRATA_SWIFT_ROPE2') for key in env)
        if variant != 'off':
            env['STRATA_SWIFT_ROPE2'] = '1'
        if guard:
            env['STRATA_SWIFT_ROPE2_CHECK'] = '1'
        arm = out/f'{i}-{variant}'
        pin(w.ELF, ELF)
        w.gpu_guard(9)
        try:
            result, startup = w.one_arm(arm, 'clean', 0, cfg['args'], env, rows)
        finally:
            if guard and (arm/'native.private.log').exists():
                for line in (arm/'native.private.log').read_text(errors='replace').splitlines():
                    if line.startswith('SWIFT_ROPE2 FAIL '):
                        print(line, file=sys.stderr, flush=True)
        match = profile.compare(reference, result, warm=True)
        log = (arm/'native.private.log').read_text()
        n = 24576
        assert log.count(f'DFlash2 HEAD4 active: Q8 owners=0,1,2,3 rows={n} ') == 1
        front = sorted(re.findall(r'^QSA_FRONT capture (dev=\d+ T=\d+ groups=\d+) qkv=1 index=1 gate=1$', log, re.M))
        active = sorted(re.findall(r'^SWIFT_ROPE2 capture (dev=\d+ T=\d+ groups=\d+) check=(\d)$', log, re.M))
        assert front and {x.split()[0] for x in front} == {f'dev={d}' for d in range(4)}
        assert active == ([] if variant == 'off' else [(x, str(int(guard))) for x in front])
        if guard:
            counts = guard_census(log, result)
            q.dump(arm/'guard.json', counts)
            print('SWIFT_ROPE2 COVERAGE', counts, flush=True)
        else:
            assert 'SWIFT_ROPE2 PASS' not in log and 'SWIFT_ROPE2 FAIL' not in log
        probe = dual['activation'](log, model, result)
        counts = re.findall(r'^DFlash2 HEAD4 compact=(\d+) backoff=(\d+) misses=(\d+)$', log, re.M)
        assert log.count('DFlash2 HEAD4 shortlist=98304 backoff_positions=32') == 1
        assert len(counts) == len(result)
        for j, row in enumerate(result):
            d = row['diagnostics']['dflash']
            widths = row['diagnostics']['widths']
            if counts:
                compact, backoff, misses = map(int, counts[j])
                assert compact + backoff == d['asks'] and misses <= backoff and bool(misses) == bool(backoff)
            else:
                compact = backoff = misses = 0
            row.update(compact=compact, backoff=backoff, misses=misses)
            assert d['capacity'] == 0 and widths['cost_mode'] == 'micro4-median'
            assert d['asks'] == d['windows'] - 1 == sum(widths['noninitial_counts'])
            assert row['generated'] == len(row['tokens']) and row['output_sha256'] == q.ids_sha(row['tokens'])
        z = price(result[1:], allowed)
        assert (z['generated'], z['read_n'], z['reused']) == (1235, 2761, 4126)
        q.dump(arm/'matched.private.json', dict(elf=ELF, model=model, variant=variant, matched=match,
                                                stats=z, probe=probe, startup_s=startup))
        results[variant].extend(result[1:])
        print('RESULT', i, variant, z, flush=True)
    if guard:
        print('Guard matched all warm rows; excluded from pricing.')
        sys.exit()
    prices = {}
    for variant, group in results.items():
        mid = len(rows)-1
        prices[variant] = dict(pooled=price(group, allowed), turns=[price(group[j::mid], allowed) for j in range(mid)])
        print(variant, prices[variant]['pooled'])
        assert prices[variant]['pooled']['compact'] > 0
    q.dump(out/'prices.json', dict(model=model, scope=scope, config=CONFIG, elf=ELF, ids=SHA, prices=prices))
