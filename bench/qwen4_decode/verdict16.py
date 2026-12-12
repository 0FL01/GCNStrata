"""Swift16 live-width native gate on amude, only after maintenance admission.
Use inherited RD and host locks (9,8). No recorded proposals or forced widths.
"""
import hashlib
import math
import os
import re
import sys
import time
from pathlib import Path

ELF = '7b09ba17483de7ab7560def5ac211130d6c5a1dfba695caf06c2cc6e3985cdb4'
R15 = 'fb28e20c8b3eb98a7e6576b3ac0d644d8916a70d74082ec7dcb0be52deeb7389'
DONOR = 'e82e0052a9e75fdb482d29e0de1c2ada1e2e99e78c3829950b7483507b1fe075'
ORACLE = 'f3123d5354eb653c4eda182521b442bee0e0ed2b05498160a53b2e0148a4ab89'
PLANS = {'check': ['check'], 'gate': ['check', 'release', 'sham', 'use'],
         'price': ['release', 'sham', 'use'], 'confirm': ['use', 'sham', 'release']}
FIELDS = 'pairs rejects launches ready bad eligible used exact fresh reused fresh_ms reused_ms'.split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def markers(log, label, results):
    """Check every request, including the seed. Return warm aggregates only."""
    if label == 'release':
        require('VERDICT16' not in log, 'probe in R15')
        return {}
    require(log.count('VERDICT16_READY ') == log.count('VERDICT16_READY arm=head ') == 1, 'target admission')
    require(log.count('VERDICT16_USE_READY ') == log.count(f'VERDICT16_USE_READY mode={label} ') == 1, 'body admission')
    hc = re.findall(r'^VERDICT16_HC T=([468]) path=(bf16-multi|bf16-row|q8-multi) rows=([2468]) private=1$', log, re.M)
    widths = {t for r in results for t in (4, 6, 8) if r['diagnostics']['widths']['noninitial_counts'][t-1]}
    require(len(hc) == log.count('VERDICT16_HC ') and {int(t) for t, _, _ in hc} == widths and
            len({path for _, path, _ in hc}) == 1 and all(n == ('2' if path == 'bf16-row' else t) for t, path, n in hc),
            'invalid HC dispatch')
    reserve = [int(free)-int(floor)-int(pending) for free, floor, pending in re.findall(
        r'target TP4: GPU0 free=(\d+) floor=(\d+) pending=(\d+)', log)]
    require(reserve and min(reserve) >= 0, 'missing or insufficient PP0 headroom')
    lines = [line for line in log.splitlines() if line.startswith('VERDICT16_USE ')]
    require(len(lines) == len(results) == log.count('VERDICT16_USE '), 'request marker coverage')
    pattern = re.compile('VERDICT16_USE' + ''.join(' '+k+'='+ (r'(\d+\.\d+)' if k.endswith('_ms') else r'(\d+)')
                                                  for k in FIELDS))
    sums = dict.fromkeys(FIELDS, 0)
    for i, (line, row) in enumerate(zip(lines, results, strict=True)):
        m = pattern.fullmatch(line)
        require(m, 'malformed summary')
        a = {k: (float(s) if k.endswith('_ms') else int(s)) for k, s in zip(FIELDS, m.groups(), strict=True)}
        d = row['diagnostics']['dflash']
        counts = row['diagnostics']['widths']['noninitial_counts']
        require(a['pairs'] == sum(counts[3::2]) and
                a['pairs'] >= a['rejects'] >= a['launches'] >= a['ready'] >= a['eligible'] and not a['bad'],
                'verdict/width/finite gate')
        require(a['reused'] == a['used'] == (0 if label == 'sham' else a['eligible']) and
                a['exact'] == (a['used'] if label == 'check' else 0), 'exact B8 coverage')
        require(a['fresh']+a['used'] == d['asks'] and
                abs(a['fresh_ms']+a['reused_ms']-d['asks']*d['ask_mean_ms']) <= .0051*d['asks']+.001,
                'ask cost accounting')
        if i:
            for k in FIELDS:
                sums[k] += a[k]
    require(sums['eligible'] > 0 and sums['ready'] >= .90*sums['rejects'], 'insufficient warm coverage')
    return dict(sums, hc_path=hc[0][1], min_pp0_headroom=min(reserve))


def price(z, result, probe, startup):
    windows = sum(r['diagnostics']['dflash']['windows'] for r in result[1:])
    ask = sum(r['diagnostics']['dflash']['ask_mean_ms'] * r['diagnostics']['dflash']['asks'] for r in result[1:])
    context = sum(r['diagnostics']['dflash']['context_ms'] for r in result[1:])
    require(all(math.isfinite(z[k]) and z[k] > 0 for k in ('tg_ms','pooled_tg_tps','wall_ms')), 'invalid timing')
    return dict(tps=z['pooled_tg_tps'], tg_ms=z['tg_ms'], wall_ms=z['wall_ms'], pp_ms=z['pp_ms'],
                startup_s=startup, windows=windows, yield_per_window=z['generated']/windows,
                asks_ms=ask, context_ms=context, probe=probe)


if __name__ == '__main__':
    if not __debug__ or len(sys.argv) != 3 or sys.argv[2] not in PLANS:
        raise SystemExit('verdict16.py OUT check|gate|price|confirm')
    home = Path(__file__).resolve().parents[3]
    require(home == Path('/home/radneon/strata-rd/swift16-use'), 'wrong lab')
    for fd, lock in ((9, home.parent/'gpu.lock'), (8, home.parent.parent/'gpu.lock')):
        require(os.path.samestat(os.fstat(fd), lock.stat()), 'wrong lease')
    plan = PLANS[sys.argv[2]]
    sys.argv[2] = 'svc13'
    # Reuse the pinned Swift corpus, configuration and lease guards. Stop before
    # the fixed-width wrapper: neither schedule mount nor selector override.
    donor = (home.parent/'swift13-fixed/bound-fd.py').read_bytes()
    require(hashlib.sha256(donor).hexdigest() == DONOR, 'unexpected donor')
    require(hashlib.sha256((home.parent/'warm-oracle/warm_oracle.py').read_bytes()).hexdigest() == ORACLE, 'oracle pin')
    __file__ = str(home/'verdict16.py')
    exec(donor.decode().split('def native(cmd,')[0])
    mode = 'clean'
    startup_left = 30.*len(plan)+15

    class BoundedNative(original_native):
        def ready(self, timeout=180):
            super().ready(min(timeout, 45, startup_left-(time.monotonic()-launch_time)))

    q.Native = BoundedNative
    prices = {}
    for index, label in enumerate(plan):
        release = label == 'release'
        w.ELF = (home.parent/'swift15-compose' if release else home)/'build/strata'
        arm = out/f'{index}-{label}'
        env = dict(cfg['env'], STRATA_GDN_FRONT_DPP='1', STRATA_Q4_GU_SLICE='1', STRATA_EXPERT_DOWN_DPP='1',
                   STRATA_EXPERT_GU_DPP='1', STRATA_Q4_HC_SHORT_INJECT='1', **profile.MODE_ENV[mode])
        require(not any(k in env for k in ('STRATA_Q4_WIDTH_DIAGNOSTIC', 'STRATA_DFLASH2_RECORD',
                                            'STRATA_DFLASH2_REPLAY', 'STRATA_VERDICT16', 'STRATA_VERDICT16_BODY')),
                'unexpected replay or override')
        if not release:
            env.update(STRATA_VERDICT16='head', STRATA_VERDICT16_BODY=label)
        sha = R15 if release else ELF
        profile.pinned(w.ELF, sha, 'adaptive arm')
        w.gpu_guard(9)
        require(startup_left > 0, 'startup budget exhausted')
        launch_time = time.monotonic()
        result, startup = w.one_arm(arm, 'clean', 0, cfg['args'], env, rows)
        startup_left -= startup
        require(startup_left >= 0, 'startup budget exceeded')
        # Includes seed, all IDs, finish and prefix counters. Adaptive draft
        # counters are observations, not equality conditions.
        match = profile.compare(refs['swift'], result, warm=True)
        log = (arm/'native.private.log').read_text()
        require(len(set(re.findall(r'GDN_FRONT_DPP gpu=(\d+) cols=2', log))) == 4, 'GDN admission')
        require(len(set(re.findall(r'STRATA_Q4_GU_SLICE=1 layer=(\d+) T2 Q4_K down5=1', log))) == 24, 'slice admission')
        require(len(set(re.findall(r'EXPERT_DPP gpu=(\d+) T=2 GU=12 Down=13 gu_dpp=0 down_dpp=1', log))) == 4,
                'expert admission')
        require(all(r['diagnostics']['dflash']['capacity']==0 and r['diagnostics']['widths']['cost_mode']=='micro4-median'
                    for r in result), 'not adaptive')
        probe = markers(log, label, result)
        z = profile.summarize(result[1:])
        require((z['generated'], z['read_n'], z['reused']) == (1235, 2761, 4126), 'wrong warm scope')
        q.dump(arm/'matched.private.json', dict(elf=sha, arm=label, matched=match, stats=z, probe=probe))
        prices[label] = price(z, result, probe, startup)
        print('RESULT', label, prices[label], flush=True)
    if 'use' in prices:
        gains = {k: 1-prices['use']['tg_ms']/prices[k]['tg_ms'] for k in ('release','sham')}
        progress = min(gains.values()) >= .01 and prices['use']['wall_ms'] <= prices['release']['wall_ms']
        print('SCREEN', 'positive' if progress else 'hold', 'latency_reduction', gains, flush=True)
    q.dump(out/'prices.json', prices)
