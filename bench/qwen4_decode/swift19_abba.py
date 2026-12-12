"""CPU: python3 -B swift19_abba.py check. Native with inherited leases:
python3 -Bu swift19_abba.py OUT d16|mix18 fresh|warm
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
from swift19_ids import SHA, verify
import sys

HOME = Path('/home/radneon/strata-rd/swift19-release')
RD = HOME.parent
INPUTS = RD/'swift19-compact'
ELF = '8eb1a826f06b5dbcde884d86be6a09b8290cbd3d54c02b5c47cf81353d0e24fc'
FRESH = '27f5c499423fa78657a6431d739d6748db39e85844667595d93ffe571ab85a95'
KEY = 'STRATA_SWIFT_HEAD4_IDS'


def pin(path, digest):
    with path.open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == digest, path
    return path


def receive(take, send, source, cap, kind, stages, begin, warm):
    # Fresh inputs have no expected observations. Compare actual committed results
    # across arms afterwards, without feeding any of them to the engine.
    diag = profile.Diagnostics()

    def observed():
        at, line = take()
        diag.observe(line)
        return at, line

    row = q.receive(observed, send, source['ids'], cap, source['case'], False, started=begin)
    assert warm and 0 < row['generated'] <= cap and row['finish'] in ('stop', 'length', 'eos')
    assert row['finish'] != 'length' or row['generated'] == cap
    assert row['resume'] == row['reused'] and row['read_n'] + row['reused'] == row['n'] == len(source['ids'])
    assert row['output_sha256'] == q.ids_sha(row['tokens'])
    row.update(diagnostics=diag.finish(row, kind, stages), input_sha256=source['input_sha256'],
               request_sha256=source['request_sha256'])
    return row


def price(group, allowed):
    z = profile.summarize(group)
    widths = z.pop('dflash_noninitial_widths')
    d = [r['diagnostics']['dflash'] for r in group]
    windows = sum(x['windows'] for x in d)
    asks = sum(x['asks'] for x in d)
    total = sum(x['ask_mean_ms'] * x['asks'] for x in d)
    verify = sum(x['windows'] * (x['verify_commit_mean_ms'] or 0) for x in widths.values())
    return dict(z, compact=sum(r['compact'] for r in group), backoff=sum(r['backoff'] for r in group),
                misses=sum(r['misses'] for r in group), windows=windows, yield_per_window=z['generated']/windows, asks=asks,
                ask_ms=total, ask_mean_ms=total/asks if asks else None,
                noninitial_verify_commit_emit_ms=verify,
                omitted={k: sum(i not in ids for r in group for i in r['tokens']) for k, ids in allowed.items()})


if __name__ == '__main__':
    if not __debug__ or Path.cwd() != HOME:
        raise SystemExit('run without -O in the release lab')
    os.umask(0o077)
    check = sys.argv[1:] == ['check']
    if not check:
        assert len(sys.argv) == 4 and sys.argv[2] in ('d16', 'mix18') and sys.argv[3] in ('fresh', 'warm')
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
    ns = dict(__file__=str(HOME/'swift19_abba.py'))
    exec(donor.split('prior = R /')[0], ns)
    w, q, profile = (ns[k] for k in ('w', 'q', 'profile'))
    w.ELF = pin(HOME/'build/strata', ELF)
    files = {'original': SHA}
    paths = {k: pin(INPUTS/(k+'.bin'), sha) for k, sha in files.items()}
    allowed = {k: verify(path) for k, path in paths.items()}
    synthetic = list(map(json.loads, pin(INPUTS/'fresh.private.jsonl', FRESH).read_text().splitlines()))
    assert len(synthetic) == 13 and all(q.ids_sha(r['ids']) == r['input_sha256'] for r in synthetic)
    assert [r['case'] for r in synthetic[1:3]] == ['ru-beekeeping', 'ru-restoration']
    models = ('d16', 'mix18') if check else [sys.argv[2]]
    for model in models:
        config_sha, model_sha = dual['PINS'][model]
        cfg = json.loads(pin(RD/'pp-screen-r1'/(model+'.json'), config_sha).read_bytes())
        draft = pin(Path(cfg['env']['STRATA_DFLASH2']), model_sha)
        base = ns['configs']['svc13']
        env = dict(base['env'], STRATA_GDN_FRONT_DPP='1', STRATA_Q4_GU_SLICE='1', STRATA_EXPERT_DOWN_DPP='1',
                   STRATA_EXPERT_GU_DPP='1', STRATA_Q4_HC_SHORT_INJECT='1', STRATA_SWIFT_EARLY='1',
                   STRATA_SWIFT_EDGE_GU='1', STRATA_Q4_FURNACE='1')
        env.update(STRATA_DYMOO='1', STRATA_DFLASH2_QWEN_PROFILE='native', STRATA_DFLASH2=str(draft))
        assert cfg['args'] == base['args'] and cfg['env'] == env and cfg['exe'] == '/qualified-strata'
        profile.validate_cache_policy(cfg['args'], True)
        assert not {KEY, 'STRATA_Q4_WIDTH_DIAGNOSTIC', 'STRATA_DFLASH2_RECORD', 'STRATA_DFLASH2_REPLAY'} & env.keys()
    if check:
        print('pins OK', models, ELF, 'warm rows', len(ns['rows']), 'fresh', len(synthetic))
        sys.exit()
    model, scope = sys.argv[2:]
    w.MOUNTS += (draft, *paths.values())
    fresh = scope == 'fresh'
    rows = synthetic if fresh else ns['rows']
    if fresh:
        profile.receive_profile = receive
    reference = None if fresh else ns['refs']['swift']
    out.mkdir(mode=0o700)
    results = {'full': [], 'original': []}
    for i, variant in enumerate(('full', 'original', 'original', 'full')):
        env = cfg['env'].copy()
        if variant != 'full':
            env[KEY] = str(pin(paths[variant], files[variant]))
        arm = out/f'{i}-{variant}'
        pin(w.ELF, ELF)
        w.gpu_guard(9)
        result, startup = w.one_arm(arm, 'clean', 0, cfg['args'], env, rows)
        if reference is None:
            reference = result
        match = profile.compare(reference, result, warm=True)
        log = (arm/'native.private.log').read_text()
        n = 62080 if variant == 'full' else 24576
        assert log.count(f'DFlash2 HEAD4 active: Q8 owners=0,1,2,3 rows={n} ') == 1
        probe = dual['activation'](log, model, result)
        counts = re.findall(r'^DFlash2 HEAD4 compact=(\d+) backoff=(\d+) misses=(\d+)$', log, re.M)
        assert log.count('DFlash2 HEAD4 shortlist=98304 backoff_positions=32') == int(variant != 'full')
        assert len(counts) == (0 if variant == 'full' else len(result))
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
        if not fresh:
            assert (z['generated'], z['read_n'], z['reused']) == (1235, 2761, 4126)
        q.dump(arm/'matched.private.json', dict(elf=ELF, model=model, variant=variant, matched=match,
                                                stats=z, probe=probe, startup_s=startup))
        results[variant].extend(result[1:])
        print('RESULT', i, variant, z, flush=True)
    prices = {}
    for variant, group in results.items():
        mid = len(rows)-1
        prices[variant] = dict(pooled=price(group, allowed), turns=[price(group[j::mid], allowed) for j in range(mid)])
        if fresh:
            ru = [r for r in group if r['case'].startswith('ru-')]
            assert len(ru) == 4
            prices[variant]['ru'] = price(ru, allowed)
            print(variant, 'RU', prices[variant]['ru'])
        print(variant, prices[variant]['pooled'])
    q.dump(out/'prices.json', dict(model=model, scope=scope, elf=ELF, ids=SHA, prices=prices))
    assert prices['original']['pooled']['compact'] > 0
    if fresh:
        assert prices['original']['ru']['backoff'] > 0
