"""amude only: python3 -B swift18_abba.py OUT abba|fresh. Both inherited locks required.
Use 'check' alone for a CPU-only pin and input preflight. No schedule or proposal replay.
"""
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

HOME = Path('/home/radneon/strata-rd/swift18-compact')
RD = HOME.parent
ELF = '46bb6eb986a88a05dab48bc7be2ae8337a6611781ed66eb864985392b3285915'
IDS = '1eb2c4ee1e6b656c1420b38ea79bc4f8f3a01292db2b84ce5cddbdd8862a80dc'
FRESH = '6e44a5fa382ca9d069edd71c1d47345e9537d5ca8cf6462eef9b02b91c8ecab8'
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


if __name__ == '__main__':
    if not __debug__ or Path.cwd() != HOME:
        raise SystemExit('run without -O in the compact lab')
    check = sys.argv[1:] == ['check']
    if not check:
        assert len(sys.argv) == 3 and sys.argv[2] in ('abba', 'fresh')
        for fd, lock in ((9, RD/'gpu.lock'), (8, RD.parent/'gpu.lock')):
            assert os.path.samestat(os.fstat(fd), lock.stat())
    fresh = not check and sys.argv[2] == 'fresh'
    screen = runpy.run_path(str(pin(RD/'swift18-furnace/screen.py',
                                    'abaf482fcc4e0d83bc1d1fb824c64a24cf910e3fe58931609bc3ecc53db3a0a4')))
    donor = pin(RD/'swift13-fixed/bound-fd.py', screen['DONOR']).read_text()
    pin(RD/'warm-oracle/warm_oracle.py', screen['ORACLE'])
    pin(HOME/'build/strata', ELF)
    ids = pin(HOME/'head4.bin', IDS)
    synthetic = list(map(json.loads, pin(HOME/'fresh.private.jsonl', FRESH).read_text().splitlines()))
    assert len(synthetic) == 8
    # Existing native corpus/config admission and lease guard, before fixed-width instrumentation.
    ns = dict(__file__=str(HOME/'swift18_abba.py'))
    if check:
        exec(donor.split('if len(sys.argv) == 1:')[0], ns)
        assert all(ns['q'].ids_sha(r['ids']) == r['input_sha256'] for r in synthetic)
        print('pins OK; full/compact ELF', ELF, 'warm rows', len(ns['rows']), 'fresh', len(synthetic))
        sys.exit()
    sys.argv[2] = 'svc13'
    exec(donor.split('def native(cmd,')[0], ns)
    ns['mode'] = 'clean'
    w, q, profile, cfg, out = (ns[k] for k in ('w', 'q', 'profile', 'cfg', 'out'))
    w.ELF = HOME/'build/strata'
    w.MOUNTS += (ids,)
    rows = synthetic if fresh else ns['rows']
    if fresh:
        profile.receive_profile = receive
    reference = None if fresh else ns['refs']['swift']
    base = dict(cfg['env'], STRATA_GDN_FRONT_DPP='1', STRATA_Q4_GU_SLICE='1', STRATA_EXPERT_DOWN_DPP='1',
                STRATA_EXPERT_GU_DPP='1', STRATA_Q4_HC_SHORT_INJECT='1', STRATA_SWIFT_EARLY='1',
                STRATA_SWIFT_EDGE_GU='1', STRATA_Q4_FURNACE='1', **profile.MODE_ENV['clean'])
    assert not {KEY, 'STRATA_Q4_WIDTH_DIAGNOSTIC', 'STRATA_DFLASH2_RECORD', 'STRATA_DFLASH2_REPLAY'} & base.keys()
    prices = []
    for i, variant in enumerate(('full', 'compact', 'compact', 'full')):
        env = base.copy()
        if variant == 'compact':
            env[KEY] = str(pin(ids, IDS))
        arm = out/f'{i}-{variant}'
        pin(w.ELF, ELF)
        w.gpu_guard(9)
        result, startup = w.one_arm(arm, 'clean', 0, cfg['args'], env, rows)
        if reference is None:
            reference = result
        match = profile.compare(reference, result, warm=True)
        log = (arm/'native.private.log').read_text()
        n = 24576 if variant == 'compact' else 62080
        assert log.count(f'DFlash2 HEAD4 active: Q8 owners=0,1,2,3 rows={n} ') == 1
        assert 'DRAFFAST int8=1 planar=1 profile=mixed head=q8' in log
        assert all(r['diagnostics']['dflash']['capacity'] == 0 and
                   r['diagnostics']['widths']['cost_mode'] == 'micro4-median' for r in result)
        probe = screen['markers'](log, 'furnace', result)
        z = profile.summarize(result[1:])
        if not fresh:
            assert (z['generated'], z['read_n'], z['reused']) == (1235, 2761, 4126)
        q.dump(arm/'matched.private.json', dict(elf=ELF, variant=variant, matched=match, stats=z, probe=probe))
        verify = sum(x['windows'] * (x['verify_commit_mean_ms'] or 0)
                     for x in z['dflash_noninitial_widths'].values())
        prices.append(dict(variant=variant, generated=z['generated'], noninitial_verify_commit_emit_ms=verify,
                           **screen['price'](z, result, probe, startup)))
        print('RESULT', i, prices[-1], flush=True)
    q.dump(out/'prices.json', prices)
    for variant in ('full', 'compact'):
        pooled = [p for p in prices if p['variant'] == variant]
        print(variant, 'pooled t/s', 1000 * sum(p['generated'] for p in pooled) / sum(p['tg_ms'] for p in pooled))
