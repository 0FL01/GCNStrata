"""Run frozen R23 Dymoo arms on original synthetic inputs only; no training or prior labels."""
import hashlib
import re
import collections
import inspect
import json
import os
from pathlib import Path
import sys

import numpy as np

LAB = Path.home()/'models-nvme/ttcr24-distill-lab'
ROOT = LAB.parent/'ttcr24-risk-lab'
RD = Path.home()/'strata-rd'
ELF = '906c5322003d8c4c076e1ae61a0e6825eaa0e422759c669158625362a54a10cb'
CFG = 'bb13576144a682bfdb4a765531cc0b3126ff62560f6b646524171c8c7444e1fd'
PILOT = RD/'swift16-hidden'
assert __debug__ and Path.cwd() == ROOT
assert hashlib.sha256((PILOT/'swift16_hidden.py').read_bytes()).hexdigest() == 'cc12c99682038c52e9b1c29cac22099cf220789d273edc021d0c8935a65555bb'
sys.path.insert(0, str(PILOT))
import swift16_hidden as r


def inputs():
    # Pinned synthetic inputs only; no pilot outputs, qualification tasks or logs.
    rows = r.inputs('heldout')
    counts = collections.Counter()
    for i, x in enumerate(rows):
        family = x['family']
        x.update(corpus_index=i, effective_cap=320, frozen_generated_cap=320,
                 sampled=bool(counts[family] % 2))
        counts[family] += 1
    assert set(counts.values()) == {8}
    return rows


def main():
    os.umask(0o077)
    action, = sys.argv[1:]
    assert action in ('preflight', 'compare', 'run', 'audit', 'native', 'price', 'risk')
    frozen = exports()
    if action == 'compare':
        return compare()
    assert r.sha(ROOT/'build/strata') == ELF
    path = RD/'pp-screen-r1/four22.json'
    assert r.sha(path) == CFG
    cfg = json.loads(path.read_bytes())
    readers = RD/'swift13-fixed/source/bench/qwen4_decode'
    assert r.sha(readers/'native_protocol.py') == 'e6006ae87922db4c15b5a82a4ddbd7c70dec622414fc55190624dcf751e7a715'
    assert r.sha(readers/'profile_native.py') == '2bf284e92e15deead1929b51f6594776f95bd392cca8ef6563751754fec10077'
    assert r.sha(RD/'warm-oracle/warm_oracle.py') == 'f3123d5354eb653c4eda182521b442bee0e0ed2b05498160a53b2e0148a4ab89'
    sys.path[:0] = [str(readers), str(RD/'warm-oracle')]
    import profile_native as profile
    import warm_oracle as w
    q = profile.q
    assert w.profile is profile and w.q is q
    profile.validate_cache_policy(cfg['args'], True)
    env = cfg['env'].copy()
    assert r.sha(env['STRATA_DFLASH2']) == '463c19a1b6fc0aa78602d0286e6e1d0022855ea951504a759eda2ad4393afb9c'
    assert r.sha(env['STRATA_SWIFT_HEAD4_IDS']) == '1eb2c4ee1e6b656c1420b38ea79bc4f8f3a01292db2b84ce5cddbdd8862a80dc'
    assert not {'STRATA_DFLASH2_RECORD','STRATA_DFLASH2_REPLAY'} & env.keys()
    assert env['STRATA_DYMOO'] == '1' and env['STRATA_DFLASH2'].endswith('attn_mix-FFNQ4.gguf')
    w.ELF = ROOT/'build/strata'
    w.MOUNTS += (ROOT.parent/'swift-qwen4-derived-r12-20261212',)
    for k in ('STRATA_DFLASH2','STRATA_SWIFT_HEAD4_IDS'):
        f = Path(env[k])
        assert f.is_file()
        if not any(f.is_relative_to(p) for p in w.MOUNTS):
            w.MOUNTS += (f,)
    assert all(p.exists() for p in w.MOUNTS)
    # Use existing native harness. Only add the private writable tape and sampling override.
    fn = inspect.getsource(w.one_arm)
    mount = '    for path in MOUNTS:'
    request = "q.native_request_line(source['ids'], cap, 1, None)"
    assert fn.count(mount) == fn.count(request) == 1
    fn = fn.replace(mount, "    cmd += ['-v',str(arm.parent/'pilot')+':/pilot:rw']\n"+mount)
    fn = fn.replace(request, 'distill_line(source, cap)')
    exec(fn, w.__dict__)

    def line(src, cap):
        text = q.native_request_line(src['ids'], cap, 1, None)
        assert 'temperature=0 top_k=1 top_p=1 ' in text
        if src['sampled']:
            text = text.replace('temperature=0 top_k=1 top_p=1 ', 'temperature=0.6 top_k=20 top_p=0.95 ')
        return text
    w.distill_line = line

    def receive(take, send, source, cap, kind, stages, begin, warm):
        diag = profile.Diagnostics()
        def observed():
            at, text = take()
            diag.observe(text)
            return at, text
        z = q.receive(observed, send, source['ids'], cap, source['case'], False, started=begin)
        assert 0 < z['generated'] <= cap and z['finish'] in ('stop', 'length', 'eos')
        assert z['output_sha256'] == q.ids_sha(z['tokens'])
        z.update(diagnostics=diag.finish(z, kind, stages), input_sha256=source['input_sha256'], sampled=source['sampled'])
        return z
    profile.receive_profile = receive
    rows = inputs()
    for src in rows:
        line(src, 320)
    if action == 'preflight':
        print(ELF, len(rows), sum(src['sampled'] for src in rows), RAW)
        return
    import fcntl
    assert os.path.samestat(os.fstat(8), (Path.home()/'gpu.lock').stat())
    fcntl.flock(8, fcntl.LOCK_EX | fcntl.LOCK_NB)
    audit = action == 'audit'
    if audit:
        rows = rows[:8]
        assert {x['sampled'] for x in rows} == {True, False}
    for mode in (('risk', 'price') if audit else MODES if action == 'run' else [action]):
        out = ROOT/(('audit-' if audit else '')+mode)
        w.gpu_guard(9)
        out.mkdir(mode=0o700)
        pilot = out/'pilot'
        pilot.mkdir(mode=0o700)
        settings = dict(env, STRATA_RISK24=mode)
        if mode != 'native':
            (pilot/'frozen.bin').write_bytes(frozen[mode])
        if audit:
            settings['STRATA_RISK24_AUDIT'] = '1'
        res, _ = w.one_arm(out/'arm', 'clean', 0, cfg['args'], settings, rows)
        stats = summarize(out, mode, audit)
        assert len(res) == len(rows)
        if audit:
            stats['audit'] = check_audit(pilot, mode)
        q.dump(out/'stats.json', stats)
        print(mode, json.dumps(stats['totals']), stats.get('audit', ''), flush=True)
    if action == 'run':
        compare()


PIN = '1b991a158e398d7ce1e7ddbdd3d5c4bd6c045560bf0c4fd7c409289a58e4431e'
RAW = dict(risk='46374a72e33ad6cda20829141e492284b4e3a06524eb03b4a35799a7f9a93055',
           price='578b8b6c4bb5ff29193fb4c87cea59537208b45d4fca67f9b12c16a8fbf620b1')
GAINS = dict(risk=.5, price=1.)
MODES = ('native', 'risk', 'price')


def model(mode):
    path = LAB/'frozen/pin.json'
    assert r.sha(path) == PIN
    arm = json.loads(path.read_text())['arms'][mode]
    npz = path.parent/(mode+'.npz')
    assert arm['gain'] == GAINS[mode] and r.sha(npz) == arm['sha']
    with np.load(npz, allow_pickle=False) as z:
        return dict(z)


def exports():
    out = {}
    for mode in RAW:
        m = model(mode)
        arrays = (m['mean'], m['inv'], m['down'].T, m['depth'], m['up'])
        raw = b''.join(a.astype('<f4').tobytes() for a in arrays)
        assert hashlib.sha256(raw).hexdigest() == RAW[mode]
        path = ROOT/(mode+'.bin')
        if not path.exists():
            with path.open('xb') as f:
                f.write(raw)
        assert r.sha(path) == RAW[mode]
        # Independent check of the HIP layout, depth, preceding and anchor rows.
        h = np.random.default_rng(24).normal(size=(3, 8, 2048)).astype('f')
        i, t = np.divmod(np.arange(21), 7)
        ref = r.forward(r.features({'h': h}, m, i, t), t, m)[1]
        a = np.frombuffer(raw, '<f4')
        norm = ((h-a[:2048])*a[2048:4096]).clip(-5, 5)
        down = a[4096:200704].reshape(32, 3, 2048)
        depth = a[200704:200928].reshape(7, 32)
        up = a[200928:].reshape(32, 2048)
        z = norm[i, t+1] @ down[:, 0].T + .5*(norm[i, t] @ down[:, 1].T + norm[i, 0] @ down[:, 2].T)
        np.testing.assert_allclose(np.tanh(z+depth[t]) @ up, ref, atol=1e-4)
        out[mode] = raw
    return out


def check_audit(pilot, mode):
    dtype = np.dtype([('flags', '<i4'), ('h', '<f4', (8, 2048)), ('adapted', '<f4', (7, 2048)),
                      ('ids', '<i4', (7, 16)), ('u', '<f4', (7, 16))])
    path = pilot/'audit.bin'
    a = np.fromfile(path, dtype)
    assert 0 < len(a) <= 16 and path.stat().st_size == a.nbytes
    m = model(mode)
    i, t = np.divmod(np.arange(len(a)*7), 7)
    delta = r.forward(r.features(a, m, i, t), t, m)[1]
    y = a['h'][i, t+1]+GAINS[mode]*delta
    err = np.abs(y-a['adapted'][i, t])
    assert err.max() < .001
    ids = a['ids'][i, t]
    assert (ids >= 0).all() and (ids < 248320).all() and (np.diff(np.sort(ids)) > 0).all()
    u = r.logits(a['adapted'][i, t], r.weights(r.head(), ids))
    diff = np.abs(u-a['u'][i, t])
    assert diff.mean() < .005 and diff.max() < .5
    return dict(counts=np.bincount(a['flags'], minlength=4).tolist(), hidden_max=float(err.max()),
                q8_mae=float(diff.mean()), q8_max=float(diff.max()))


def summarize(out, mode, audit=False):
    log = (out/'arm/native.private.log').read_text()
    assert 'DYMOO causal=1 trained=16 prefix=8 shortlist=16' in log and 'DFlash2 HEAD4 shortlist=98304' in log
    rows = inputs()[:8 if audit else 32]
    records = list(map(json.loads, (out/'arm/requests.private.jsonl').read_text().splitlines()))
    if mode == 'native':
        assert 'RISK24 ' not in log
    else:
        assert r.sha(out/'pilot/frozen.bin') == RAW[mode]
        assert log.count(f'RISK24 mode={mode} gain={GAINS[mode]:.2f} audit={int(audit)}') == 1
        marks = re.findall(r'RISK24 greedy=(\d) apply=(\d)', log)
        assert marks == [('0' if x['sampled'] else '1', '0' if mode == 'price' and x['sampled'] else '1') for x in rows]
    heads = re.findall(r'HEAD4 compact=(\d+) backoff=(\d+) misses=(\d+)', log)
    early = re.findall(r'SWIFT_EARLY active=\d+ .*?used=(\d+)', log)
    detail = []
    for src, z, head, used in zip(rows, records, heads, early, strict=True):
        assert src['input_sha256'] == z['input_sha256'] and src['sampled'] == z['sampled']
        assert len(z['tokens']) == z['generated'] and r.ids_sha(z['tokens']) == z['output_sha256']
        d = z['diagnostics']['dflash']
        assert d['windows'] == d['asks']+1 and z['generated'] == d['generated']
        detail.append(dict(input_sha256=src['input_sha256'], output_sha256=z['output_sha256'],
                           sampled=src['sampled'], finish=z['finish'], generated=z['generated'],
                           windows=d['windows'], accepted=z['accept'], offered=z['offered'],
                           decode_ms=z['tg_ms'], prefill_ms=z['pp_ms'], early=int(used),
                           compact=int(head[0]), full=d['asks']-int(head[0])))
    totals = {}
    for k, sample in [('all', None), ('greedy', False), ('sampled', True)]:
        group = [v for v in detail if sample is None or sample == v['sampled']]
        s = {f: sum(v[f] for v in group) for f in 'generated windows accepted offered decode_ms prefill_ms early compact full'.split()}
        s.update(yield_=s['generated']/s['windows'], tps=1000*s['generated']/s['decode_ms'])
        totals[k] = s
    return dict(elf=ELF, config=CFG, pin=PIN, mode=mode, raw=RAW.get(mode), rows=detail, totals=totals)


def compare():
    reports = {mode: summarize(ROOT/mode, mode) for mode in MODES}
    for mode, stats in reports.items():
        assert json.loads((ROOT/mode/'stats.json').read_text()) == stats
        for key in ('all', 'greedy', 'sampled'):
            same = [a['output_sha256'] == b['output_sha256'] and a['finish'] == b['finish']
                    for a, b in zip(reports['native']['rows'], stats['rows'], strict=True)
                    if key == 'all' or a['sampled'] == (key == 'sampled')]
            stats['totals'][key].update(matched=sum(same), requests=len(same))
        print(mode, json.dumps(stats['totals']))
    if not Path('comparison.json').exists():
        with Path('comparison.json').open('x') as out:
            json.dump(reports, out, indent=2)
    assert json.loads(Path('comparison.json').read_text()) == reports


if __name__ == '__main__':
    main()
