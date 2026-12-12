"""R16 fresh early-enabled native arms. Audit runs are never throughput samples."""
import json
import os
import re
import sys

import numpy as np

from swift17_fit import ROOT, r, export

ELF = 'b1fec383fbe57edb43972ecaa9582aaec734bb435736485c04f7f896982f6cd2'
FREEZE = '1b7a084f7a712551ae4e2c3a628350b0b672c5132144ae31e8f3c67982915e21'
FRESH = '80a386faf52fa64b4329e01f68c0afcb4c7f32dd0f66a09387683c7e41c0124c'
MODES = ('native', 'base', 'strict')
ORDER = ('0-native', '1-base', '2-strict', '3-strict', '4-base', '5-native')


def inputs():
    p = ROOT/'fresh.private.jsonl'
    assert r.sha(p) == FRESH
    rows = list(map(json.loads, p.read_text().splitlines()))
    assert len(rows) == len({x['input_sha256'] for x in rows}) == 24
    for i, x in enumerate(rows):
        assert x['cap'] == 384 and x['input_sha256'] == r.ids_sha(x['ids'])
        x.update(corpus_index=i, effective_cap=384, frozen_generated_cap=384)
    return rows


def weights():
    dest = ROOT/'frozen'
    assert r.sha(dest/'pin.json') == FREEZE
    pin = json.loads((dest/'pin.json').read_text())
    assert r.sha(ROOT/'swift17_fit.py') == pin['code']
    models = {}
    for key, info in pin['arms'].items():
        assert r.sha(dest/(key+'.npz')) == info['npz'] and r.sha(dest/(key+'.bin')) == info['raw']
        with np.load(dest/(key+'.npz'), allow_pickle=False) as z:
            models[key] = dict(z)
        assert export(models[key]) == (dest/(key+'.bin')).read_bytes()
    return models


def collect(name, preflight=False):
    mode, audit = name.split('-')[1], name.startswith('audit-')
    src = ROOT.parent/'swift13-pilot/synthetic.py'
    assert r.sha(src) == '6abd4b89f00a5412397aa50ba2678b79e64f1494bc34ef40d93655a587d2fbc7'
    text = src.read_text()
    def part(a, b):
        return text[text.index(a):text.index(b, text.index(a))]
    # Only import the pinned config, callback and native one_arm mount. No pilot corpus code.
    code = text[:text.index('mode=sys.argv')].replace("here=R/'swift13-pilot'", 'here=Path.cwd()')
    code += f"w.ELF=here/'build/strata';sha='{ELF}';split='fresh'\n"
    code += part('profile.pinned(w.ELF', 'env=dict(cfg')
    code += """env=dict(cfg['env'], STRATA_HC_FORWARD_DIRECT='1', STRATA_Q4_ROUTE_PAIR='1',
    STRATA_Q4_ROUTE_DPP='1', STRATA_GDN_FRONT_DPP='1', STRATA_Q4_GU_SLICE='1',
    STRATA_EXPERT_DOWN_DPP='1', STRATA_EXPERT_GU_DPP='1', STRATA_Q4_HC_SHORT_INJECT='1',
    STRATA_SWIFT_EARLY='1', STRATA_SWIFT17=variant)
assert not any(k in env for k in ('STRATA_DFLASH2_RECORD','STRATA_DFLASH2_REPLAY','STRATA_SWIFT17_AUDIT'))
if audit: env['STRATA_SWIFT17_AUDIT']=variant
for k in ('base','strict'):
    if k==variant or (audit and variant=='native'):
        (out/'pilot'/(k+'.bin')).write_bytes((here/'frozen'/(k+'.bin')).read_bytes())
"""
    code += part('fn=inspect.getsource', 'rec=list(struct.iter_unpack')
    code += text[text.index('z=dict(mode='):]
    sys.argv = [str(src), 'fresh']+([] if preflight else [name])
    exec(compile(code, str(src), 'exec'), dict(rows=inputs(), mode=name, variant=mode, audit=audit))


def read(name):
    mode, audit = name.split('-')[1], name.startswith('audit-')
    root = ROOT/name
    log = (root/'arm/native.private.log').read_text()
    native = mode == 'native'
    marker = (f'SWIFT17 mode={mode} audit={int(audit)} gain={0 if native else .5:.2f} '
              f'scale={1 if native else .75:.2f} shadows={2 if native and audit else 0}')
    assert log.count(marker) == 1 and 'DFlash2 HEAD4 active: Q8 owners=0,1,2,3 rows=62080' in log
    assert 'DRAFFAST int8=1 planar=1 profile=mixed head=q8' in log
    assert (root/'pilot/audit.bin').exists() == audit
    for k in MODES[1:]:
        if k == mode or (audit and native):
            assert r.sha(root/'pilot'/(k+'.bin')) == r.sha(ROOT/'frozen'/(k+'.bin'))
    stats = json.loads((root/'stats.json').read_text())
    rows = list(map(json.loads, (root/'arm/requests.private.jsonl').read_text().splitlines()))
    fields = 'active pairs rejects launches ready bad used'.split()
    pattern = 'SWIFT_EARLY'+''.join(' '+k+r'=(\d+)' for k in fields)
    early = [dict(zip(fields, map(int, m))) for m in re.findall(pattern, log)]
    assert len(early) == log.count('SWIFT_EARLY ') == 24
    for src, b, e in zip(inputs(), rows, early, strict=True):
        assert b['input_sha256'] == src['input_sha256'] and len(src['ids']) == b['n']
        assert b['output_sha256'] == r.ids_sha(b['tokens']) and b['generated'] == len(b['tokens'])
        d = b['diagnostics']['dflash']
        counts = b['diagnostics']['widths']['noninitial_counts']
        assert d['windows']-1 == d['asks'] == sum(counts) and d['generated'] == b['generated']
        assert d['accepted'] == b['accept'] <= b['offered'] == d['offered']
        assert e['active'] == 1 and e['pairs'] == sum(counts[3::2]) and not e['bad']
        assert e['pairs'] >= e['rejects'] >= e['launches'] >= e['ready'] >= e['used']
    if name != 'audit-native':
        ref = list(map(json.loads, (ROOT/'audit-native/arm/requests.private.jsonl').read_text().splitlines()))
        for i, (a, b) in enumerate(zip(ref, rows, strict=True)):
            for k in ('tokens', 'output_sha256', 'finish', 'generated', 'n', 'read_n', 'reused', 'resume', 'input_sha256'):
                assert a[k] == b[k], (name, i, k)
    ds = [x['diagnostics']['dflash'] for x in rows]
    asks = sum(d['asks'] for d in ds)
    early_n = sum(e['used'] for e in early)
    assert 0 < early_n < asks
    z = dict(mode=name, split='fresh', elf=ELF, requests=24, generated=sum(x['generated'] for x in rows),
             asks=asks, windows=asks+24, accepted=sum(x['accept'] for x in rows), offered=sum(x['offered'] for x in rows),
             fresh=sum(x['read_n'] for x in rows), reused=sum(x['reused'] for x in rows))
    assert all(stats[k] == v for k, v in z.items())
    z.update(early=early_n, yield_=z['generated']/z['windows'], freeze=FREEZE, input_pin=FRESH,
             widths=np.sum([x['diagnostics']['widths']['noninitial_counts'] for x in rows], axis=0).tolist())
    if not audit:
        ms = sum(x['tg_ms'] for x in rows)
        z.update(decode_ms=ms, decode_tps=1000*z['generated']/ms,
                 ask_ms_rounded=sum(d['asks']*d['ask_mean_ms'] for d in ds)/asks)
    print('LIVE17', json.dumps(z), flush=True)
    return rows, early, z


def paired(a, b, gold):
    valid = gold[:, 0] >= 0
    x, y = a == gold, b == gold
    la, lb = (np.logical_and.accumulate(h, axis=1).sum(1) for h in (x, y))
    delta = lb-la
    fixes = ~x[:, 0] & y[:, 0]
    damage = x[:, 0] & ~y[:, 0]
    both = x[:, 0] & y[:, 0]
    assert valid.any() and delta.sum() == lb[fixes].sum()-la[damage].sum()+delta[both].sum()
    return dict(first_n=int(valid.sum()), first_before=int(x[:, 0].sum()), first_after=int(y[:, 0].sum()),
                fixes=int(fixes.sum()), damage=int(damage.sum()), net=int(fixes.sum()-damage.sum()),
                leading_before=int(la.sum()), leading_after=int(lb.sum()), leading_net=int(delta.sum()),
                gained_by_fix=int(lb[fixes].sum()), lost_by_damage=int(la[damage].sum()),
                both_first=int(both.sum()), conditional_net=int(delta[both].sum()),
                conditional_wins=int((delta[both] > 0).sum()), conditional_losses=int((delta[both] < 0).sum()),
                by_depth=[dict(depth=t+1, eligible=int(m.sum()), fixes=int((m & ~x[:, t] & y[:, t]).sum()),
                               damage=int((m & x[:, t] & ~y[:, t]).sum())) for t in range(7)
                          for m in [(la >= t) & (lb >= t) & (gold[:, t] >= 0)]])


def check(mode, models):
    name = 'audit-'+mode
    rows, early, stats = read(name)
    dtype = r.TRACE.descr+[('margin', '<f4', 7), ('proposal', '<i4', 7), ('hit', '<i4'), ('ms', '<f4', 4)]
    dtype += [('shadow', '<i4', (2, 7))] if mode == 'native' else [('corrected', '<f4', (7, 2048))]
    tape = np.memmap(ROOT/name/'pilot/audit.bin', np.dtype(dtype), 'r')
    assert len(tape) == stats['asks'] and np.isin(tape['hit'], [0, 1]).all()
    gold = []
    for row, e in zip(rows, early):
        prev, begin = -1, len(gold)
        y = row['tokens']
        for k in range(row['diagnostics']['dflash']['asks']):
            a = tape[len(gold)]
            at = int(a['pos'])-row['n']
            assert (at == 0 if not k else prev < at <= prev+8) and 0 <= at < len(y) and a['anchor'] == y[at]
            if k:
                assert list(tape[len(gold)-1]['proposal'][:at-prev-1]) == y[prev+1:at]
            gold.append((y[at+1:at+8]+[-1]*7)[:7])
            prev = at
        assert tape['hit'][begin:len(gold)].sum() == e['used']
    gold = np.array(gold)
    scale = 1 if mode == 'native' else .75
    pred, _ = r.walk(tape, tape['u'], scale)
    assert np.array_equal(pred, tape['proposal'])
    u, ids = tape['u'], tape['ids']
    assert ((ids >= 0) & (ids < 248320)).all() and (np.diff(np.sort(ids)) > 0).all()
    assert all(np.isfinite(tape[k]).all() for k in ('first','tail','h','u','ms')) and (tape['ms'] >= 0).all()
    mine = ids == pred[..., None]
    margin = np.where(mine, u, -np.inf).max(2)-np.where(mine, -np.inf, u).max(2)
    assert np.array_equal(margin, tape['margin'])
    head = r.head()
    max_hidden, max_logit, total = 0., 0., 0.
    for i, t in r.batches(np.arange(len(tape)*7)):
        h = tape['h'][i, t+1]
        if mode != 'native':
            m = models[mode]
            expected = h+.5*r.forward(r.features(tape, m, i, t), t, m)[1]
            h = tape['corrected'][i, t]
            assert np.allclose(h, expected, rtol=2e-5, atol=2e-5)
            max_hidden = max(max_hidden, float(np.abs(h-expected).max()))
        err = np.abs(r.logits(h, r.weights(head, ids[i, t]))-u[i, t])
        max_logit = max(max_logit, float(err.max()))
        total += float(err.sum())
    assert total/u.size < .005 and max_logit < .5
    print('AUDIT17', json.dumps(dict(mode=mode, asks=len(tape), max_hidden=max_hidden, mean_q8=total/u.size,
                                     max_q8=max_logit, differing_proposals=0, differing_margins=0,
                                     observed=r.metrics(tape, gold, u, scale)[0])))
    for kind, mask in [('all', np.ones(len(tape), bool)), ('early', tape['hit'] == 1), ('fresh', tape['hit'] == 0)]:
        ms = tape['ms'][mask]
        print('COST17', json.dumps(dict(mode=mode, kind=kind, n=len(ms), head_p50_ms=float(np.median(ms[:, 1])),
              head_p95_ms=float(np.percentile(ms[:, 1], 95)), layers_head_selector_total_ms=ms.mean(0).tolist())))
        if mode == 'native':
            assert ((tape['shadow'] >= 0) & (tape['shadow'] < 248320)).all()
            proposals = [pred, tape['shadow'][:, 0], tape['shadow'][:, 1]]
            for a, b in ((0, 1), (0, 2), (1, 2)):
                z = paired(proposals[a][mask], proposals[b][mask], gold[mask])
                print('PAIRED17', json.dumps(dict(kind=kind, before=MODES[a], after=MODES[b], **z)))


def compare():
    runs = [read(name)[2] for name in ORDER]
    for mode in MODES:
        pair = [x for x in runs if x['mode'].endswith('-'+mode)]
        n = sum(x['generated'] for x in pair)
        ms = sum(x['decode_ms'] for x in pair)
        print('POOL17', json.dumps(dict(mode=mode, generated=n, decode_ms=ms, decode_tps=1000*n/ms,
                                       windows=sum(x['windows'] for x in pair))))


if __name__ == '__main__':
    os.umask(0o077)
    if not __debug__ or r.Path.cwd() != ROOT:
        raise SystemExit('run from research root without -O')
    models = weights()
    _, cmd = sys.argv
    if cmd == 'preflight':
        r.head()
        collect('audit-native', preflight=True)
    elif cmd == 'compare':
        compare()
    elif cmd in ORDER or cmd in ['audit-'+m for m in MODES]:
        collect(cmd)
        read(cmd)
    elif cmd in ['check-'+m for m in MODES]:
        check(cmd[6:], models)
    else:
        raise SystemExit('preflight | audit-MODE | check-MODE | INDEX-MODE | compare')
