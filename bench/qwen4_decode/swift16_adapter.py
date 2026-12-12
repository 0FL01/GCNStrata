"""Frozen Swift16 live arms. Only audit-* records activations, margins or proposals."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path('/home/radneon/strata-rd/swift16-adapter')
BASE = ROOT.parent/'swift16-hidden'
ELF = '2c77290afcace363446caf243bf430c6d513887f9647a429826ca2645d946b8a'
FROZEN = 'b84adecaef527cb06c2c7ddda0d461dd0cbe33bcf0f7c9fe690b985f162f1d7d'
EXPORT = '29a18c3518c940ed8b2c13483af5dbb2bdb5dd39e912e55c5cf987cf7efba3ff'
MODES = ('native', 'calibrated', 'adapter')


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def pin(p, digest):
    need(hashlib.sha256(p.read_bytes()).hexdigest() == digest, f'pin mismatch: {p.name}')


pin(BASE/'swift16_hidden.py', 'cc12c99682038c52e9b1c29cac22099cf220789d273edc021d0c8935a65555bb')
sys.path.insert(0, str(BASE))
import swift16_hidden as ref


def weights():
    pin(BASE/'frozen/pin.json', 'fad7a1519d55f1fb338f8ad9edd7eb866a8b653a644c3fa40912f3323737b7c0')
    pin(BASE/'frozen/adapter.npz', FROZEN)
    m = ref.frozen()
    need(m['scale'] == .75 and m['gain'] == .5, 'calibration')
    raw = b''.join(a.astype('<f4').tobytes() for a in (m['mean'], m['inv'], m['down'].T, m['depth'], m['up']))
    need(hashlib.sha256(raw).hexdigest() == EXPORT, 'wrong device layout')
    return raw


def reference():
    p = BASE/'heldout/arm/requests.private.jsonl'
    pin(p, 'afbdaf589519209f45b528bde1b6fdf3f8519a40761afb1088f474c6af272588')
    rows = list(map(json.loads, p.read_text().splitlines()))
    for r, src in zip(rows, ref.inputs('heldout'), strict=True):
        need(r['input_sha256'] == src['input_sha256'] and r['output_sha256'] == ref.ids_sha(r['tokens'])
             and len(src['ids']) == r['n'] and r['generated'] == len(r['tokens']), 'pilot identity')
    return rows


def collect(name, preflight=False):
    # Same private one_arm + receive callback as the pilot, no refitting or replay.
    src = ROOT.parent/'swift13-pilot/synthetic.py'
    pin(src, '6abd4b89f00a5412397aa50ba2678b79e64f1494bc34ef40d93655a587d2fbc7')
    text = src.read_text()
    def part(a, b):
        return text[text.index(a):text.index(b, text.index(a))]
    code = text[:text.index('if mode[0].isdigit()')].replace("here=R/'swift13-pilot'", 'here=Path.cwd()')
    code += f"w.ELF=here/'build/strata';sha='{ELF}'\n"
    code += part('profile.pinned(w.ELF', 'env=dict(cfg')
    code += """env=dict(cfg['env'], STRATA_HC_FORWARD_DIRECT='1', STRATA_Q4_ROUTE_PAIR='1',
    STRATA_Q4_ROUTE_DPP='1', STRATA_GDN_FRONT_DPP='1', STRATA_Q4_GU_SLICE='1',
    STRATA_EXPERT_DOWN_DPP='1', STRATA_EXPERT_GU_DPP='1', STRATA_Q4_HC_SHORT_INJECT='1')
assert not any(k.startswith(('STRATA_SWIFT16','STRATA_DFLASH2_RECORD','STRATA_DFLASH2_REPLAY')) for k in env)
env['STRATA_SWIFT16']=variant
if variant=='adapter': (out/'pilot/frozen.bin').write_bytes(raw)
if audit: env.update(STRATA_DFLASH2_RECORD='/pilot/asks.bin',STRATA_SWIFT16_AUDIT=variant)
"""
    code += part('fn=inspect.getsource', 'rec=list(struct.iter_unpack')
    code += text[text.index('z=dict(mode='):].replace('z=dict(mode=mode', 'z=dict(mode=arm_name')
    sys.argv = [str(src), 'clean']+([] if preflight else [name])
    exec(compile(code, str(src), 'exec'), dict(raw=weights(), variant=name.removeprefix('audit-'),
                                             audit=name.startswith('audit-'), arm_name=name))


def results(name):
    mode, audit = name.removeprefix('audit-'), name.startswith('audit-')
    root = ROOT/name
    log = (root/'arm/native.private.log').read_text()
    marker = f'SWIFT16 mode={mode} audit={int(audit)} gain={0.5 if mode == "adapter" else 0} scale={1 if mode == "native" else 0.75}'
    need(log.count(marker) == 1 and 'DRAFFAST int8=1 planar=1 profile=mixed head=q8' in log and
         'DFlash2 HEAD4 active: Q8 owners=0,1,2,3 rows=62080' in log, 'wrong live mode')
    if mode == 'adapter':
        pin(root/'pilot/frozen.bin', EXPORT)
    for file in ('asks.bin', 'hidden.bin'):
        need((root/'pilot'/file).exists() == audit, 'observer separation')
    stats = json.loads((root/'stats.json').read_text())
    rows = list(map(json.loads, (root/'arm/requests.private.jsonl').read_text().splitlines()))
    for i, (a, b) in enumerate(zip(reference(), rows, strict=True)):
        for k in ('tokens', 'output_sha256', 'finish', 'generated', 'n', 'read_n', 'reused', 'resume', 'input_sha256'):
            need(a[k] == b[k], f'{name} request {i} changed {k}')
        d = b['diagnostics']['dflash']
        need(d['windows']-1 == d['asks'] == sum(b['diagnostics']['widths']['noninitial_counts']) and
             d['generated'] == b['generated'] and d['accepted'] == b['accept'] <= b['offered'] == d['offered'], 'accounting')
    ds = [r['diagnostics']['dflash'] for r in rows]
    asks = sum(d['asks'] for d in ds)
    windows = asks+len(rows)
    expected = dict(mode=name, split='heldout', elf=ELF, requests=32, generated=12511, length=2,
                    fresh=5590, reused=0, asks=asks, windows=windows, accepted=sum(r['accept'] for r in rows),
                    offered=sum(r['offered'] for r in rows))
    need(all(stats[k] == v for k, v in expected.items()), 'aggregate accounting')
    expected.update(yield_=12511/windows, frozen=FROZEN, export=EXPORT, inputs=ref.PINS['heldout'],
                    widths=np.sum([r['diagnostics']['widths']['noninitial_counts'] for r in rows], axis=0).tolist())
    if not audit:
        expected.update(decode_tps=12511000/sum(r['tg_ms'] for r in rows),
                        ask_ms_rounded=sum(d['asks']*d['ask_mean_ms'] for d in ds)/asks)
    print(json.dumps(expected), flush=True)
    return rows


def verify(mode, tape, live, rows):
    need(len(tape) == len(live) and (live['B'] == 8).all() and
         all(np.array_equal(tape[k], live[k]) for k in ('pos', 'anchor')), 'observer join')
    gold = []
    for r in rows:
        prev = -1
        y = r['tokens']
        for k in range(r['diagnostics']['dflash']['asks']):
            a = live[len(gold)]
            at = int(a['pos'])-r['n']
            need((at == 0 if not k else prev < at <= prev+8) and 0 <= at < len(y) and a['anchor'] == y[at], 'anchor')
            if k:
                need(list(live[len(gold)-1]['proposal'][:at-prev-1]) == y[prev+1:at], 'noncausal advance')
            gold.append((y[at+1:at+8]+[-1]*7)[:7])
            prev = at
    need(len(gold) == len(tape), 'trailing asks')
    scale = 1 if mode == 'native' else .75
    pred, _ = ref.walk(tape, tape['u'], scale)
    need(np.array_equal(pred, live['proposal']), 'proposal mismatch')
    u, ids = tape['u'], tape['ids']
    need(((ids >= 0) & (ids < 248320)).all() and (np.diff(np.sort(ids)) > 0).all() and
         all(np.isfinite(tape[k]).all() for k in ('first','tail','h','u')), 'invalid candidates')
    mine = ids == pred[..., None]
    margin = np.where(mine, u, -np.inf).max(2)-np.where(mine, -np.inf, u).max(2)
    need(np.array_equal(margin, tape['margin']), 'signed unary margin mismatch')
    model, head = ref.frozen(), ref.head()
    max_hidden, max_logit, total = 0., 0., 0.
    for i, t in ref.batches(np.arange(len(tape)*7)):
        h = tape['h'][i, t+1]
        if mode == 'adapter':
            expected = h+.5*ref.forward(ref.features(tape, model, i, t), t, model)[1]
            h = tape['corrected'][i, t]
            need(np.allclose(h, expected, rtol=2e-5, atol=2e-5), 'rank32 activation mismatch')
            max_hidden = max(max_hidden, float(np.abs(h-expected).max()))
        err = np.abs(ref.logits(h, ref.weights(head, ids[i, t]))-u[i, t])
        max_logit = max(max_logit, float(err.max()))
        total += float(err.sum())
    need(total/u.size < .005 and max_logit < .5, 'Q8 replay')
    print(json.dumps(dict(mode=mode, asks=len(tape), max_hidden=max_hidden, mean_q8=total/u.size,
                          max_q8=max_logit, differing_proposals=0, differing_margins=0,
                          observed=ref.metrics(tape, np.array(gold), u, scale)[0])))


def check(mode):
    name = 'audit-'+mode
    path = ROOT/name/'pilot'
    dtype = ref.TRACE.descr+[('margin', '<f4', 7)]
    if mode == 'adapter':
        dtype += [('corrected', '<f4', (7, 2048))]
    verify(mode, np.memmap(path/'hidden.bin', np.dtype(dtype), 'r'), np.memmap(path/'asks.bin', ref.LIVE, 'r'), results(name))


def fixture():
    # Old native asks only. Exercise all joins and projection checks without GPU.
    old = BASE/'heldout/pilot'
    t = np.memmap(old/'hidden.bin', ref.TRACE, 'r')
    a = np.memmap(old/'asks.bin', ref.LIVE, 'r')
    tape = np.empty(len(t), np.dtype(ref.TRACE.descr+[('margin', '<f4', 7)]))
    for k in t.dtype.names:
        tape[k] = t[k]
    mask = t['ids'] == a['proposal'][..., None]
    tape['margin'] = np.where(mask, t['u'], -np.inf).max(2)-np.where(mask, -np.inf, t['u']).max(2)
    verify('native', tape, a, reference())
    # Exercise exact device layout, row indexing and wave accumulation on the same features.
    raw = np.frombuffer(weights(), '<f4')
    mean, inv, down, bias, up = np.split(raw, [2048, 4096, 200704, 200928])
    down = down.reshape(32, 6144)
    m = ref.frozen()
    error = 0.
    for i, j in ref.batches(np.arange(512*7), 64):
        x = np.concatenate([factor*np.clip((t['h'][i, row]-mean)*inv, -5, 5)
                            for row, factor in ((j+1, 1), (j, .5), (0, .5))], 1)
        z = np.zeros((len(i), 32, 256), 'f')
        for k in range(0, 2048, 256):
            for offset in (0, 2048, 4096):
                b = slice(offset+k, offset+k+256)
                z += x[:, None, b]*down[:, b]
        z = z.reshape(len(i), 32, 4, 64)
        while z.shape[-1] > 1:
            left, right = np.split(z, 2, -1)
            z = left+right
        projected = np.tanh(z[..., 0].sum(2)+bias.reshape(7, 32)[j]) @ up.reshape(32, 2048)
        expected = ref.forward(ref.features(t, m, i, j), j, m)[1]
        error = max(error, float(np.max(np.abs(.5*(expected-projected)))))
    print('CPU export max hidden delta error', error)
    need(error < 2e-5, 'layout mismatch')


if __name__ == '__main__':
    os.umask(0o077)
    need(Path.cwd() == ROOT and __debug__, 'run from research root without -O')
    _, cmd = sys.argv
    weights()
    reference()
    if cmd == 'preflight':
        ref.head()
        collect('adapter', preflight=True)
    elif cmd == 'fixture':
        fixture()
    elif cmd == 'compare':
        for mode in MODES:
            results(mode)
    elif cmd in MODES or cmd in ['audit-'+m for m in MODES]:
        collect(cmd)
        results(cmd)
    elif cmd in ['check-'+m for m in MODES]:
        check(cmd[6:])
    else:
        raise SystemExit('preflight | fixture | [audit-|check-]{native,calibrated,adapter} | compare')
