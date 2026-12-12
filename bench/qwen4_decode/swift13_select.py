"""Frozen synthetic selector: timed arms have neither trace nor proposal recording."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path('/home/radneon/strata-rd/swift13-select')
BASE = ROOT.parent/'swift13-rerank'
ELF = '39ee0d3a546e2b002481569cb710f7d15adaf0247885894dc71fa3d5d18fb58c'
FROZEN = '459966e3a41d1bf285225ce00572c3fcf6c0c0eaebf662025a64f6ce7ac47d4a'
MODES = ('clean', 'viterbi', 'rank')


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def pin(p, digest):
    need(hashlib.sha256(p.read_bytes()).hexdigest() == digest, f'pin mismatch: {p.name}')


pin(BASE/'swift13_rank.py', '21d71e2901d2a19a69b4036164b1115bbf9179587ec34ce7b69d6dd567597074')
sys.path.insert(0, str(BASE))
import swift13_rank as ref

AUDIT = np.dtype(ref.TRACE.descr+[('scores', '<f4', (7, 16))])


def weights():
    pin(BASE/'frozen/rank.npz', FROZEN)
    model = ref.frozen()
    raw = b''.join(model[k].astype('<f4').tobytes() for k in ('w', 'b', 'v'))
    need(len(raw) == 1920 and all(np.isfinite(v).all() for v in model.values()), 'frozen export')
    return raw


def check(mode, trace, hist, proposals):
    # Use the actual preceding proposal, never a teacher-forced continuation.
    ids = trace['ids']
    edges = np.empty((len(ids), 7, 16, 16), 'f')
    edges[:, 0] = trace['first'][:, None]
    edges[:, 1:] = trace['tail']
    native = ref.walk((ids, None, edges, None, None), 'native')
    d = ref.prepare(trace, native, hist)
    model = ref.frozen()
    expected = np.empty_like(trace['scores'])
    prev = np.zeros(len(ids), int)
    for t in range(7):
        score = edges[np.arange(len(ids)), t, prev]
        if mode == 'rank':
            x = ref.features(d, t, prev, proposals[:, :t])
            score += np.tanh(x @ model['w']+model['b']) @ model['v']
        else:
            score += d[3][:, t]
        expected[:, t] = score
        match = ids[:, t] == proposals[:, t, None]
        need(match.any(1).all(), 'selected outside top16')
        prev = match.argmax(1)
        need(np.array_equal(prev, trace['scores'][:, t].argmax(1)), 'live argmax mismatch')
    error = np.abs(expected-trace['scores'])
    post = ref.walk(d, model if mode == 'rank' else 'viterbi')
    print(mode, 'asks', len(ids), 'max_abs', float(error.max()), 'different_tokens', int((post != proposals).sum()))
    need(error.max() < 5e-5 and np.array_equal(post, proposals), 'posthoc selector mismatch')


def fixture():
    # Exercise the actual C++ implementation on all frozen heldout frontiers, no label scoring.
    trace, _, hist, _, _, _ = ref.read('heldout')
    inp = np.empty(len(trace), np.dtype([('h', '<i4', 128), ('r', ref.TRACE)]))
    inp['h'], inp['r'] = hist, trace
    driver = r'''
#include "swift13_select.hpp"
int main() {
    swift13::Selector s;
    int32_t h[128], ids[112], out[7];
    float u[112], e[1552], scores[112];
    int64_t p; int32_t a;
    while (fread(h,sizeof h,1,stdin)) {
        if (!fread(&p,8,1,stdin) || !fread(&a,4,1,stdin) || !fread(ids,sizeof ids,1,stdin) ||
            !fread(u,sizeof u,1,stdin) || !fread(e,sizeof e,1,stdin) || a != h[127]) return 2;
        s.choose(ids,u,e,h,127,a,out,scores);
        fwrite(out,sizeof out,1,stdout); fwrite(scores,sizeof scores,1,stdout);
    }
}
'''
    with tempfile.TemporaryDirectory(dir=ROOT) as td:
        exe = Path(td)/'test'
        w = Path(td)/'weights'
        w.write_bytes(weights())
        subprocess.run(['g++', '-O3', '-std=c++17', '-Isource/src/program', '-x', 'c++', '-', '-o', exe],
                       input=driver.encode(), check=True)
        for mode in MODES[1:]:
            raw = subprocess.check_output([exe], input=inp.tobytes(), env=dict(os.environ,
                STRATA_DFLASH2_SELECT=mode, STRATA_DFLASH2_RANK_WEIGHTS=str(w)))
            z = np.frombuffer(raw, np.dtype([('tokens', '<i4', 7), ('scores', '<f4', (7, 16))]))
            observed = np.empty(len(trace), AUDIT)
            for k in trace.dtype.names:
                observed[k] = trace[k]
            observed['scores'] = z['scores']
            check(mode, observed, hist, z['tokens'])


def collect(mode, audit=False, preflight=False):
    src = ROOT.parent/'swift13-pilot/synthetic.py'
    pin(src, '6abd4b89f00a5412397aa50ba2678b79e64f1494bc34ef40d93655a587d2fbc7')
    text = src.read_text()
    def part(a, b):
        return text[text.index(a):text.index(b, text.index(a))]
    code = text[:text.index('if mode[0].isdigit()')].replace("here=R/'swift13-pilot'", 'here=Path.cwd()')
    code += f"w.ELF=here/'build/strata';sha='{ELF}'\n"
    code += part('profile.pinned(w.ELF', 'env=dict(cfg')
    code += "env=dict(cfg['env'])\n"
    code += "assert not any(k in env for k in ('STRATA_DFLASH2_RECORD','STRATA_DFLASH2_REPLAY','STRATA_DFLASH2_SELECT','STRATA_DFLASH2_RERANK_TRACE'))\n"
    if mode != 'clean':
        code += f"env['STRATA_DFLASH2_SELECT']='{mode}'\n"
    if mode == 'rank':
        code += "(out/'pilot/frozen.bin').write_bytes(raw_weights)\nenv['STRATA_DFLASH2_RANK_WEIGHTS']='/pilot/frozen.bin'\n"
    if audit:
        code += "env.update(STRATA_DFLASH2_RECORD='/pilot/asks.bin',STRATA_DFLASH2_RERANK_TRACE='/pilot/audit.bin')\n"
    code += part('fn=inspect.getsource', 'rec=list(struct.iter_unpack')
    code += text[text.index('z=dict(mode='):].replace('z=dict(mode=mode', 'z=dict(mode=arm_mode')
    name = ('audit-' if audit else '')+mode
    sys.argv = [str(src), 'clean']+([] if preflight else [name])
    exec(compile(code, str(src), 'exec'), dict(raw_weights=weights(), arm_mode=name))


def results(name):
    root = ROOT/name
    stats = json.loads((root/'stats.json').read_text())
    need(stats['elf'] == ELF and stats['mode'] == name and stats['split'] == 'heldout', 'arm identity')
    rows = list(map(json.loads, (root/'arm/requests.private.jsonl').read_text().splitlines()))
    for src, r in zip(ref.inputs('heldout'), rows, strict=True):
        need(src['input_sha256'] == r['input_sha256'] and r['output_sha256'] == ref.ids_sha(r['tokens'])
             and len(src['ids']) == r['n'] and r['generated'] == len(r['tokens']), 'trajectory identity')
    return rows


def audit_scores(mode):
    name = 'audit-'+mode
    rows = results(name)
    path = ROOT/name/'pilot'
    tape = np.frombuffer((path/'asks.bin').read_bytes(), ref.LIVE)
    trace = np.frombuffer((path/'audit.bin').read_bytes(), AUDIT)
    need(len(tape) == len(trace) and (tape['B'] == 8).all() and
         all(np.array_equal(tape[k], trace[k]) for k in ('pos', 'anchor')), 'audit join')
    h = []
    for r, src in zip(rows, ref.inputs('heldout'), strict=True):
        prev = -1
        for k in range(r['diagnostics']['dflash']['asks']):
            a = tape[len(h)]
            i = int(a['pos'])-r['n']
            need((i == 0 if not k else prev < i <= prev+8) and a['anchor'] == r['tokens'][i], 'anchor join')
            h.append(([-1]*128+src['ids']+r['tokens'][:i+1])[-128:])
            prev = i
    need(len(h) == len(trace), 'trailing records')
    check(mode, trace, np.array(h), tape['proposal'])


def compare():
    clean = results('clean')
    for name in MODES:
        rows = results(name)
        ds = [r['diagnostics']['dflash'] for r in rows]
        asks = sum(d['asks'] for d in ds)
        windows = sum(d['windows'] for d in ds)
        generated = sum(r['generated'] for r in rows)
        widths = np.sum([r['diagnostics']['widths']['noninitial_counts'] for r in rows], axis=0)
        need(widths.sum() == asks == windows-len(rows), 'width accounting')
        log = (ROOT/name/'arm/native.private.log').read_text()
        times = re.findall(r'swift13 select: (\d+) asks copy_ms=([\d.]+) cpu_ms=([\d.]+)', log)
        need([int(t[0]) for t in times] == ([] if name == 'clean' else [d['asks'] for d in ds if d['asks']]), 'selector activity')
        for a, b in zip(clean, rows, strict=True):
            need(all(a[k] == b[k] for k in ('input_sha256', 'n', 'read_n', 'reused', 'resume')), 'prefix mismatch')
        changed = [i for i, (a, b) in enumerate(zip(clean, rows)) if (a['tokens'], a['finish']) != (b['tokens'], b['finish'])]
        print(json.dumps(dict(mode=name, changed_requests=changed, asks=asks, windows=windows,
            generated=generated, yield_=generated/windows, widths=widths.tolist(),
            accept=sum(r['accept'] for r in rows), offered=sum(r['offered'] for r in rows),
            decode_tps=1000*generated/sum(r['tg_ms'] for r in rows),
            mean_ask_ms_rounded=sum(d['asks']*d['ask_mean_ms'] for d in ds)/asks,
            copy_us=1000*sum(float(t[1]) for t in times)/asks,
            cpu_us=1000*sum(float(t[2]) for t in times)/asks)))


if __name__ == '__main__':
    os.umask(0o077)
    need(Path.cwd() == ROOT and __debug__, 'run from research root without -O')
    _, cmd = sys.argv
    if cmd == 'fixture':
        fixture()
    elif cmd == 'preflight':
        collect('rank', preflight=True)
    elif cmd == 'compare':
        compare()
    elif cmd in MODES:
        collect(cmd)
    elif cmd in ('audit-rank', 'audit-viterbi'):
        collect(cmd[6:], audit=True)
        audit_scores(cmd[6:])
    elif cmd in ('check-rank', 'check-viterbi'):
        audit_scores(cmd[6:])
    else:
        raise SystemExit('fixture | preflight | clean | viterbi | rank | compare | audit-{rank,viterbi}')
