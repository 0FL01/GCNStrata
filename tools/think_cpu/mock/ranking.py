#!/usr/bin/env python3
"""NEMO_DSA_SELECT on the symbolic runtime, with seeded defects.
ranking.py ENGINE_TREE WORKDIR MOCK_OBJECT      (use a fresh WORKDIR)

As in front.py, this test-only copy selects the top 64, so decoded rows and the
MTP rows take the sparse path. Buffers and order between launches only: the
ranking itself is checked against an oracle by select_probe.hip."""
import json, os, shutil, subprocess, sys
tree, work, mock = sys.argv[1:]
here = os.path.dirname(os.path.abspath(__file__)); d = work+'/tree'
shutil.rmtree(d, ignore_errors=True); os.makedirs(work, exist_ok=True)
shutil.copytree(tree+'/src', d+'/src'); os.symlink(tree+'/include', d+'/include')
EDITS = [
    ('memory.hpp', 'namespace nemo {\n', 'namespace nemo {\ninline bool defect(const char* n) { static const std::string v=std::getenv("SEEDED_DEFECT")?std::getenv("SEEDED_DEFECT"):""; return v==n; }\n'),
    ('dsa.hpp', 'ih = 4, top = 2048;', 'ih = 4, top = 64;'),
    ('dsa.hpp', '&& top == 2048);', '&& top == 64);'),
    ('dsa.hpp', 'fast->run(index, iq, iw, keys, selected, n, s);', 'fast->run(index, defect("select-wrong-query") ? q : iq, iw, keys, selected, n-int(defect("select-old-length")), s);'),
    ('dsa_select.hpp', '        rank_gather<items><<<', '        if (!defect("select-no-gather")) rank_gather<items><<<'),
    ('dsa_select.hpp', 'edge, bins, selected);\n    }', 'edge, defect("select-dirty") ? edge : bins, selected);\n    }'),
]
for f, a, b in EDITS:
    p = f'{d}/src/nemo/{f}'; s = open(p).read(); assert s.count(a) == 1 or f == 'memory.hpp', (f, a); open(p, 'w').write(s.replace(a, b, 1))
exe = work+'/seeded'; subprocess.check_call([here+'/build.sh', d, exe, mock])
stock = dict(NEMO_PROFILE='t2-think', MOCK_TOP='64'); on = dict(stock, NEMO_DSA_SELECT='1')
best = dict(on, NEMO_DSA_FRONT='1', NEMO_GDP_STEP='64', NEMO_GDP_OUT='2')
# The first arm of each profile is the reference replay.py compares with.
cfg = {'stock': dict(stock), 'select': dict(on), 'select-one-queue': dict(on, GPU_MAX_HW_QUEUES='1'), 'select-front': dict(on, NEMO_DSA_FRONT='1'),
       'select-best': dict(best), 'select-far': dict(on, NEMO_REMOTE_ROUTE='1', GPU_MAX_HW_QUEUES='16'),
       'stock-t1': dict(stock, NEMO_PROFILE='t1'), 'select-t1': dict(on, NEMO_PROFILE='t1'), 'best-t1': dict(best, NEMO_PROFILE='t1')}
good = tuple(cfg)
for m in ('select-wrong-query', 'select-old-length', 'select-no-gather', 'select-dirty'): cfg[m] = dict(on, SEEDED_DEFECT=m)
r = subprocess.run([sys.executable, '-B', here+'/replay.py', exe, work+'/run', json.dumps(cfg)], capture_output=True, text=True)
print(r.stdout, r.stderr[-1500:])
state = {l.split()[1].rstrip(':'): l.split()[0] for l in r.stdout.splitlines() if l[:4] in ('PASS', 'FAIL')}
want = {k: 'PASS' if k in good else 'FAIL' for k in cfg}
bad = {k: state.get(k) for k in want if state.get(k) != want[k]}
print('selection matches stock, all seeded defects detected' if not bad else f'UNEXPECTED {bad}'); sys.exit(bool(bad))
