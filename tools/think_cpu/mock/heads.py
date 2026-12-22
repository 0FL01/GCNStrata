#!/usr/bin/env python3
"""NEMO_GDP_HEADS on the symbolic runtime, with seeded defects.
heads.py ENGINE_TREE WORKDIR MOCK_OBJECT      (use a fresh WORKDIR)

As in chain.py, this test-only copy selects the top 64. It checks addresses,
banks and order between launches. Which CTA closes a head is device code: the
row counts are a static_assert in gdp_heads.hpp, the rest is heads_probe.hip."""
import json, os, shutil, subprocess, sys
tree, work, mock = sys.argv[1:]
here = os.path.dirname(os.path.abspath(__file__)); d = work+'/tree'
shutil.rmtree(d, ignore_errors=True); os.makedirs(work, exist_ok=True)
shutil.copytree(tree+'/src', d+'/src'); os.symlink(tree+'/include', d+'/include')
EDITS = [
    ('memory.hpp', 'namespace nemo {\n', 'namespace nemo {\ninline bool defect(const char* n) { static const std::string v=std::getenv("SEEDED_DEFECT")?std::getenv("SEEDED_DEFECT"):""; return v==n; }\n'),
    ('dsa.hpp', 'ih = 4, top = 2048;', 'ih = 4, top = 64;'),
    ('dsa.hpp', '&& top == 2048);', '&& top == 64);'),
    ('gdp.hpp', '            speculative ? read_matrix : matrix,\n', '            speculative && !defect("heads-old-state") ? read_matrix : matrix,\n'),
    ('gdp.hpp', '            speculative ? next_matrix : matrix,\n', '            speculative && !defect("heads-wrong-state") ? next_matrix : matrix,\n'),
    ('gdp.hpp', '            speculative ? read_history : history,\n', '            speculative && !defect("heads-old-history") ? read_history : history,\n'),
    ('gdp.hpp', '            speculative ? next_history : history,\n', '            speculative && !defect("heads-wrong-history") ? next_history : history,\n'),
]
for f, a, b in EDITS:
    p = f'{d}/src/nemo/{f}'; s = open(p).read(); assert s.count(a) == 1 or f == 'memory.hpp', (f, a); open(p, 'w').write(s.replace(a, b, 1))
exe = work+'/seeded'; subprocess.check_call([here+'/build.sh', d, exe, mock])
stock = dict(NEMO_PROFILE='t2-think', MOCK_TOP='64'); on = dict(stock, NEMO_GDP_HEADS='1')
# The first arm of each profile is the reference replay.py compares with.
cfg = {'stock': dict(stock), 'heads': dict(on), 'heads-out': dict(on, NEMO_GDP_OUT='2'), 'heads-one-queue': dict(on, GPU_MAX_HW_QUEUES='1'),
       'heads-front': dict(on, NEMO_GDP_OUT='2', NEMO_DSA_FRONT='1'), 'heads-tail-1': dict(on, NEMO_TAIL_NORM='1'),
       'heads-shared': dict(on, NEMO_SHARED_CHAIN='1'),
       'heads-far': dict(on, NEMO_REMOTE_ROUTE='1', NEMO_SPLIT_GDP='all', GPU_MAX_HW_QUEUES='16'),
       'stock-t1': dict(stock, NEMO_PROFILE='t1'), 'heads-t1': dict(on, NEMO_PROFILE='t1')}
good = tuple(cfg)
for m in ('heads-old-state', 'heads-wrong-state', 'heads-old-history', 'heads-wrong-history'): cfg[m] = dict(on, SEEDED_DEFECT=m)
r = subprocess.run([sys.executable, '-B', here+'/replay.py', exe, work+'/run', json.dumps(cfg)], capture_output=True, text=True)
print(r.stdout, r.stderr[-1500:])
state = {l.split()[1].rstrip(':'): l.split()[0] for l in r.stdout.splitlines() if l[:4] in ('PASS', 'FAIL')}
want = {k: 'PASS' if k in good else 'FAIL' for k in cfg}
bad = {k: state.get(k) for k in want if state.get(k) != want[k]}
print('heads matches stock, all seeded defects detected' if not bad else f'UNEXPECTED {bad}'); sys.exit(bool(bad))
