#!/usr/bin/env python3
"""NEMO_GDP_CHAIN / NEMO_SHARED_CHAIN on the symbolic runtime, with seeded defects.
chain.py ENGINE_TREE WORKDIR MOCK_OBJECT      (use a fresh WORKDIR)

As in front.py, this test-only copy selects the top 64, so decoded rows also
take the sparse DSA path. It checks addresses, order between launches, and the
ticket and count the host predicts for each launch. The wait inside a launch is
device code and is not exercised here."""
import json, os, shutil, subprocess, sys
tree, work, mock = sys.argv[1:]
here = os.path.dirname(os.path.abspath(__file__)); d = work+'/tree'
shutil.rmtree(d, ignore_errors=True); os.makedirs(work, exist_ok=True)
shutil.copytree(tree+'/src', d+'/src'); os.symlink(tree+'/include', d+'/include')
EDITS = [
    ('memory.hpp', 'namespace nemo {\n', 'namespace nemo {\ninline bool defect(const char* n) { static const std::string v=std::getenv("SEEDED_DEFECT")?std::getenv("SEEDED_DEFECT"):""; return v==n; }\n'),
    ('dsa.hpp', 'ih = 4, top = 2048;', 'ih = 4, top = 64;'),
    ('dsa.hpp', '&& top == 2048);', '&& top == 64);'),
    ('gdp.hpp', 'const float* past = speculative ? read_history : history;', 'const float* past = speculative && !defect("chain-old-history") ? read_history : history;'),
    ('gdp.hpp', 'float* next = speculative ? next_history : history;', 'float* next = speculative && !defect("chain-wrong-bank") ? next_history : history;'),
    ('gdp.hpp', 'const bool out = chain_level > 1 && !after;', 'const bool out = chain_level > 1 && (!after || defect("chain-lost-tail"));'),
    ('chain.hpp', 'tickets += jobs;', 'if (!defect("chain-lost-ticket")) tickets += jobs;'),
    ('moe.hpp', 'static_cast<const q8i::I*>(shared_down),', 'static_cast<const q8i::I*>(defect("chain-wrong-weights") ? shared_up : shared_down),'),
]
for f, a, b in EDITS:
    p = f'{d}/src/nemo/{f}'; s = open(p).read(); assert s.count(a) == 1 or f == 'memory.hpp', (f, a); open(p, 'w').write(s.replace(a, b, 1))
exe = work+'/seeded'; subprocess.check_call([here+'/build.sh', d, exe, mock])
stock = dict(NEMO_PROFILE='t2-think', MOCK_TOP='64'); on = dict(stock, NEMO_GDP_CHAIN='2', NEMO_SHARED_CHAIN='1')
# The first arm of each profile is the reference replay.py compares with.
cfg = {'stock': dict(stock), 'gdp-1': dict(stock, NEMO_GDP_CHAIN='1'), 'gdp-1-out': dict(stock, NEMO_GDP_CHAIN='1', NEMO_GDP_OUT='2'),
       'gdp-2': dict(stock, NEMO_GDP_CHAIN='2'), 'shared': dict(stock, NEMO_SHARED_CHAIN='1'), 'both': dict(on), 'both-one-queue': dict(on, GPU_MAX_HW_QUEUES='1'),
       'both-front': dict(on, NEMO_DSA_FRONT='1'), 'both-tail-1': dict(on, NEMO_TAIL_NORM='1'), 'both-tail-2': dict(on, NEMO_TAIL_NORM='2'),
       'both-far': dict(on, NEMO_REMOTE_ROUTE='1', NEMO_SPLIT_GDP='all', GPU_MAX_HW_QUEUES='16'),
       'stock-t1': dict(stock, NEMO_PROFILE='t1'), 'both-t1': dict(on, NEMO_PROFILE='t1')}
good = tuple(cfg)
for m in ('chain-old-history', 'chain-wrong-bank', 'chain-lost-ticket', 'chain-wrong-weights'): cfg[m] = dict(on, SEEDED_DEFECT=m)
cfg['chain-lost-tail'] = dict(on, NEMO_TAIL_NORM='1', SEEDED_DEFECT='chain-lost-tail')
r = subprocess.run([sys.executable, '-B', here+'/replay.py', exe, work+'/run', json.dumps(cfg)], capture_output=True, text=True)
print(r.stdout, r.stderr[-1500:])
state = {l.split()[1].rstrip(':'): l.split()[0] for l in r.stdout.splitlines() if l[:4] in ('PASS', 'FAIL')}
want = {k: 'PASS' if k in good else 'FAIL' for k in cfg}
bad = {k: state.get(k) for k in want if state.get(k) != want[k]}
print('chain matches stock, all seeded defects detected' if not bad else f'UNEXPECTED {bad}'); sys.exit(bool(bad))
