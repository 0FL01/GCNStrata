#!/usr/bin/env python3
"""NEMO_DSA_FRONT on the symbolic runtime, with its own seeded defects.
front.py ENGINE_TREE WORKDIR MOCK_OBJECT      (use a fresh WORKDIR)

The replay holds 1024 rows, below the 2048 where DSA selection starts, so this
test-only copy selects the top 64: every decoded row then takes the sparse
path. Order and addresses only, no arithmetic and no timing."""
import json, os, shutil, subprocess, sys
tree, work, mock = sys.argv[1:]
here = os.path.dirname(os.path.abspath(__file__)); d = work+'/tree'
shutil.rmtree(d, ignore_errors=True); os.makedirs(work, exist_ok=True)
shutil.copytree(tree+'/src', d+'/src'); os.symlink(tree+'/include', d+'/include')
EDITS = [
    ('memory.hpp', 'namespace nemo {\n', 'namespace nemo {\ninline bool defect(const char* n) { static const std::string v=std::getenv("SEEDED_DEFECT")?std::getenv("SEEDED_DEFECT"):""; return v==n; }\n'),
    ('dsa.hpp', 'ih = 4, top = 2048;', 'ih = 4, top = 64;'),
    ('dsa.hpp', '&& top == 2048);', '&& top == 64);'),
    ('dsa.hpp', 'HIP_OK(hipStreamWaitEvent(s,f.cached,0));', 'if (!defect("front-no-join")) HIP_OK(hipStreamWaitEvent(s,f.cached,0));'),
    ('dsa.hpp', 'qin, iq, iw, index + pos*index_stride, f.counter);', 'qin, iq, iw, index + (pos-int(defect("front-old-row")))*index_stride, f.counter);'),
    ('block.hpp', 'dsa->branch(x,pos,fork->stream);', 'dsa->branch(defect("front-wrong-input") ? shortcut : x,pos,fork->stream);'),
]
for f, a, b in EDITS:
    p = f'{d}/src/nemo/{f}'; s = open(p).read(); assert s.count(a) == 1 or f == 'memory.hpp', (f, a); open(p, 'w').write(s.replace(a, b, 1))
exe = work+'/seeded'; subprocess.check_call([here+'/build.sh', d, exe, mock])
stock = dict(NEMO_PROFILE='t2-think', MOCK_TOP='64'); on = dict(stock, NEMO_DSA_FRONT='1')
# The first arm of each profile is the reference replay.py compares with.
cfg = {'stock': dict(stock), 'front': dict(on), 'front-one-queue': dict(on, GPU_MAX_HW_QUEUES='1'), 'front-step': dict(on, NEMO_GDP_STEP='16'),
       'stock-t1': dict(stock, NEMO_PROFILE='t1'), 'front-t1': dict(on, NEMO_PROFILE='t1')}
good = tuple(cfg)
for m in ('front-no-join', 'front-old-row', 'front-wrong-input'): cfg[m] = dict(on, SEEDED_DEFECT=m)
r = subprocess.run([sys.executable, '-B', here+'/replay.py', exe, work+'/run', json.dumps(cfg)], capture_output=True, text=True)
print(r.stdout, r.stderr[-1500:])
state = {l.split()[1].rstrip(':'): l.split()[0] for l in r.stdout.splitlines() if l[:4] in ('PASS', 'FAIL')}
want = {k: 'PASS' if k in good else 'FAIL' for k in cfg}
bad = {k: state.get(k) for k in want if state.get(k) != want[k]}
print('front matches stock, all seeded defects detected' if not bad else f'UNEXPECTED {bad}'); sys.exit(bool(bad))
