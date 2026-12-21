#!/usr/bin/env python3
"""NEMO_TAIL_NORM on the symbolic runtime, with its own seeded defects.
tail.py ENGINE_TREE WORKDIR MOCK_OBJECT      (use a fresh WORKDIR)

As in front.py, this test-only copy selects the top 64, so decoded rows also
take the sparse DSA path. Order and addresses only, no arithmetic, no timing."""
import json, os, shutil, subprocess, sys
tree, work, mock = sys.argv[1:]
here = os.path.dirname(os.path.abspath(__file__)); d = work+'/tree'
shutil.rmtree(d, ignore_errors=True); os.makedirs(work, exist_ok=True)
shutil.copytree(tree+'/src', d+'/src'); os.symlink(tree+'/include', d+'/include')
EDITS = [
    ('memory.hpp', 'namespace nemo {\n', 'namespace nemo {\ninline bool defect(const char* n) { static const std::string v=std::getenv("SEEDED_DEFECT")?std::getenv("SEEDED_DEFECT"):""; return v==n; }\n'),
    ('dsa.hpp', 'ih = 4, top = 2048;', 'ih = 4, top = 64;'),
    ('dsa.hpp', '&& top == 2048);', '&& top == 64);'),
    ('moe.hpp', 'if (ready) HIP_OK(hipStreamWaitEvent(s,ready,0));\n            return', 'if (ready && !defect("tail-no-join")) HIP_OK(hipStreamWaitEvent(s,ready,0));\n            return'),
    ('block.hpp', 'fold=tail->update(r,tail->ffn,moe->routed);', 'fold=tail->update(r,tail->ffn,defect("tail-lost-route") ? nullptr : moe->routed);'),
    ('block.hpp', 'fold=tail->update(r,tail->mixer,nullptr);', 'fold=tail->update(r,defect("tail-wrong-update") && ffn ? tail->ffn : tail->mixer,nullptr);'),
    ('block.hpp', 'else next->first_norm(fold);', 'else (defect("tail-wrong-norm") ? this : next)->first_norm(fold);'),
    ('stage.hpp', 'fused(),following(i,last));', 'fused(),following(i,defect("tail-past-split") ? blocks.size() : size_t(last)));'),
]
for f, a, b in EDITS:
    p = f'{d}/src/nemo/{f}'; s = open(p).read(); assert s.count(a) == 1 or f == 'memory.hpp', (f, a); open(p, 'w').write(s.replace(a, b, 1))
exe = work+'/seeded'; subprocess.check_call([here+'/build.sh', d, exe, mock])
stock = dict(NEMO_PROFILE='t2-think', MOCK_TOP='64'); on = dict(stock, NEMO_TAIL_NORM='2')
# The first arm of each profile is the reference replay.py compares with.
cfg = {'stock': dict(stock), 'tail-1': dict(stock, NEMO_TAIL_NORM='1'), 'tail-2': dict(on), 'tail-one-queue': dict(on, GPU_MAX_HW_QUEUES='1'),
       'tail-step-out': dict(on, NEMO_GDP_STEP='16', NEMO_GDP_OUT='2'), 'tail-front': dict(on, NEMO_DSA_FRONT='1'),
       'tail-far': dict(on, NEMO_REMOTE_ROUTE='1', NEMO_SPLIT_GDP='all', GPU_MAX_HW_QUEUES='16'),
       'stock-t1': dict(stock, NEMO_PROFILE='t1'), 'tail-1-t1': dict(stock, NEMO_PROFILE='t1', NEMO_TAIL_NORM='1'), 'tail-2-t1': dict(on, NEMO_PROFILE='t1')}
good = tuple(cfg)
for m in ('tail-no-join', 'tail-lost-route', 'tail-wrong-update', 'tail-wrong-norm', 'tail-past-split'): cfg[m] = dict(on, SEEDED_DEFECT=m)
r = subprocess.run([sys.executable, '-B', here+'/replay.py', exe, work+'/run', json.dumps(cfg)], capture_output=True, text=True)
print(r.stdout, r.stderr[-1500:])
state = {l.split()[1].rstrip(':'): l.split()[0] for l in r.stdout.splitlines() if l[:4] in ('PASS', 'FAIL')}
want = {k: 'PASS' if k in good else 'FAIL' for k in cfg}
bad = {k: state.get(k) for k in want if state.get(k) != want[k]}
print('tail norm matches stock, all seeded defects detected' if not bad else f'UNEXPECTED {bad}'); sys.exit(bool(bad))
