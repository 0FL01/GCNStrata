#!/usr/bin/env python3
"""Negative controls. All seeded defects live in one test-only build and are
selected by SEEDED_DEFECT, so a single host compile covers them.
mutants.py ENGINE_TREE WORKDIR MOCK_OBJECT UNMODIFIED_EXE"""
import json, os, shutil, subprocess, sys
tree, work, mock, clean = sys.argv[1:]
here = os.path.dirname(os.path.abspath(__file__)); d = work+'/tree'
shutil.rmtree(d, ignore_errors=True); os.makedirs(work, exist_ok=True)
shutil.copytree(tree+'/src', d+'/src'); os.symlink(tree+'/include', d+'/include')
EDITS = [
    ('memory.hpp', 'namespace nemo {\n', 'namespace nemo {\ninline bool defect(const char* n) { static const std::string v=std::getenv("SEEDED_DEFECT")?std::getenv("SEEDED_DEFECT"):""; return v==n; }\n'),
    ('remote.hpp', 'HIP_OK(hipStreamWaitEvent(stream[d],sent,0));', 'if (!defect("no-request-wait")) HIP_OK(hipStreamWaitEvent(stream[d],sent,0));'),
    ('remote.hpp', 'HIP_OK(hipStreamWaitEvent(fork,replied[d],0));', 'if (!defect("no-reply-wait")) HIP_OK(hipStreamWaitEvent(fork,replied[d],0));'),
    ('remote.hpp', '"blk."+std::to_string(block)+"."', '"blk."+std::to_string(block==25 && defect("wrong-bank") ? 24 : block)+"."'),
    ('stage.hpp', 'if(count==1) b.link->single(*b.bank,probe_input,', 'if(count==1) b.link->single(*b.bank,defect("lost-probe") ? b.shortcut : probe_input,'),
    ('remote.hpp', 'if (!q || std::atoi(q)<queues)', 'if (!defect("shared-queues") && (!q || std::atoi(q)<queues))'),
    ('block.hpp', 'HIP_OK(hipStreamWaitEvent(s,side->done,0));', 'if (!defect("no-tile-join")) HIP_OK(hipStreamWaitEvent(s,side->done,0));'),
    ('gdp_split.hpp', 'HIP_OK(hipStreamWaitEvent(c.stream,sent,0));', 'if (!defect("split-no-request-wait")) HIP_OK(hipStreamWaitEvent(c.stream,sent,0));'),
    ('gdp_split.hpp', 'HIP_OK(hipStreamWaitEvent(side,c.replied,0));', 'if (!defect("split-no-reply-wait")) HIP_OK(hipStreamWaitEvent(side,c.replied,0));'),
    ('gdp_split.hpp', 'if (!q || std::atoi(q)<min_queues)', 'if (!defect("shared-queues") && (!q || std::atoi(q)<min_queues))'),
    ('block.hpp', 'HIP_OK(hipStreamWaitEvent(s,assist->done,0));', 'if (!defect("split-no-join")) HIP_OK(hipStreamWaitEvent(s,assist->done,0));'),
    ('stage.hpp', '"blk."+std::to_string(b->idx)+".gdp_k.weight"', '"blk."+std::to_string(b->idx==22 && defect("split-wrong-bank") ? 23 : b->idx)+".gdp_k.weight"'),
    ('gdp.hpp', 'const float* from = speculative ? read_matrix : matrix;', 'const float* from = speculative && !defect("step-wrong-bank") ? read_matrix : matrix;'),
]
for f, a, b in EDITS:
    p = f'{d}/src/nemo/{f}'; s = open(p).read(); assert s.count(a) >= 1, (f, a); open(p, 'w').write(s.replace(a, b, 1))
exe = work+'/seeded'; subprocess.check_call([here+'/build.sh', d, exe, mock])
xr = dict(NEMO_PROFILE='t2-think', NEMO_REMOTE_ROUTE='1', GPU_MAX_HW_QUEUES='12', _exe=exe)
cfg = {'reference': dict(NEMO_PROFILE='t2-think'), 'no-defect': dict(xr)}
for m in ('no-request-wait', 'no-reply-wait', 'wrong-bank', 'lost-probe', 'no-tile-join'): cfg[m] = dict(xr, SEEDED_DEFECT=m)
cfg['shared-queues'] = dict(xr, SEEDED_DEFECT='shared-queues', GPU_MAX_HW_QUEUES='1')
sp = dict(xr, NEMO_SPLIT_GDP='all', GPU_MAX_HW_QUEUES='16')
alone = {k: v for k, v in sp.items() if k != 'NEMO_REMOTE_ROUTE'}
cfg.update({'split-all': dict(sp), 'split-restart': dict(sp, NEMO_SPLIT_GDP='restart'), 'split-alone': dict(alone), 'split-alone-restart': dict(alone, NEMO_SPLIT_GDP='restart')})
for m in ('split-no-request-wait', 'split-no-reply-wait', 'split-no-join', 'split-wrong-bank'): cfg[m] = dict(sp, SEEDED_DEFECT=m)
cfg['split-shared-queues'] = dict(sp, SEEDED_DEFECT='shared-queues', GPU_MAX_HW_QUEUES='1')
local = dict(NEMO_PROFILE='t2-think', _exe=exe)
cfg.update({'step-64': dict(local, NEMO_GDP_STEP='64'), 'step-32-out': dict(local, NEMO_GDP_STEP='32', NEMO_GDP_OUT='2'), 'step-16': dict(local, NEMO_GDP_STEP='16')})
cfg['step-wrong-bank'] = dict(local, NEMO_GDP_STEP='16', SEEDED_DEFECT='step-wrong-bank')
good = ('reference', 'no-defect', 'shared-queues', 'split-all', 'split-restart', 'split-alone', 'split-alone-restart', 'split-shared-queues', 'step-64', 'step-32-out', 'step-16')
r = subprocess.run([sys.executable, '-B', here+'/replay.py', clean, work+'/run', json.dumps(cfg)], capture_output=True, text=True)
print(r.stdout, r.stderr[-1500:])
state = {l.split()[1].rstrip(':'): l.split()[0] for l in r.stdout.splitlines() if l[:4] in ('PASS', 'FAIL')}
# Waits only point back in enqueue order: sharing queues is slow, never a deadlock.
want = {k: 'PASS' if k in good else 'FAIL' for k in cfg}
bad = {k: state.get(k) for k in want if state.get(k) != want[k]}
print('all seeded defects detected' if not bad else f'UNEXPECTED {bad}'); sys.exit(bool(bad))
