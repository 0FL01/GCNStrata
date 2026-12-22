# Cold prefill timing driver (moved from ppcold-20261218). cwd = a build tree
# (~/strata-rd/builds/NAME/src: serve/, book -> inputs/corpus/book.txt).
# usage: ppbench.py MODEL BINARY SIZES(comma) REPS STDERR_PATH   (PP_CTX: engine context, default 350000)
import sys, os, time, json, subprocess, contextlib, hashlib
from snapcache import engine_options, identity, negotiated
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
model, binary, sizes, reps, errpath = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(',')], int(sys.argv[4]), sys.argv[5]
if not __debug__:
    raise RuntimeError('ppbench requires assertions enabled')
errf = open(errpath, 'a')
_P = subprocess.Popen
subprocess.Popen = lambda *a, **k: _P(*a, **{**k, 'stderr': errf})
from serve.nemo.engine import Engine
from serve.nemo.chat import render
from serve.nemo.tekken import Tekken
options = engine_options(model)
tok = Tekken(model)
book = list(tok.encode(Path('book').read_text()))
effort=os.getenv('PP_EFFORT', 'high')
if effort not in ('low', 'high', 'max'):
    raise ValueError('invalid PP_EFFORT')
metadata = dict(effort=effort, arm=os.getenv('PP_ARM'), elf=hashlib.sha256(Path(binary).read_bytes()).hexdigest(),
                model_sha256=os.getenv('STRATA_MODEL_SHA256'), harness='ppbench/2', **identity())
def say(**kw): print(json.dumps(dict(ctx=CTX, **metadata, **kw), separators=(',', ':')), flush=True)
t0 = time.perf_counter()
CTX = int(os.environ.get('PP_CTX', '350000'))
with contextlib.closing(Engine(binary, model, CTX, **options)) as e:
    metadata['engine'] = negotiated(e, **options)
    say(load_s=round(time.perf_counter() - t0, 2))
    for n in sizes:
        prompt = render(tok, {'reasoning_effort': effort, 'messages': [{'role': 'user', 'content': 'Read this excerpt:\n\n'}]}, CTX)
        ids = prompt[:-1] + book[:n - len(prompt)]
        ids = ids[:n - 1] + [prompt[-1]]
        assert len(ids) == n
        for r in range(reps):
            assert e._round_trip(b'R\n', 30) == 'OK\n'
            t = time.perf_counter(); assert e.prefill(ids, lambda: None) == 0; dt = time.perf_counter() - t
            errf.flush()
            extra = {}
            if os.environ.get('NEMO_STATE_TEST') == '1':
                extra['D'] = e._round_trip(b'D\n', 120).strip()
                if os.environ.get('NEMO_MTP'): extra['J'] = e._round_trip(b'J\n', 120).strip()
            say(n=n, rep=r, seconds=round(dt, 4), pp=round(n / dt, 2), **extra)
