#!/usr/bin/env python3
"""Replay one token tape through the real host code on the symbolic runtime.
Every arm must emit the same IDs and the same dataflow hash at every position."""
import json, os, random, select, struct, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
def tape(seed, prompt, think, tail):
    r = random.Random(seed); tok = lambda: r.randrange(140000, 180000)
    # Two thoughts: below/through the 64..192 ramp, close, tools, reopen.
    return [tok() for _ in range(prompt)]+[5]+[tok() for _ in range(think)]+[6]+[tok() for _ in range(12)]+[7]+[tok() for _ in range(8)]+[5]+[tok() for _ in range(tail)]+[6]+[tok() for _ in range(6)]
class Engine:
    def __init__(self, exe, model, work, name, env):
        self.trace = f'{work}/{name}.trace'; self.err = open(f'{work}/{name}.err', 'w'); self.t0 = time.time()
        e = {k: v for k, v in os.environ.items() if not k.startswith(('NEMO_', 'MOCK_', 'GPU_'))}
        e.update(NEMO_MTP='1', NEMO_PAR_LOAD='1', NEMO_CHUNK='256', MOCK_TRACE=self.trace, **env)
        self.p = subprocess.Popen(['nice', exe, model, '1024'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, env=e, bufsize=0); self.buf = b''
    def line(self, limit=8):
        end = time.time()+limit
        while b'\n' not in self.buf:
            if not select.select([self.p.stdout], [], [], max(0, end-time.time()))[0]: self.p.kill(); raise RuntimeError('no reply (deadlock?)')
            x = os.read(self.p.stdout.fileno(), 65536)
            if not x: raise RuntimeError(f'engine exit {self.p.wait()}')
            self.buf += x
        out, self.buf = self.buf.split(b'\n', 1); return out.decode()
    def ask(self, s): self.p.stdin.write((s+'\n').encode()); return self.line()
def run(a):
    name, exe, model, work, ids, start, count, env, sharp = a; e = None
    try:
        e = Engine(exe, model, work, name, env); ready = e.line(40); load = time.time()-e.t0; skip = sum(1 for _ in open(e.trace))
        def prompt(n):
            r = e.ask('P '+' '.join(map(str, ids[:n])))
            while r.startswith('MORE'): r = e.ask('C')
            assert r.startswith('OK'), r
        got, inside = [], False
        def draw(at, n):
            nonlocal inside
            hot = None
            for i in range(at, at+n):
                inside = any(True for _ in [0] if (lambda o, c: o > c)(max((j for j in range(i) if ids[j] == 5), default=-1), max((j for j in range(i) if ids[j] in (6, 7)), default=-1)))
                if sharp and hot != inside: assert e.ask('Y 0.5' if inside else 'Y -1').startswith('OK'); hot = inside
                r = e.ask(f'S 1 1 0 {1000+i} 0'); assert r.startswith('T '), r; got.append(int(r.split()[1]))
                if got[-1] != ids[i]: raise RuntimeError(f'position {i}: {got[-1]} != {ids[i]}')
        prompt(start); draw(start, count)
        # Warm rewind to the prompt checkpoint, a longer suffix, then decode again.
        k = min(len(ids)-20, start+count-30); prompt(k); draw(k, 16)
        e.p.stdin.write(b'Q\n'); e.p.wait(20); e.err.close()
        tr = [tuple(l.split()) for l in open(e.trace)][skip:]   # target heads after READY, in order
        err = open(f'{work}/{name}.err').read()
        info = [l for l in err.splitlines() if l.startswith(('MOCK', 'mtp_verified', 'draws'))]
        return name, None, tr, f'{ready} load {load:.0f}s total {time.time()-e.t0:.0f}s '+' | '.join(info)
    except Exception as x:
        if e:
            e.p.kill(); e.err.close(); tail = open(f'{work}/{name}.err').read().strip().splitlines()[-2:]
        return name, f'{type(x).__name__}: {x} :: {tail if e else ""}', [], ''
def main():
    exe, work, cfg = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]); os.makedirs(work, exist_ok=True)
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 11
    ids = tape(seed, 150, 230, 20); json.dump(ids, open(f'{work}/ids.json', 'w')); t = f'{work}/tape{seed}.txt'; open(t, 'w').write(' '.join(map(str, ids)))
    model, vec = f'{work}/model{seed}.gguf', f'{work}/vec.f32'
    if not os.path.exists(model): subprocess.check_call([sys.executable, '-B', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model.py'), model, t])
    r = random.Random(3); open(vec, 'wb').write(struct.pack('<9216f', *[r.gauss(0, 1) for _ in range(9216)]))
    jobs = [(n, v.pop('_exe', exe), model, work, ids, 150, 240, dict(MOCK_TAPE=t, MOCK_TAPE_SEED=str(seed), NEMO_STEER=vec, NEMO_DRAFT_STATS='1', **v), v.get('NEMO_PROFILE') == 't2-think') for n, v in cfg.items()]
    with ThreadPoolExecutor(4) as ex: res = list(ex.map(run, jobs))
    ref, bad = {}, 0
    for (name, err, tr, info), v in zip(res, cfg.values()):
        key = v.get('NEMO_PROFILE', 'off')
        if err: bad += 1; print(f'FAIL {name}: {err}'); continue
        base = ref.setdefault(key, (name, tr))
        diff = next((i for i, (x, y) in enumerate(zip(tr, base[1])) if x != y), None)
        ok = diff is None and len(tr) == len(base[1]) and len(tr) > 200; bad += not ok
        print(f'{"PASS" if ok else "FAIL"} {name}: {len(tr)} target heads vs {base[0]}'+(f', first mismatch at position {tr[diff][0]}' if diff is not None else '')+f' | {info}')
    return bad
if __name__ == '__main__': sys.exit(1 if main() else 0)
