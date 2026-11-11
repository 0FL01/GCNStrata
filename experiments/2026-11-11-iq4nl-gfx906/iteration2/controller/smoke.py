import json, os, queue, subprocess, sys, threading, time
from pathlib import Path
import labctl as L
setup = L.load_setup()
orig = L.inspect_production()
assert orig['State']['Running'] is False, 'production must be stopped'
cfg = json.loads(Path(setup['config_path']).read_text())
ids = json.loads(Path(setup['fixture']['path']).read_text())[:64]
env = L.arm_env(setup, orig, cfg, 16)
args = L.arm_args(setup, cfg)
name = 'strata-lab-iq4nl-iter2-smoke'
assert L.docker('inspect', name, check=False).returncode != 0
out = L.ROOT / 'evidence'
out.mkdir(parents=True, exist_ok=True)
tokens = []; ready = False; done = None; info = {}
with (out / 'smoke-B16.stdout').open('wb') as raw, (out / 'smoke-B16.stderr').open('wb') as err:
    p = subprocess.Popen(L.container_command(name, setup, '/lab/strata', env, args),
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                         env={**os.environ, **env}, bufsize=0)
    q = queue.Queue()
    def pump():
        for b in p.stdout:
            raw.write(b); raw.flush(); q.put(b.decode('utf-8', 'replace'))
        q.put(None)
    threading.Thread(target=pump, daemon=True).start()
    end = time.monotonic() + 600
    while time.monotonic() < end and done is None:
        try: line = q.get(timeout=1)
        except queue.Empty: continue
        if line is None: break
        if line.startswith('INFO '): info.update(kv.split('=', 1) for kv in line.split()[1:] if '=' in kv)
        elif line.startswith('READY '):
            ready = True
            p.stdin.write(('GEN 8 temperature=1 top_p=0.95 top_k=20 seed=12345 ' + ','.join(map(str, ids)) + chr(10)).encode()); p.stdin.flush()
        elif line.startswith('T '): tokens.append(int(line[2:]))
        elif line.startswith('DONE '): done = line.strip()
        elif line.startswith(('ERR', 'FATAL')): print('ENGINE ERROR', line[:300])
    try:
        p.stdin.write(b'QUIT' + bytes([10])); p.stdin.flush(); p.stdin.close()
    except Exception: pass
    rc = p.wait(timeout=120)
    cleanup = L.cleanup_container(name, p)
result = {'ready': ready, 'tokens': len(tokens), 'done': done, 'exit': rc, 'cleanup': cleanup,
          'kv': info.get('kv'), 'context': info.get('context')}
(out / 'smoke-B16.json').write_text(json.dumps(result, indent=2) + chr(10))
print(json.dumps(result, indent=2))
sys.exit(0 if ready and done and rc == 0 and cleanup['cleanup_ok'] else 1)
