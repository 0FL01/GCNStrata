#!/usr/bin/env python3
"""Bounded exact-prefix check: P (deployed, mode16) vs C (iter4 build, mode17)."""
import json, os, queue, subprocess, sys, threading, time
from pathlib import Path
import labctl as L

N = 200
LABELS = {'P': ('/qualified-strata', 16), 'C': ('/lab/strata', 17)}
KNOWN_P = Path('/home/radneon/strata-rd/iq4nl-20261111-iter3/evidence/prefix-P.json')

setup = L.load_setup()
orig = L.inspect_production()
L.require(orig['State']['Running'] is False, 'production must be stopped')
L.require(orig['Id'] == setup['production_container_id'], 'production identity changed')
L.require(L.digest(setup['config_path']) == setup['config_sha256'], 'config changed')
L.require(L.digest(setup['binary_path']) == setup['binary_sha256'], 'P binary changed')
cfg = json.loads(Path(setup['config_path']).read_text())
ids = json.loads(Path(setup['fixture']['path']).read_text())[:L.N_PROMPT]
L.require(len(ids) == L.N_PROMPT, 'fixture too short')
out = L.ROOT / 'evidence'
out.mkdir(parents=True, exist_ok=True)

def run(label, exe, mode):
    tag = 'prefix-final-' + label
    name = 'strata-lab-iq4nl-i4-' + tag
    L.require(L.docker('inspect', name, check=False).returncode != 0, 'container exists: ' + name)
    env = L.arm_env(setup, orig, cfg, mode)
    args = L.arm_args(setup, cfg)
    tokens, stamps, info = [], [], {}
    ready = done = None
    started = time.monotonic()
    with (out / (tag + '.stdout')).open('wb') as raw, (out / (tag + '.stderr')).open('wb') as err:
        p = subprocess.Popen(L.container_command(name, setup, exe, env, args),
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                             env={**os.environ, **env}, bufsize=0)
        q = queue.Queue()
        def pump():
            for b in p.stdout:
                raw.write(b); raw.flush(); q.put(b.decode('utf-8', 'replace'))
            q.put(None)
        threading.Thread(target=pump, daemon=True).start()
        end = time.monotonic() + 900
        while time.monotonic() < end and done is None:
            try: line = q.get(timeout=1)
            except queue.Empty: continue
            if line is None: break
            if line.startswith('INFO '):
                info.update(kv.split('=', 1) for kv in line.split()[1:] if '=' in kv)
            elif line.startswith('READY '):
                ready = line.strip()
                req = 'GEN %d temperature=1 top_p=0.95 top_k=20 seed=12345 %s' % (N, ','.join(map(str, ids))) + chr(10)
                p.stdin.write(req.encode()); p.stdin.flush()
            elif line.startswith('T '):
                tokens.append(int(line[2:])); stamps.append(time.monotonic_ns())
            elif line.startswith('DONE '):
                done = line.strip()
            elif line.startswith(('ERR', 'FATAL')):
                print('ENGINE', label, line[:300])
        try:
            p.stdin.write(b'QUIT' + bytes([10])); p.stdin.flush(); p.stdin.close()
        except Exception:
            pass
        try:
            rc = p.wait(timeout=120)
        except subprocess.TimeoutExpired:
            p.kill(); rc = p.wait()
        cleanup = L.cleanup_container(name, p)
    metrics = None
    if done:
        metrics = L.parse_done(done, tokens, len(ids), N)
        metrics['prefix_token_count'] = len(tokens)
        metrics['elapsed_s'] = time.monotonic() - started
    result = {'label': label, 'exe': exe, 'mode': mode, 'ready': ready, 'done': done,
              'tokens': tokens, 'metrics': metrics, 'exit': rc, 'cleanup': cleanup,
              'kv': info.get('kv'), 'context': info.get('context')}
    (out / (tag + '.json')).write_text(json.dumps(result, indent=2) + chr(10))
    L.require(result['ready'] and result['done'] and rc == 0 and cleanup['cleanup_ok'],
              'arm failed: ' + label)
    return result

p = run('P', *LABELS['P'])
c = run('C', *LABELS['C'])
n = min(len(p['tokens']), len(c['tokens']))
first = next((i for i in range(n) if p['tokens'][i] != c['tokens'][i]), None)
known = json.loads(KNOWN_P.read_text())['tokens']
kn = min(len(known), len(p['tokens']))
known_first = next((i for i in range(kn) if known[i] != p['tokens'][i]), None)
cmp = {'p_tokens': len(p['tokens']), 'c_tokens': len(c['tokens']), 'compared': n,
       'first_mismatch_index': first,
       'mismatch_count': sum(1 for i in range(n) if p['tokens'][i] != c['tokens'][i]),
       'p_first_mismatch_token': p['tokens'][first] if first is not None else None,
       'c_first_mismatch_token': c['tokens'][first] if first is not None else None,
       'exact_prefix_match': first is None and len(p['tokens']) == len(c['tokens']),
       'known_p_prefix_len': len(known), 'known_p_first_mismatch_index': known_first,
       'p_matches_known_p': known_first is None and len(p['tokens']) == len(known),
       'p_pp_tok_s': p['metrics']['pp_tok_s'] if p['metrics'] else None,
       'c_pp_tok_s': c['metrics']['pp_tok_s'] if c['metrics'] else None,
       'p_tg_tok_s': p['metrics']['tg_tok_s'] if p['metrics'] else None,
       'c_tg_tok_s': c['metrics']['tg_tok_s'] if c['metrics'] else None}
(out / 'prefix-final-comparison.json').write_text(json.dumps(cmp, indent=2) + chr(10))
print(json.dumps(cmp, indent=2))
sys.exit(0 if cmp['exact_prefix_match'] and cmp['p_matches_known_p'] else 1)
