"""One cold lab session. Supply real Tekken IDs, whitespace-delimited."""
import os
from pathlib import Path
import subprocess
import sys

if len(sys.argv) != 6:
    sys.exit('capture.py LAB_ELF MODEL.gguf IDS.txt NEW_DIR 2047|4095')
_, elf, model, source, directory, start = sys.argv
start = int(start)
if start not in (2047, 4095):
    sys.exit('choose 2047 or 4095')
ids = list(map(int, Path(source).read_text().split()[:start]))
if len(ids) != start or not all(0 <= i < 262144 for i in ids):
    sys.exit('need at least the requested prefix length in valid token IDs')
out = Path(directory).resolve()
out.mkdir(mode=0o700)
env = dict(os.environ, NEMO_DS36=str(out))
env.pop('NEMO_MTP', None)
env.pop('NEMO_TRACE', None)
with subprocess.Popen([elf, model, '8192'], env=env, text=True,
                      stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
    def request(cmd=None):
        if cmd:
            print(cmd, file=p.stdin, flush=True)
        line = p.stdout.readline().strip()
        if not line or line.startswith('ERR'):
            raise RuntimeError(line or 'unexpected EOF')
        return line

    if request() != 'READY':
        raise RuntimeError('no READY')
    reply = request('P ' + ' '.join(map(str, ids)))
    while reply.startswith('MORE '):
        reply = request('C')
    if reply != 'OK 0':
        raise RuntimeError(reply)
    for pos in range(start, 2050 if start == 2047 else 4097):
        reply = request('S 0 1 0 42')
        if not reply.startswith('T ') or not (out / f'p{pos}.ds36').is_file():
            raise RuntimeError(f'missing capture at {pos}: {reply}')
        print(pos, reply)
    print('Q', file=p.stdin, flush=True)
    if p.wait():
        raise RuntimeError('lab process failed')
