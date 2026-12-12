"""amude: bind the pinned lab replay command to the late-hit audit, never live."""
import fcntl
import hashlib
import json
import os
import subprocess
import sys

from drain import ARMS, ELF, HOME, RD, markers, need, pin

LAB = RD / 'pp-screen-r1'
REF = LAB / 'dual18-wide-b0'
SOURCE = '1c6896bafd2a5b52ab1250d3410048fc3a86d807'


def main(label, check):
    os.umask(0o077)
    need(__debug__ and label in ARMS, 'bad label')
    pin(HOME / 'build/strata', ELF)
    pack = pin(REF / 'run/private/replay.json', '1369b3594fc2c059cefeeaef6e9b64ec3f8ca754ecd1d38edeb8dcd907249c66')
    expected = json.loads(pack.read_bytes())['rows']
    cfg_sha, model_sha = ARMS[label]
    cfg = json.loads(pin(LAB / f'{label}.json', cfg_sha).read_bytes())
    need(cfg['env']['STRATA_SWIFT_EARLY'] == '1', 'early off')
    cfg['env']['STRATA_SWIFT_DRAIN'] = 'audit'
    data = json.dumps(cfg).encode()
    name = f'audit-{label}.json'
    # Reuse the lab's existing loopback runner, CPU input witness, unchanged
    # permanent harness and owned process cleanup. No rebinding of live tasks.
    src = pin(LAB / 'live-mix18.py', '83f0f61013da33444d83680270c3f5eccee66111453f7413803090edb9ffde90').read_text()
    for old, new in [
        ("H=R/'pp-screen-r1'", "H=R/'swift19-drain'"), ('swift18-dual/build', 'swift19-drain/build'),
        ('a961f6d61cae81741bd3c42f84f972cb820856016c939f8b994357c76463f9f4', ELF),
        ('1f16b09b783063df4371ac5233dc8ca464aabe62', SOURCE), ('mix18.json', name),
        (ARMS['mix18'][0], hashlib.sha256(data).hexdigest()), (ARMS['mix18'][1], model_sha),
        ('ref=H/sys.argv[3];assert ref.parent==H and json.loads((ref/\'identity.json\').read_bytes())==identity',
         "ref=R/'pp-screen-r1/dual18-wide-b0'"),
    ]:
        need(src.count(old) == 1, 'runner binding changed')
        src = src.replace(old, new)
    compile(src, 'wide-replay', 'exec')
    path = HOME / name
    if not path.exists():
        with path.open('xb') as f:
            f.write(data)
    need(path.read_bytes() == data, 'stale config')
    cmd = [sys.executable, '-B', '-c', src, name]
    if check:
        subprocess.run(cmd, check=True)
        return
    for fd, lock in ((9, RD/'gpu.lock'), (8, RD.parent/'gpu.lock')):
        need(os.path.samestat(os.fstat(fd), lock.stat()), 'wrong lease')
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    out = HOME / f'wide-{label}'
    need(not out.exists(), 'output exists')
    result = subprocess.run(cmd + [out.name, REF.name], pass_fds=(8, 9))
    run = json.loads((out / 'run/run.json').read_bytes())
    need((result.returncode, run['status']) in ((0, 'PASS'), (1, 'MISMATCH')), 'replay failure')
    for row, gold in zip(run['rows'], expected, strict=True):
        need(row['application_exact'] and row['usage_exact'] and row['request_sha256'] == gold['request_sha256'] and
             all(row[k] == gold['expected_observation'][k] for k in ('finish_reason', 'fresh_tokens', 'reused_tokens',
                 'output_tokens', 'engine_generated', 'output_sha256')), 'non-draft replay mismatch')
    checks = markers((out / 'server.log').read_text(), 2)
    need(len(checks) == 28 and len(expected) == 24, 'wide native coverage')
    long = [r for r in checks if r['pairs'] >= 500 and r['late_used']]
    need(len(long) >= 2 and any(r['wrapped'] for r in long), 'need late hits on long turns and KV wrap')
    (out / 'late.json').write_text(json.dumps(checks, indent=2))
    print('PASS', label, 'native', len(checks), 'long with late', len(long),
          'late', sum(r['late_used'] for r in checks), 'wrapped', sum(r['wrapped'] for r in checks))


if __name__ == '__main__':
    need(len(sys.argv) == 3 and sys.argv[2] in ('--check', 'audit'), 'drain_wide.py d16|mix18 --check|audit')
    main(sys.argv[1], sys.argv[2] == '--check')
