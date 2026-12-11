#!/usr/bin/env python3
"""Run an already-authorized candidate/harness command at T1/2/4/8.

Arguments after -- are passed directly, with literal {T} replaced by the width.
The caller supplies the qualified model/profile/harness and owns the GPU lease.
This program does not select, stop, restart, or otherwise manage production.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from capture import read_capture, route_report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--layers', default='0,3,20,23,32,39')
    p.add_argument('--windows', type=int, default=16)
    p.add_argument('--skip', type=int, default=8)
    p.add_argument('--every', type=int, default=1)
    p.add_argument('--timeout', type=int, default=1800)
    p.add_argument('command', nargs=argparse.REMAINDER)
    args = p.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command or not any('{T}' in x for x in command):
        p.error('supply the explicit candidate/harness command with a literal {T} width argument')
    if not 1 <= args.windows <= 256 or not 0 <= args.skip <= 1000000 or args.every < 1:
        p.error('invalid bounded capture limits')
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for t in (1, 2, 4, 8):
        d = args.out / f't{t}'; d.mkdir()
        argv = [x.replace('{T}', str(t)) for x in command]
        env = {**os.environ, 'STRATA_Q4_VERIFY_CAPTURE_DIR': str(d.resolve()),
               'STRATA_Q4_VERIFY_CAPTURE_T': str(t), 'STRATA_Q4_VERIFY_CAPTURE_LAYERS': args.layers,
               'STRATA_Q4_VERIFY_CAPTURE_WINDOWS': str(args.windows),
               'STRATA_Q4_VERIFY_CAPTURE_SKIP': str(args.skip),
               'STRATA_Q4_VERIFY_CAPTURE_EVERY': str(args.every)}
        start = time.monotonic()
        with (d/'stdout.log').open('wb') as stdout, (d/'stderr.log').open('wb') as stderr:
            try:
                result = subprocess.run(argv, env=env, stdout=stdout, stderr=stderr, timeout=args.timeout)
                code = result.returncode
            except subprocess.TimeoutExpired:
                code = 'TIMEOUT'
        captures = [read_capture(x) for x in sorted(d.glob('moe-*.bin'))]
        row = {'T': t, 'argv': argv, 'returncode': code, 'wall_s': time.monotonic()-start,
               'frames': len(captures), 'status': 'PASS' if code == 0 and captures else 'FAIL'}
        (d/'routing.json').write_text(json.dumps(route_report(captures), indent=2, sort_keys=True)+'\n')
        rows.append(row)
        (args.out/'matrix.json').write_text(json.dumps({'scope': 'Diagnostic captures; no clean speed claims',
                                                       'rows': rows}, indent=2, sort_keys=True)+'\n')
        print(json.dumps(row), flush=True)
        if row['status'] != 'PASS':
            raise SystemExit(1)


if __name__ == '__main__': main()
