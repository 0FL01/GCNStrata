#!/usr/bin/env python3
"""Start the exact sealed 199d5e97 Spec8 profile on a fresh exclusive lease; no GEN."""
from argparse import ArgumentParser
import os
from pathlib import Path
import re
import uuid

import modality_resident_dual_witness as W


STAGE = re.compile(r'strata generate: resident dual CUDA([123]) cannot retain all 2560 slots: '
                   r'cache_bytes=(\d+) available_after_reserves=(\d+) admitted=(\d+)')
PRIMARY = re.compile(r'strata generate: resident dual CUDA0 cannot retain all 2560 slots: '
                     r'cache_bytes=(\d+) free_bytes=(\d+) existing_reserve_mib=(\d+) pairs=(\d+) requested=(-?\d+)')


def shortfall(log, returncode, eof):
    """Only an exact, measured admission refusal permits the fallback decision."""
    if not eof or returncode != 1 or any(line.startswith(('READY ', 'ERR', 'FATAL')) or
                                        'free memory:' in line for line in log.splitlines()):
        return None
    witness = W.Witness()
    refusals = []
    for line in log.splitlines():
        if line.startswith(W.PREFIX):
            witness.feed(line)
        if match := STAGE.fullmatch(line):
            dev, need, room, admitted = map(int, match.groups())
            if need == W.DUAL_BYTES[dev] and 0 < room < need and 0 <= admitted < 2560:
                refusals.append(dict(dev=dev, cache_bytes=need, available_after_reserves=room, admitted=admitted))
        elif match := PRIMARY.fullmatch(line):
            need, free, reserve, pairs, requested = map(int, match.groups())
            room = free - (reserve << 20)  # pinned PW0
            if (need == W.DUAL_BYTES[0] and reserve > W.READY_FLOOR_MIB and
                    pairs == 2560 and (requested < 0 or requested >= pairs) and 0 < room < need):
                refusals.append(dict(dev=0, cache_bytes=need, available_after_reserves=room, admitted=None))
    return refusals[0] if witness.profile and not witness.complete and len(refusals) == 1 else None


def main():
    # Install next to the pinned run_dual.py BEFORE seal_dual.py creates the plan.
    import run_dual as D

    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for field in ('plan', 'plan-sha256', 'out'):
        parser.add_argument('--'+field, required=True)
    for field in ('lease-plan', 'lease-sha256', 'binding-sha256'):
        parser.add_argument('--'+field)
    parser.add_argument('--check-only', action='store_true')
    a = parser.parse_args()
    a.mode = 'short'  # same existing exclusive-worker identity; no short result is minted
    p, ident, gate, profile, mounts, *_ = D.admit(a)
    for path in (__file__, W.__file__):
        path = str(Path(path).resolve())
        D.need(p['pins'].get(path) == D.sha(path), 'Admission probe/reader was not sealed')
    if a.check_only:
        print('CPU_DUAL_ADMISSION_PROBE_PINNED (no GPU)')
        return 0
    D.need(a.lease_plan and Path(a.out).resolve() == Path(a.lease_plan).resolve().parent/'resident-dual-admission',
           'Use a fresh dedicated output under the owned lease')
    cleanup = {}
    out = None
    report = dict(identity=ident, status='INCONCLUSIVE', inference_requests=0,
                  configured_context=350000, filled_context=0, production_qualified=False)
    try:
        with D.ownership(a, p) as (cleanup, _):
            name = os.environ.get('QWEN4_LAB_NAME', '')
            D.need(re.fullmatch(r'qwen4-prefill-frontier-[A-Za-z0-9_.-]+', name), 'Invalid owned lab name')
            fresh = Path(a.out).resolve()
            fresh.mkdir(mode=0o700)
            out = fresh
            log = out/'native.private.log'
            owner = uuid.uuid4().hex
            command = gate.command(name, owner, p['image'], profile['binary'], profile['args'], profile['env'], mounts, [])
            native = gate.q.Native(command, name, owner, log, 315)
            ready = eof = False
            try:
                native.ready(300)
                D.need(native.info.get('spec') == '8', 'Wrong verifier capacity')
                ready = True
            except RuntimeError as err:
                report['startup_error'] = str(err)
                eof = str(err) == 'native EOF before completion'
                if eof:
                    native.p.wait(timeout=10)  # pipe EOS alone does not establish process exit
            finally:
                native.close(ready)  # sends only QUIT on a successful startup
            report.update(native_raw_sha256=D.sha(log), native_exit=native.p.returncode)
            text = log.read_text()
            if ready:
                witness = W.Witness()
                for line in text.splitlines():
                    witness.feed(line)
                report['startup'] = witness.result()
                D.need(not witness.requests and not witness.transitions, 'Unexpected inference or leaf transition')
                outcome = 'ADMITTED_STARTUP_ONLY'
            else:
                report['shortfall'] = shortfall(text, native.p.returncode, eof)
                outcome = 'REJECTED_EXACT_CACHE_ROOM' if report['shortfall'] else 'INCONCLUSIVE'
        D.need(cleanup.get('kfd_after', {}).get('status') == 'OWN_DEVICES_EMPTY', 'Cleanup KFD proof missing')
        report['status'] = outcome
    finally:
        if out is not None:
            report['cleanup'] = cleanup
            D.write(out/'receipt.private.json', report)
            print(report['status'], out/'receipt.private.json')
    return {'ADMITTED_STARTUP_ONLY': 0, 'REJECTED_EXACT_CACHE_ROOM': 3, 'INCONCLUSIVE': 1}[report['status']]


if __name__ == '__main__':
    raise SystemExit(main())
