#!/usr/bin/env python3
"""Actual K-quant component under an already admitted exclusive research lease.

This wrapper neither changes the service nor acquires a GPU lease. It reuses
the installed EP lease/target admission, masks one physical device, pins the
host loader closure, and only terminates its own direct process group.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import time

from campaign_resources import campaign_kfd


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def numbers(value, allowed):
    values = [int(x) for x in value.split(',')]
    need(values and len(set(values)) == len(values) and set(values) <= set(allowed),
         'Unsupported or duplicate fixture selection')
    return sorted(values)


def controlled_env(config, device):
    need(device in range(4), 'Physical device must be 0..3')
    source = config['env']
    need(all(k.startswith('STRATA_') or k in ('DO_NOT_TRACK', 'HF_HUB_DISABLE_TELEMETRY')
             for k in source), 'Unexpected config environment provider/control')
    overrides = ('STRATA_EXPERT_V2', 'STRATA_EXPERT_V2K', 'STRATA_GROUPED_V1', 'STRATA_EXP_MODE',
                 'STRATA_EXPDEC', 'STRATA_HIP_SWIGLU_FUSED', 'STRATA_OLD_KERNELS', 'STRATA_NO_SUB16_GU', 'STRATA_TSUM')
    need(not any(k in source for k in overrides), 'Reference expert kernel override')
    observer = re.compile(r'PROFILE|TIMING|TRACE|DUMP|CAPTURE|REPORT|DIRECT_LOG|STATE_HASH|SNAPSHOT_VERIFY|MEMORY_DEBUG|DEBUG')
    need(not any(observer.search(k) for k in source if k.startswith('STRATA_') and k != 'STRATA_DFLASH2_QWEN_PROFILE'),
         'Diagnostic observer in component configuration')
    env = {'PATH': '/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin',
           'LANG': 'C', 'LC_ALL': 'C', **source}
    env.update(ROCR_VISIBLE_DEVICES=str(device), HIP_VISIBLE_DEVICES='0')
    return env


def loader_paths(binary, env):
    result = subprocess.run(['ldd', str(binary)], env=env, capture_output=True, text=True, timeout=20)
    need(result.returncode == 0 and not result.stderr and 'not found' not in result.stdout,
         'Host loader dependency resolution failed')
    paths = {}
    for line in result.stdout.splitlines():
        line = line.strip()
        if line.startswith('linux-vdso.so.'):
            continue
        match = re.fullmatch(r'([^ ]+) => (/[^ ]+) \(0x[0-9a-f]+\)', line)
        if match:
            name, path = match.groups()
        else:
            match = re.fullmatch(r'(/[^ ]+) \(0x[0-9a-f]+\)', line)
            need(match is not None, 'Unknown host loader record: ' + line)
            path = match.group(1)
            name = Path(path).name
        need(name not in paths, 'Duplicate host provider')
        paths[name] = {'path': path, 'resolved_path': str(Path(path).resolve(strict=True))}
    need(any('amdhip64' in x for x in paths) and any('hsa-runtime64' in x for x in paths) and
         any('amd_comgr' in x for x in paths) and 'libc.so.6' in paths, 'Required host providers absent')
    return paths


def validate_closure(records, coordinates):
    closures = [x for x in records if x.get('status') == 'PASS_KQUANT_COMPONENT']
    need(len(closures) == 1, 'One successful native component closure required')
    closure = closures[0]
    need(closure['cases'] == len(coordinates) and closure['skipped_unsupported'] == 0 and
         closure['variants'] == 6 and closure['checked_bytes'] > 0, 'Native case coverage differs')
    cases = [(x['layer'], x['T']) for x in records if x.get('kind') == 'case_pass']
    need(len(cases) == len(coordinates) and set(cases) == set(coordinates), 'Missing/duplicate actual cases')
    expected = {(layer, width, rows, lds, phase) for layer, width in coordinates
                for rows in (1, 2, 4) for lds in (False, True) for phase in (0, 1, 2)}
    timings = [x for x in records if x.get('kind') == 'timing']
    actual = [(x['layer'], x['T'], x['rows'], x['lds'], x['phase']) for x in timings]
    need(len(actual) == len(expected) and set(actual) == expected, 'Incomplete ABBA variant/phase matrix')
    need(all(len(x['abba_ms']) == 4 and all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0
                                         for v in x['abba_ms']) for x in timings), 'Nonpositive/nonfinite timing')
    parity = [x for x in records if x.get('kind') == 'parity']
    need(len(parity) == len(coordinates) and all(x['different_words'] == x['nonfinite'] == 0 for x in parity),
         'Original runtime versus captured output gate incomplete')
    return closure, timings


def stop_owned(process):
    """The live Popen child is unreaped, so its PID/group cannot be reused."""
    if process is None or process.poll() is not None:
        return
    need(os.getpgid(process.pid) == process.pid, 'Owned child process group changed')
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--lease-plan', type=Path, required=True)
    parser.add_argument('--lease-plan-sha256', required=True)
    parser.add_argument('--target-pin', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--layers', default='10,20,32')
    parser.add_argument('--widths', default='1,2,4,8')
    parser.add_argument('--iterations', type=int, default=20)
    parser.add_argument('--timeout', type=int, default=240)
    parser.add_argument('--admit-only', action='store_true')
    args = parser.parse_args()
    os.umask(0o077)
    packet = Path(__file__).resolve().parent
    need(sha(packet/'gate.private.json') == args.manifest_sha256, 'Gate manifest hash differs')
    manifest = load(packet/'gate.private.json')
    need(manifest['schema'] == 'qwen4.kquant-component.gate.v1', 'Gate schema differs')
    for name, digest in manifest['files'].items():
        path = Path(name)
        need(not path.is_absolute() and '..' not in path.parts and sha(packet/path) == digest, 'Gate source changed')
    from run_ep_window import locks, path_arg, read_target_pin, require_kfd_empty, wait_kfd_empty
    name, held, binding_sha = locks(args.lease_plan, args.lease_plan_sha256)
    need(args.lease_plan_sha256 == manifest['lease_plan_sha256'], 'Wrong declared campaign')
    need(1 <= args.iterations <= 100 and 30 <= args.timeout <= 600, 'Unbounded benchmark request')
    layers = numbers(args.layers, (10, 20, 32))
    # The native component already accepts every actual T1..8 fixture. This
    # admission only expands the measured matrix; runtime dispatch is unchanged.
    widths = numbers(args.widths, range(1, 9))
    coordinates = {(layer, width) for layer in layers for width in widths}
    out = path_arg(str(args.out)).resolve()
    root = path_arg(manifest['task_root']).resolve(strict=True)
    need(root in out.parents and not out.exists(), 'Fresh task-owned output required')
    for item in manifest['pins']:
        need(sha(path_arg(item['path'])) == item['sha256'], 'Immutable input/ELF/config differs: ' + item['path'])
    binary, target = path_arg(manifest['binary']), path_arg(manifest['target'])
    target_proof = read_target_pin(args.target_pin, target, name, args.lease_plan_sha256, binding_sha)
    need(target_proof['witness']['sha256'] == manifest['target_sha256'], 'Full target bytes differ')
    config = load(manifest['config'])
    env = controlled_env(config, args.device)
    providers = loader_paths(binary, env)
    need(set(providers) == set(manifest['providers']), 'Host loader provider set changed')
    for key, current in providers.items():
        expected = manifest['providers'][key]
        need(all(current[k] == expected[k] for k in current) and sha(current['resolved_path']) == expected['sha256'],
             'Host provider path/bytes changed: ' + key)
    fixtures = [x for x in manifest['captures'] if (x['layer'], x['T']) in coordinates]
    need(len(fixtures) == len(coordinates) and {(x['layer'], x['T']) for x in fixtures} == coordinates,
         'Pinned actual fixture selection differs')
    build = load(manifest['build_receipt'])
    need(build['status'] == 'CPU_LINK_PASS' and build['probe_commit'] == manifest['source_commit'] and
         build['elf_sha256'] == sha(binary), 'Exact component link/source proof differs')
    receipt = {'status': 'ADMITTED', 'source_commit': manifest['source_commit'], 'elf_sha256': sha(binary),
               'gate_manifest_sha256': args.manifest_sha256, 'lease_name': name, 'locks': held,
               'lease_plan_sha256': args.lease_plan_sha256, 'lease_binding_sha256': binding_sha,
               'target': target_proof, 'physical_device': args.device, 'native_logical_device': 0,
               'runtime': 'Host ELF with exact hashed loader closure; no container/runtime substitution',
               'providers': manifest['providers'], 'environment': env, 'captures': fixtures,
               'scope': 'Actual native weights/routes; eager and captured full-byte parity with matched ABBA component timing. No E2E TG, capacity or concurrent throughput claim'}
    if args.admit_only:
        print(json.dumps(receipt), flush=True)
        return
    out.mkdir(mode=0o700)
    log = out/'native.private.log'
    process = None
    error = None
    started = time.monotonic()
    def interrupted(signum, frame):
        raise InterruptedError('Owned component interrupted by signal ' + str(signum))
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupted)
    try:
        receipt['kfd_before'] = campaign_kfd([args.device]) or require_kfd_empty()
        need(locks(args.lease_plan, args.lease_plan_sha256) == (name, held, binding_sha), 'Lease changed before launch')
        read_target_pin(args.target_pin, target, name, args.lease_plan_sha256, binding_sha)
        argv = [str(binary), str(target), '0', str(args.iterations)] + [x['path'] for x in fixtures]
        receipt.update(status='RUNNING', argv=argv)
        save(out/'receipt.private.json', receipt)
        with log.open('xb') as stream:
            process = subprocess.Popen(argv, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                       pass_fds=(8, 9), start_new_session=True)
            receipt['owned_pid'] = process.pid
            save(out/'receipt.private.json', receipt)
            receipt['returncode'] = process.wait(timeout=args.timeout)
        need(receipt['returncode'] == 0, 'Native component failed')
        records = [json.loads(line) for line in log.read_text().splitlines() if line.startswith('{')]
        closure, timings = validate_closure(records, coordinates)
        receipt.update(status='ACTUAL_KQUANT_COMPONENT_PASS', closure=closure, timings=timings)
    except BaseException as exc:
        error = exc
        receipt.update(status='FAIL', error=repr(exc))
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, signal.SIG_IGN)
        try:
            stop_owned(process)
            receipt['kfd_after'] = campaign_kfd([args.device], timeout=45) or wait_kfd_empty()
            need(locks(args.lease_plan, args.lease_plan_sha256) == (name, held, binding_sha), 'Lease changed during component')
            read_target_pin(args.target_pin, target, name, args.lease_plan_sha256, binding_sha)
        except BaseException as exc:
            receipt.update(status='FAIL', cleanup_error=repr(exc))
            error = error or exc
        receipt['wall_seconds'] = time.monotonic() - started
        if log.exists():
            receipt['log_sha256'] = sha(log)
        save(out/'receipt.private.json', receipt)
    print(json.dumps({'status': receipt['status'], 'out': str(out), 'error': repr(error) if error else None}), flush=True)
    if error:
        raise error


if __name__ == '__main__':
    main()
