#!/usr/bin/env python3
"""Capture actual Qwen4 dense inputs under an already admitted outer GPU lease.

Two fresh native processes retain the R1 cache0/CLI-pipe512 profile. Capture
synchronizes and writes files: no timing here is clean performance evidence.
All output, including identities and activation hashes, is PRIVATE evidence.
"""
import argparse
import array
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import sys
import uuid


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('dense_capture_profile', Path(__file__).with_name('profile_native.py'))
profile = importlib.util.module_from_spec(spec)
spec.loader.exec_module(profile)
q = profile.q
CASES = ((32768, 2560), (65536, 4096))
CAPTURE_MOUNT = '/dense-capture'
CAPTURE_KEYS = ('STRATA_Q4_DENSE_CAPTURE_DIR', 'STRATA_Q4_DENSE_CAPTURE_T')
CAPTURE_LINE = re.compile(r'^DENSE_CAPTURE device=(\d+) layer=(\d+) role=(mixed|out) type=(f16|bf16) '
                          r'pos=(\d+) T=(\d+) K=(\d+) bytes=(\d+) file=(\S+)$')
OBSERVER = re.compile(r'PROFILE|TIMING|TRACE|DUMP|CAPTURE|REPORT|STATE_HASH|SNAPSHOT_VERIFY|MEMORY_DEBUG|DEBUG')


def expected_files(t):
    q.need(t in (2560, 4096), 'Unsupported capture chunk')
    result = {}
    for layer in (0, 3):
        for role, dtype, k in (('mixed', 'f16', 2048), ('mixed', 'bf16', 2048), ('out', 'f16', 4096)):
            name = f'dense_l{layer}_{role}_t{t}_k{k}.{dtype}'
            result[name] = {'device': 0, 'layer': layer, 'role': role, 'type': dtype,
                            'pos': 0, 'T': t, 'K': k, 'bytes': t * k * 2}
    return result


def check_payload(path, size, dtype):
    """Scan little-endian half words directly; neither rounding nor conversion."""
    q.need(dtype in ('f16', 'bf16') and size > 0 and size % 2 == 0, 'Invalid half payload contract')
    mask = 0x7c00 if dtype == 'f16' else 0x7f80
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(path, flags), 'rb') as stream:
        before = os.fstat(stream.fileno())
        q.need(stat.S_ISREG(before.st_mode) and before.st_nlink == 1 and before.st_size == size,
               'Capture must be one regular file of exact size: ' + Path(path).name)
        hashed, count = hashlib.sha256(), 0
        while True:
            data = stream.read(1 << 20)
            if not data:
                break
            count += len(data)
            q.need(count <= size and len(data) % 2 == 0, 'Capture payload changed or ended inside a half word')
            hashed.update(data)
            words = array.array('H')
            words.frombytes(data)
            if sys.byteorder != 'little':
                words.byteswap()
            q.need(not any((word & mask) == mask for word in words), 'Nonfinite ' + dtype + ' capture: ' + Path(path).name)
        after = os.fstat(stream.fileno())
        signature = lambda s: (s.st_dev, s.st_ino, s.st_mode, s.st_nlink, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
        q.need(count == size and signature(before) == signature(after), 'Capture changed while being validated')
    return {'sha256': hashed.hexdigest(), 'finite_words': size // 2}


def capture_lines(log, t):
    expected, seen = expected_files(t), {}
    q.need(log.stat().st_size <= 16 << 20, 'Native capture log exceeds the evidence bound')
    with log.open() as stream:
        for line in stream:
            if 'DENSE_CAPTURE' not in line:
                continue
            match = CAPTURE_LINE.fullmatch(line.rstrip('\r\n'))
            q.need(match is not None, 'Malformed DENSE_CAPTURE evidence')
            device, layer, role, dtype, pos, actual_t, k, size, path = match.groups()
            name = Path(path).name
            q.need(name in expected and path == CAPTURE_MOUNT + '/' + name and name not in seen,
                   'Unexpected or duplicate DENSE_CAPTURE file')
            row = dict(device=int(device), layer=int(layer), role=role, type=dtype,
                       pos=int(pos), T=int(actual_t), K=int(k), bytes=int(size))
            q.need(row == expected[name], 'DENSE_CAPTURE metadata differs from admitted shape: ' + name)
            seen[name] = row
    q.need(set(seen) == set(expected), 'Exactly six expected DENSE_CAPTURE lines are required')
    return seen


def validate_captures(directory, log, t):
    expected = capture_lines(log, t)
    q.need(set(os.listdir(directory)) == set(expected), 'Capture directory must contain exactly the six expected files')
    rows = []
    for name, shape in sorted(expected.items()):
        rows.append({'file': name, **shape, **check_payload(directory / name, shape['bytes'], shape['type'])})
    q.need(set(os.listdir(directory)) == set(expected), 'Capture directory changed during validation')
    return rows


def one_arg(args, key, expected):
    q.need(args.count(key) == 1 and args.index(key) + 1 < len(args), 'One explicit argument required: ' + key)
    actual = args[args.index(key) + 1]
    q.need(actual == expected, 'R1 argument changed: ' + key)


def capture_profile(cfg, t):
    args = cfg['args']
    q.need(isinstance(args, list) and all(isinstance(x, str) for x in args), 'Expected resolved native argument strings')
    for key, value in {'--prompt-cache': '0', '--prefill-pipe': '512', '--max-context': '350000',
                       '--kv': 'int8', '--prefill': '4096', '--spec': '4', '--adapt-every': '0',
                       '--pipeline-windows': '0'}.items():
        one_arg(args, key, value)
    env = cfg['env']
    extra_observers = {'ROCBLAS_LAYER', 'TENSILE_DB', 'HIP_LAUNCH_BLOCKING', 'AMD_SERIALIZE_KERNEL', 'AMD_SERIALIZE_COPY'}
    q.need(not (set(env) & (q.DIAGNOSTICS | extra_observers)) and
           not any(key.startswith('STRATA_') and OBSERVER.search(key) for key in env),
           'Base profile contains an observer; only this capture may be added')
    q.need(env.get('STRATA_HIP_PROMPT_F16', '0') in ('0', '', 0), 'Global prompt F16 is outside capture scope')
    env, resolved, state = profile.resolve_arm(cfg, {'state': False, 'env': {
        CAPTURE_KEYS[0]: CAPTURE_MOUNT, CAPTURE_KEYS[1]: str(t)}})
    q.need(not state and resolved == args, 'Capture altered the production native arguments')
    return env, resolved


def references(fixture, rows):
    q.need(isinstance(rows, list) and all(isinstance(row, dict) for row in rows), 'Expected reference request list')
    by_case = {row['case']: row for row in rows}
    q.need(len(by_case) == len(rows), 'Duplicate reference cases')
    selected = {}
    for n, _ in CASES:
        item = fixture[str(n)]
        q.need(len(item['ids']) == n and q.ids_sha(item['ids']) == item['sha256'], 'Frozen token IDs changed')
        case = 'cold/' + str(n)
        q.need(case in by_case, 'Reference lacks ' + case)
        ref = by_case[case]
        q.need(ref['input_sha256'] == item['sha256'] and ref['n'] == ref['prompt'] == ref['read_n'] == n and
               ref['cap'] == 32 and ref['reused'] == 0, 'Reference is not the matched cache0/cap32 cold request')
        q.need(ref['finish'] in ('length', 'stop') and ref['generated'] == len(ref['tokens']) and
               ref['output_sha256'] == q.ids_sha(ref['tokens']) and 0 <= ref['accept'] <= ref['offered'] and
               not ref['states'] and int(ref['tail'].get('experts_streamed', -1)) == 0,
               'Reference trajectory/residency/observer contract is incomplete')
        selected[case] = ref
    return selected


def mount_path(value):
    path = Path(value).resolve()
    q.need(path.is_dir() and not any(c in str(path) for c in ':,\r\n\x00'), 'Explicit safe model directory required')
    q.need(path not in (Path('/'), Path('/proc'), Path('/sys'), Path('/dev'), Path('/run')),
           'A system root is not a model directory')
    return path


def command(binary, models, directory, name, owner, env, args):
    cmd = ['docker', 'run', '--rm', '--init', '-i', '--name', name,
           '--label', 'qwen4.prefill.frontier=owned', '--label', 'qwen4.qualification.owner=' + owner,
           '--pull', 'never', '--network', 'none', '--device=/dev/kfd', '--device=/dev/dri',
           '--group-add=video', '--ipc=host', '--ulimit', 'memlock=-1:-1',
           '-v', str(binary) + ':/qualified-strata:ro', '-v', str(directory) + ':' + CAPTURE_MOUNT + ':rw']
    for path in models:
        cmd += ['-v', str(path) + ':' + str(path) + ':ro']
    for key, value in sorted(env.items()):
        q.need(re.fullmatch('[A-Za-z_][A-Za-z0-9_]*', key) and '\x00' not in str(value), 'Invalid environment entry')
        cmd += ['-e', key + '=' + str(value)]
    return cmd + ['--entrypoint', '/qualified-strata', q.IMAGE, '--serve', *args]


def inspect_container(name):
    result = subprocess.run(['docker', 'inspect', '--type', 'container', name], capture_output=True, text=True, timeout=15)
    if result.returncode == 0:
        rows = json.loads(result.stdout)
        q.need(len(rows) == 1, 'Ambiguous container inspection')
        return rows[0]
    absent = {prefix + kind + ': ' + name.lower() for prefix in ('error: ', 'error response from daemon: ')
              for kind in ('no such object', 'no such container')}
    q.need(result.returncode == 1 and result.stdout.strip() == '[]' and result.stderr.strip().lower() in absent,
           'Container inspection failed; absence is not established')
    return None


def cleanup_owned(name, owner):
    state = inspect_container(name)
    if state is not None:
        q.need(state.get('Config', {}).get('Labels', {}).get('qwen4.qualification.owner') == owner,
               'Refusing cleanup of a foreign container')
        result = subprocess.run(['docker', 'rm', '-f', state['Id']], capture_output=True, text=True, timeout=30)
        q.need(result.returncode == 0, 'Owned capture container removal failed')
    q.need(inspect_container(name) is None, 'Capture container remains; outer lease must retain recovery ownership')


def run(a):
    for value, width in ((a.source_commit, 40), (a.elf_sha256, 64), (a.config_sha256, 64), (a.reference_sha256, 64)):
        q.need(re.fullmatch('[0-9a-f]{' + str(width) + '}', value), 'Full lowercase hexadecimal identity required')
    name = os.environ.get('QWEN4_LAB_NAME', '')
    q.need(re.fullmatch('qwen4-prefill-frontier-[0-9]+', name), 'Admitted outer lease must supply QWEN4_LAB_NAME')
    binary, out = Path(a.binary).resolve(), Path(a.out).resolve()
    q.need(not out.exists() and not any(c in str(out) + str(binary) for c in ':,\r\n\x00'), 'Fresh safe output/binary paths required')
    paths = {key: Path(getattr(a, key)).resolve() for key in ('config', 'fixtures', 'reference')}
    for path in paths.values():
        q.need(path.is_file() and path.stat().st_size <= 64 << 20, 'Input metadata file exceeds the bound')
    bindings = {'binary': a.elf_sha256, 'config': a.config_sha256, 'reference': a.reference_sha256,
                'fixtures': q.sha(paths['fixtures'])}
    checked_paths = {'binary': binary, **paths}
    def unchanged():
        for key, path in checked_paths.items():
            q.need(q.sha(path) == bindings[key], 'Bound capture input changed: ' + key)
    unchanged()
    cfg = json.loads(paths['config'].read_text())
    fixture = json.loads(paths['fixtures'].read_text())
    reference = references(fixture, json.loads(paths['reference'].read_text()))
    resolved = {t: capture_profile(cfg, t) for _, t in CASES}
    models = [mount_path(value) for value in a.mount]
    q.need(len(models) == len(set(models)), 'Duplicate model mount')
    q.need(not any(out == path or path in out.parents or out in path.parents for path in models),
           'Capture output must be separate from every read-only model directory')
    q.need(inspect_container(name) is None, 'Outer lease container name is occupied')
    out.mkdir(mode=0o700)
    a._created_out = out
    identity = {'schema': 1, 'scope': 'DIAGNOSTIC capture; synchronizing copies and file writes; no clean timing claim',
                'source_commit': a.source_commit, 'elf_sha256': a.elf_sha256, 'config_sha256': a.config_sha256,
                'reference_sha256': a.reference_sha256, 'fixtures_sha256': bindings['fixtures'],
                'reference_path': str(paths['reference']), 'driver_sha256': q.sha(__file__),
                'native_driver_sha256': q.sha(q.__file__), 'profile_driver_sha256': q.sha(profile.__file__),
                'image': q.IMAGE, 'outer_lease_name': name, 'per_request_pipe': None, 'cap': 32, 'checkpoint': 0,
                'cases': [{'n': n, 'T': t} for n, t in CASES]}
    q.dump(out / 'identity.private.json', identity)
    summary = {'status': 'RUNNING', 'identity': identity, 'captures': []}
    q.dump(out / 'summary.private.json', summary)
    for n, t in CASES:
        unchanged()
        case, owner = 'cold/' + str(n), uuid.uuid4().hex
        case_dir = out / str(n)
        case_dir.mkdir()
        directory = case_dir / 'activations'
        directory.mkdir()
        env, args = resolved[t]
        cmd = command(binary, models, directory, name, owner, env, args)
        q.dump(case_dir / 'resolved.private.json', {'cmd': cmd, 'env': env, 'args': args, 'owner': owner,
               'source_commit': a.source_commit, 'elf_sha256': a.elf_sha256, 'state_mode': False,
               'input_sha256': fixture[str(n)]['sha256'], 'n': n, 'T': t, 'fresh_native_process': True})
        log = case_dir / 'native.private.log'
        native, ok = None, False
        try:
            native = q.Native(cmd, name, owner, log, 900)
            native.ready(300)
            q.need(float(native.info.get('prefill_pipe', -1)) == 512, 'Resolved startup pipe changed')
            q.dump(case_dir / 'info.private.json', native.info)
            row = native.request(fixture[str(n)]['ids'], 32, 0, None, case, False, 360)
            q.dump(case_dir / 'request.private.json', row)
            q.need(row['reused'] == 0 and row['generated'] == reference[case]['generated'], 'Cold/generation accounting changed')
            comparison = profile.trajectory_compare(reference[case], row)
            ok = True
        finally:
            try:
                if native is not None:
                    native.close(ok)
            finally:
                cleanup_owned(name, owner)
        # Native.close checks a running child's exit; also reject a child that
        # already failed after DONE/summary but before close was called.
        q.need(native.p.returncode == 0, 'Capture native process exited nonzero')
        files = validate_captures(directory, log, t)
        result = {'case': case, 'T': t, 'input_sha256': row['input_sha256'], 'output_sha256': row['output_sha256'],
                  'comparison': comparison, 'files': files, 'native_log_sha256': q.sha(log),
                  'owned_container_absent': True, 'fresh_native_process': True, 'native_exit_code': native.p.returncode}
        q.dump(case_dir / 'capture.private.json', result)
        summary['captures'].append(result)
        q.dump(out / 'summary.private.json', summary)
        unchanged()
        print(json.dumps({'case': case, 'T': t, 'files': len(files), 'trajectory_exact': True, 'scope': 'DIAGNOSTIC'}), flush=True)
    summary['status'] = 'PASS'
    q.dump(out / 'summary.private.json', summary)
    print('DENSE_CAPTURE_DIAGNOSTIC_PASS', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('binary', 'elf-sha256', 'source-commit', 'config', 'config-sha256', 'fixtures',
                'reference', 'reference-sha256', 'out'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--mount', action='append', required=True)
    args = parser.parse_args()
    os.umask(0o077)
    def interrupted(signum, _frame):
        raise KeyboardInterrupt('signal ' + str(signum))
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, interrupted)
    try:
        run(args)
        return 0
    except BaseException as exc:
        out = getattr(args, '_created_out', None)
        if out is not None:
            q.dump(out / 'failure.private.json', {'status': 'FAIL', 'error': type(exc).__name__, 'detail': str(exc)[:1200]})
            summary = out / 'summary.private.json'
            if summary.exists():
                value = json.loads(summary.read_text())
                value.update(status='FAIL', error=type(exc).__name__)
                q.dump(summary, value)
        print(json.dumps({'status': 'FAIL', 'error': type(exc).__name__, 'scope': 'DIAGNOSTIC'}), flush=True)
        return 130 if isinstance(exc, KeyboardInterrupt) else 1


if __name__ == '__main__':
    sys.exit(main())
