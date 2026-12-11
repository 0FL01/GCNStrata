"""CPU loader gate and owned native snapshot for trace_native.py.

No HIP/HSA Python imports, GPU enumeration or application entry in the gate.
Only --launch reaches the application, after a fresh exact-provider comparison.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

SDK = '/qsa-trace-sdk'
OUT = '/native-trace-output'
TOOL = SDK + '/lib/rocprofiler-sdk/librocprofiler-sdk-tool.so'
CORE = SDK + '/lib/librocprofiler-sdk.so'
PRELOAD = TOOL + ':' + CORE
REQUIRED = {'libamdhip64.so.7', 'libhsa-runtime64.so.1', 'libamd_comgr.so.3', 'libc.so.6'}


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 << 20), b''):
            h.update(b)
    return h.hexdigest()


def clocks():
    result = []
    for _ in range(3):
        lo = time.monotonic_ns()
        boot = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
        hi = time.monotonic_ns()
        result.append({'monotonic_before_ns': lo, 'boottime_ns': boot, 'monotonic_after_ns': hi,
                       'offset_min_ns': boot - hi, 'offset_max_ns': boot - lo})
    return result


def time_namespace():
    path = Path('/proc/self/ns/time')
    st = path.stat()
    return {'device': st.st_dev, 'inode': st.st_ino,
            'offsets': Path('/proc/self/timens_offsets').read_text()}


def profiler_paths(base):
    need(base is None or isinstance(base, str), 'Invalid base library path')
    prefix = (base + ':') if base else ''
    parent = prefix + SDK + '/lib/rocm_sysdeps/lib:/opt/rocm/lib/rocm_sysdeps/lib'
    return parent, parent + ':' + SDK + '/lib'


def sdk_check(manifest):
    root = Path(SDK)
    files, aliases = manifest['files'], manifest['aliases']
    need(0 < len(files) <= 64 and len(aliases) <= 64, 'Unexpected SDK manifest extent')
    actual = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() or p.is_symlink()}
    need(actual == set(files) | set(aliases), 'SDK closure membership changed')
    for name, value in files.items():
        path = root / name
        need(path.resolve().is_relative_to(root) and not path.is_symlink() and path.is_file(), 'SDK file escaped closure')
        need(path.stat().st_size == value['bytes'] and sha(path) == value['sha256'], 'SDK file bytes changed: ' + name)
    for name, target in aliases.items():
        path = root / name
        need(path.is_symlink() and os.readlink(path) == target and path.resolve().is_relative_to(root), 'SDK alias changed')


def checked_command(argv, env, evidence):
    r = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=30)
    evidence.append({'argv': argv, 'returncode': r.returncode, 'stdout': r.stdout, 'stderr': r.stderr})
    # Preserve the actual failing provider/version output before any admission error.
    Path(OUT, 'loader-commands.private.json').write_text(json.dumps(evidence, indent=2) + '\n')
    need(r.returncode == 0 and not r.stderr and len(r.stdout) < 1 << 20, 'Loader/readelf command failed: ' + repr(argv))
    return r.stdout


def listing(loader, env, preload, evidence, cache):
    argv = [loader] + (['--preload', PRELOAD] if preload else []) + ['--list', '/qualified-strata']
    text = checked_command(argv, env, evidence)
    objects = {}
    for raw in text.splitlines():
        line = raw.strip()
        if re.fullmatch(r'linux-vdso\.so\.1 \(0x[0-9a-fA-F]+\)', line):
            continue
        match = re.fullmatch(r'(?:\S+ => )?(/\S+) \(0x[0-9a-fA-F]+\)', line)
        need(match is not None, 'Unresolved or unrecognized loader line: ' + line)
        path = Path(match[1]).resolve(strict=True)
        need(path.is_file() and path.stat().st_size < 512 << 20, 'Unexpected loader object')
        if str(path) not in cache:
            detail = checked_command(['/usr/bin/readelf', '-d', str(path)], env, evidence)
            sonames = re.findall(r'\(SONAME\).*Library soname: \[([^\]/\r\n]+)\]', detail)
            need(len(sonames) <= 1, 'Ambiguous SONAME')
            cache[str(path)] = {'resolved': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path),
                                'soname': sonames[0] if sonames else path.name}
        value = cache[str(path)]
        need(value['soname'] not in objects, 'Duplicate resolved SONAME')
        objects[value['soname']] = value
    need(REQUIRED <= set(objects) and 0 < len(objects) <= 64, 'Required runtime providers missing')
    return objects


def compare(base, traced, manifest):
    need(REQUIRED <= set(base), 'Required baseline providers missing')
    for name, value in base.items():
        need(traced.get(name) == value, 'SDK replaced baseline provider: ' + name)
    need({TOOL, CORE} <= {x['resolved'] for x in traced.values()}, 'Exact SDK preload libraries missing')
    for value in traced.values():
        path = Path(value['resolved'])
        if path.is_relative_to(SDK):
            key = path.relative_to(SDK).as_posix()
            expected = manifest['files'].get(key)
            need(expected and all(value[k] == expected[k] for k in ('sha256', 'bytes')), 'Unpinned SDK provider')


def launch(spec):
    os.umask(0o022)  # Host-owned0700 leaf; root-created trace files remain readable by its owner.
    need(sha('/qualified-strata') == spec['elf_sha256'], 'Mounted native ELF differs')
    sdk_check(spec['sdk'])
    env = dict(os.environ, LC_ALL='C')
    need(not any(k.startswith(('ROCP', 'ROCTX_', 'HSA_TOOLS')) or k in ('LD_PRELOAD', 'LD_AUDIT', 'LD_DEBUG')
                 for k in env), 'Unexpected profiler injection before loader gate')
    evidence, cache = [], {}
    detail = checked_command(['/usr/bin/readelf', '-l', '/qualified-strata'], env, evidence)
    loaders = re.findall(r'Requesting program interpreter: ([^\]\r\n]+)\]', detail)
    need(loaders == ['/lib64/ld-linux-x86-64.so.2'], 'Unexpected native interpreter')
    baseline = listing(loaders[0], env, False, evidence, cache)
    parent, final = profiler_paths(env.get('LD_LIBRARY_PATH'))
    traced = listing(loaders[0], dict(env, LD_LIBRARY_PATH=final), True, evidence, cache)
    compare(baseline, traced, spec['sdk'])
    receipt = {'status': 'BASELINE_PROVIDERS_UNCHANGED', 'baseline': baseline, 'traced': traced,
               'elf_sha256': spec['elf_sha256'], 'sdk_manifest_sha256': spec['sdk_manifest_sha256'],
               'base_library_path': env.get('LD_LIBRARY_PATH'), 'profiler_parent_library_path': parent,
               'native_library_path': final, 'commands': evidence,
               'application_entrypoint_executed_by_gate': False, 'gpu_access_requested_by_gate': False}
    Path(OUT, 'loader.private.json').write_text(json.dumps(receipt, indent=2) + '\n')
    env['LD_LIBRARY_PATH'] = parent  # Unmodified rocprofv3 appends SDK/lib exactly once.
    print('DECODE_TRACE_LOADER_PASS', file=sys.stderr, flush=True)
    argv = [sys.executable, '-B', SDK + '/bin/rocprofv3', '--rocm-root', SDK,
            '--kernel-trace', '--memory-copy-trace', '--output-format', 'json',
            '--output-directory', OUT, '--output-file', 'agentops', '--log-level', 'error',
            '--', *spec['native_argv']]
    os.execve(sys.executable, argv, env)


def snapshot(spec):
    receipt = json.loads(Path(OUT, 'loader.private.json').read_text())
    children = [int(x) for x in Path('/proc/1/task/1/children').read_text().split() if int(x) != os.getpid()]
    need(len(children) == 1, 'Expected one native child of the owned init')
    pid = children[0]
    proc = Path('/proc') / str(pid)
    need(os.readlink(proc / 'exe') == '/qualified-strata', 'Profiler did not exec the native binary')
    argv = [x.decode() for x in (proc / 'cmdline').read_bytes().split(b'\0') if x]
    need(argv == spec['native_argv'] and sha('/qualified-strata') == spec['elf_sha256'], 'Native argv/ELF mismatch')
    env = dict(x.decode().split('=', 1) for x in (proc / 'environ').read_bytes().split(b'\0') if x)
    expected = dict(spec['env'], LD_LIBRARY_PATH=receipt['native_library_path'], LD_PRELOAD=PRELOAD,
                    ROCP_TOOL_LIBRARIES=TOOL, ROCPROF_KERNEL_TRACE='1', ROCPROF_MEMORY_COPY_TRACE='1',
                    ROCPROF_OUTPUT_FORMAT='json', ROCPROF_OUTPUT_FILE_NAME='agentops', ROCPROF_OUTPUT_PATH=OUT)
    need(all(env.get(k) == str(v) for k, v in expected.items()), 'Post-exec runtime environment differs')
    need(all(k in spec['env'] for k in env if k.startswith('STRATA_')), 'Undeclared Strata observer/control')
    maps = (proc / 'maps').read_text()
    need(len(maps) < 8 << 20, 'Native map extent exceeded')
    identities, executable_paths = set(), set()
    for line in maps.splitlines():
        fields = line.split(None, 5)
        major, minor = (int(x, 16) for x in fields[3].split(':'))
        identities.add((major, minor, int(fields[4])))
        if len(fields) == 6 and fields[5].startswith('/') and 'x' in fields[1]:
            executable_paths.add(fields[5])
    for name, value in receipt['traced'].items():
        path = Path(value['resolved'])
        st = path.stat()
        need((os.major(st.st_dev), os.minor(st.st_dev), st.st_ino) in identities, 'Approved provider is not mapped: ' + name)
        need(st.st_size == value['bytes'] and sha(path) == value['sha256'], 'Mapped provider file changed: ' + name)
    for name in executable_paths:
        path = Path(name)
        if path.is_relative_to(SDK):
            resolved = path.resolve(strict=True)
            key = resolved.relative_to(SDK).as_posix()
            need(key in spec['sdk']['files'] and sha(resolved) == spec['sdk']['files'][key]['sha256'], 'Unknown mapped SDK object')
    return {'status': 'NATIVE_PROVIDERS_AND_ENV_VERIFIED', 'pid': pid, 'argv': argv,
            'providers': receipt['traced'], 'clock_brackets': clocks(), 'time_namespace': time_namespace(),
            'controlled_env': {k: v for k, v in env.items() if k.startswith(('STRATA_', 'ROCP')) or k in ('LD_PRELOAD', 'LD_LIBRARY_PATH')},
            'executable_paths': sorted(executable_paths)}


if __name__ == '__main__':
    spec = json.loads(Path('/trace-input.json').read_text())
    if sys.argv[1:] == ['--launch']:
        launch(spec)
    elif sys.argv[1:] == ['--snapshot']:
        print(json.dumps(snapshot(spec), sort_keys=True))
    else:
        raise SystemExit('Expected --launch or --snapshot')
