#!/usr/bin/env python3
"""Lab-only controller for the IQ4_NL down-reuse experiment (mode 17 vs 16).

It never recreates production.  `stop` gracefully stops only the identified
strata-api container after an idle gate; `arm` runs one fresh isolated engine
container (network none, stdin/stdout protocol) and proves its cleanup; `restore`
starts production again only after every fail-closed guard passes.

SIGKILL / host crash cannot run the restoration path: that is manual recovery.
The maintenance window does not lock arbitrary external writers of runtime
assets; the pre/post hashes are a check, not an atomic lock.
"""
import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import shutil
import struct
import signal
import subprocess
import sys
import threading
import time
import urllib.request
import uuid

ROOT = Path(os.environ.get('LABCTL_ROOT', Path(__file__).resolve().parent.parent))
DOCKER = os.environ.get('LABCTL_DOCKER') or shutil.which('docker') or '/usr/bin/docker'
PRODUCTION = 'strata-api'
LAB_PREFIX = 'strata-lab-iq4nl-'
SECRET = re.compile(r'KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL', re.I)
N_FIXTURE, N_PROMPT, N_OUTPUT, VOCAB = 65536, 22107, 13000, 248320
FIXTURE = '/home/radneon/strata/deploy/unsloth-q2-k-xl-20261111/prompt-65536.ids.json'
FIXTURE_SHA = '63ce3d4042027a00b2193feab143f1d9443b5c31a863a962ec9543ccb54d9695'
SENTINEL_EOS = 2147483647
FIXED = {'--expert-cache': '9900', '--prefill': '4096', '--kv': 'int8', '--kv-resident': '32768',
         '--layer-split': '27', '--max-context': '262144', '--mtp': '/src/runtime/mtp',
         '--pipeline-windows': '2', '--pcie-frac': '0', '--spec': '6', '--mtp-max-t': '2'}


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text())


def docker(*args, timeout=30, check=True):
    p = subprocess.run([DOCKER, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    if check and p.returncode != 0:
        raise RuntimeError('Docker operation failed: %s: %s' % (args[0], p.stderr.decode()[-300:]))
    return p


def inspect_production():
    return json.loads(docker('inspect', PRODUCTION).stdout)[0]


def gpu_state():
    result, seen = [], set()
    for p in sorted(Path('/sys/class/drm').glob('card[0-9]*/device')):
        if not (p / 'mem_info_vram_used').exists() or p.resolve() in seen:
            continue
        seen.add(p.resolve())
        result.append({'device': str(p.resolve()),
                       'busy_percent': int((p / 'gpu_busy_percent').read_text()),
                       'vram_used_bytes': int((p / 'mem_info_vram_used').read_text())})
    require(len(result) >= 2, 'Cannot read both GPUs from sysfs')
    return result


def kfd_pids():
    p = Path('/sys/class/kfd/kfd/proc')
    return sorted(int(x.name) for x in p.iterdir() if x.name.isdigit()) if p.exists() else []


def listening(port):
    p = subprocess.run(['ss', '-ltn'], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    return any((b':' + str(port).encode()) in line for line in p.stdout.splitlines())


def api(path, key, timeout=5):
    req = urllib.request.Request('http://127.0.0.1:8080' + path, headers={'Authorization': 'Bearer ' + key})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def live_env(original):
    return dict(v.split('=', 1) for v in original['Config'].get('Env') or [] if '=' in v)


def public_env(original):
    return {k: v for k, v in live_env(original).items() if not SECRET.search(k)}


def setup_path():
    return ROOT / 'controller' / 'setup.json'


def load_setup():
    p = setup_path()
    require(p.exists(), 'setup.json missing; run preflight first')
    return read_json(p)


def host_config(original):
    hc = original['HostConfig']
    require(not hc.get('Privileged') and not hc.get('CapAdd') and not hc.get('DeviceRequests'),
            'Unsupported production runtime overrides')
    keys = ['IpcMode', 'Runtime', 'ShmSize', 'User', 'GroupAdd', 'Ulimits', 'SecurityOpt']
    out = {k: hc.get(k) for k in keys}
    out['Devices'] = [{k: d.get(k) for k in ('PathOnHost', 'PathInContainer', 'CgroupPermissions')}
                      for d in hc.get('Devices') or []]
    return out


def host_path(path, mounts):
    for m in sorted(mounts, key=lambda m: -len(m['Destination'])):
        dest = m['Destination']
        if path == dest or path.startswith(dest + '/'):
            return Path(m['Source']) / path[len(dest):].lstrip('/')
    raise RuntimeError('Path is not covered by production mounts: ' + path)


def mount_list(original):
    out = []
    for m in original['Mounts']:
        require(m['Type'] == 'bind' and m['Propagation'] == 'rprivate', 'Unexpected production mount')
        out.append({'Source': m['Source'], 'Destination': m['Destination'], 'RW': m['RW']})
    return out


def cmd_preflight(args):
    original = inspect_production()
    require(original['State']['Running'], 'Production is not running at preflight')
    config_path = host_path(original['Config']['Cmd'][original['Config']['Cmd'].index('--config') + 1],
                            original['Mounts'])
    require(config_path.exists(), 'Production config path missing: ' + str(config_path))
    bin_source = None
    for m in original['Mounts']:
        if m['Destination'] == '/qualified-strata':
            bin_source = Path(m['Source'])
    require(bin_source and bin_source.is_file(), 'Production binary mount missing')
    fixture = Path(FIXTURE)
    require(fixture.is_file() and digest(fixture) == FIXTURE_SHA, 'Fixture identity changed')
    fx = json.loads(fixture.read_text())
    require(len(fx) == N_FIXTURE and N_PROMPT <= len(fx) and all(type(t) is int and 0 <= t < VOCAB for t in fx),
            'Invalid fixture')
    cfg = json.loads(config_path.read_text())
    require(cfg.get('backend') == 'hip' and cfg.get('gpu') == [0, 1], 'Production GPU layout changed')
    require(cfg['exe'] == '/qualified-strata', 'Production does not use the qualified binary')
    for flag, value in FIXED.items():
        require(cfg['args'].count(flag) == 1 and cfg['args'][cfg['args'].index(flag) + 1] == value,
                'Production fixed parameter changed: ' + flag)
    require('--vision' in cfg['args'], 'Production vision flag changed')
    setup = {
        'prepared_utc': utc(),
        'image': original['Image'],
        'production_container_id': original['Id'],
        'config_path': str(config_path),
        'config_sha256': digest(config_path),
        'binary_path': str(bin_source),
        'binary_sha256': digest(bin_source),
        'mounts': mount_list(original),
        'host_config': host_config(original),
        'args': cfg['args'],
        'env_names': sorted(live_env(original)),
        'fixture': {'path': str(fixture), 'sha256': digest(fixture), 'count': len(fx),
                    'prompt_tokens': N_PROMPT, 'generated_tokens': N_OUTPUT},
        'methodology': {
            'mode_control': 16, 'mode_candidate': 17, 'seed': 12345,
            'sampling': {'temperature': 1, 'top_p': 0.95, 'top_k': 20},
            'eos_sentinel': SENTINEL_EOS, 'fresh_engine_per_arm': True, 'network': 'none',
            'src_mount': 'read-only superset of production; engine writes nothing',
            'qualification_order': ['P16-1', 'B16-1', 'B16-2', 'P16-2'],
            'candidate_order': ['B16-3', 'B17-1', 'B17-2', 'B16-4'],
            'micro_rule': 'all cells finite and bitwise equal; proceed to long runs only if median down-phase '
                          'speedup over T2/T3/T4 cells on both GPUs is >= 1.0% and exceeds the largest absolute '
                          'T1 (singleton, unpatched) down-phase delta; rule fixed before any micro run',
        },
    }
    write_json(setup_path(), setup)
    pre = {'prepared_utc': utc(), 'setup': setup, 'gpu': gpu_state(), 'kfd_pids': kfd_pids(),
           'listening_8080': listening(8080), 'disk': shutil.disk_usage('/').free,
           'container_state': original['State']['Status'],
           'restart_policy': original['HostConfig'].get('RestartPolicy')}
    write_json(ROOT / 'evidence' / 'preflight.json', pre)
    print(json.dumps({'setup_sha256': digest(setup_path()), 'config_sha256': setup['config_sha256'],
                      'binary_sha256': setup['binary_sha256'], 'container': setup['production_container_id'],
                      'gpu': pre['gpu'], 'kfd_pids': pre['kfd_pids']}, indent=2))


def idle_gate(key):
    samples = []
    for i in range(3):
        status, v1, cards = api('/status', key), api('/v1/status', key), gpu_state()
        require(status.get('busy') is False and status.get('queued') == 0,
                'Production active/queued or status schema changed; refusing stop')
        require(v1.get('loaded') is True and v1.get('activity', {}).get('in_flight') == 0,
                'Production not loaded/idle; refusing stop')
        require(all(0 <= g['busy_percent'] <= 3 for g in cards), 'GPU activity above idle threshold')
        samples.append({'busy': False, 'queued': 0, 'in_flight': 0, 'gpus': cards})
        if i < 2:
            time.sleep(2)
    return samples


def wait_absent(timeout=90):
    deadline = time.monotonic() + timeout
    last = {}
    while time.monotonic() < deadline:
        last = {'kfd_pids': kfd_pids(), 'listening_8080': listening(8080),
                'running': json.loads(docker('inspect', PRODUCTION).stdout)[0]['State']['Running']}
        pg = subprocess.run(['pgrep', '-af', '/qualified-strata'], stdout=subprocess.PIPE)
        last['qualified_processes'] = [x for x in pg.stdout.decode().splitlines() if 'pgrep' not in x]
        if (not last['kfd_pids'] and not last['listening_8080'] and not last['running']
                and not last['qualified_processes']):
            return last, True
        time.sleep(3)
    return last, False


def cmd_stop(args):
    setup = load_setup()
    original = inspect_production()
    require(original['State']['Running'], 'Production is not running')
    require(original['Id'] == setup['production_container_id'], 'Production container identity changed')
    require(digest(setup['config_path']) == setup['config_sha256'], 'Production config changed')
    require(digest(setup['binary_path']) == setup['binary_sha256'], 'Production binary changed')
    key = live_env(original).get('STRATA_API_KEY', '')
    require(bool(key), 'Production API authentication is required for the idle gate')
    out = {'started_utc': utc(), 'container': original['Id']}
    try:
        out['idle_gate'] = idle_gate(key)
        out['stop_attempted'] = True
        docker('stop', '--time', '120', PRODUCTION, timeout=180)
        absent, ok = wait_absent()
        out['after'] = absent
        out['quiesced'] = ok
        out['stopped_utc'] = utc()
        write_json(ROOT / 'evidence' / 'stop.json', out)
        require(ok, 'Production did not become quiescent after stop')
        print(json.dumps(out, indent=2))
    except BaseException as exc:
        out['error'] = '%s: %s' % (type(exc).__name__, exc)
        try:
            write_json(ROOT / 'evidence' / 'stop.json', out)
        except OSError:
            pass
        raise


def replace_arg(args, flag, value):
    require(args.count(flag) <= 1, 'Duplicate flag: ' + flag)
    if flag in args:
        args[args.index(flag) + 1] = str(value)
    else:
        args.extend([flag, str(value)])


def container_command(name, setup, exe, env, args):
    hc = setup['host_config']
    cmd = [DOCKER, 'run', '--rm', '-i', '--name', name, '--network', 'none', '--restart', 'no',
           '--workdir', '/src', '--entrypoint', exe,
           '--ipc', hc['IpcMode'] or 'private', '--runtime', hc['Runtime'] or 'runc',
           '--shm-size', str(hc['ShmSize'])]
    if hc['User']:
        cmd += ['--user', hc['User']]
    for d in hc['Devices']:
        cmd += ['--device', ':'.join([d['PathOnHost'], d['PathInContainer'], d['CgroupPermissions']])]
    for g in hc['GroupAdd'] or []:
        cmd += ['--group-add', g]
    for u in hc['Ulimits'] or []:
        cmd += ['--ulimit', '%s=%s:%s' % (u['Name'], u['Soft'], u['Hard'])]
    for s in hc['SecurityOpt'] or []:
        cmd += ['--security-opt', s]
    for m in setup['mounts']:
        rw = m['RW'] and m['Destination'] != '/src'   # lab keeps the source mount read-only
        cmd += ['--volume', m['Source'] + ':' + m['Destination'] + (':rw' if rw else ':ro')]
    cmd += ['--volume', str(ROOT / 'build') + ':/lab:ro']
    for k in sorted(env):                              # names only: values come via the client env
        cmd += ['--env', k]
    return cmd + [setup['image'], '--serve', *args]


def parse_done(line, tokens, prompt_n, generated):
    f = line.split()
    require(len(f) >= 16, 'DONE lacks current fields')
    metrics = {'generated': int(f[1]), 'prompt_tokens': int(f[2]), 'prompt_ms': float(f[3]),
               'decode_ms': float(f[4]), 'finish': f[5], 'drafts_accepted': int(f[6]),
               'drafts_offered': int(f[7]), 'reused': int(f[8]), 'hits': int(f[9]),
               'lookups': int(f[10]), 'ram_blobs': int(f[11]), 'file_blobs': int(f[12]),
               'file_mb': float(f[13]), 'prompt_read': int(f[14]), 'offloaded': int(f[15]),
               'DONE': line.rstrip()}
    require(metrics['generated'] == len(tokens) == generated, 'Output count mismatch')
    require(metrics['prompt_tokens'] == metrics['prompt_read'] == prompt_n and metrics['reused'] == 0,
            'Prompt reused or not read in full')
    require(metrics['finish'] == 'length', 'Unexpected finish (including nonfinite)')
    require(all(type(t) is int and 0 <= t < VOCAB for t in tokens), 'Invalid output IDs')
    require(all(math.isfinite(metrics[k]) for k in ['prompt_ms', 'decode_ms', 'file_mb'])
            and metrics['prompt_ms'] > 0 and metrics['decode_ms'] > 0, 'Invalid/nonfinite native timings')
    metrics['pp_tok_s'] = prompt_n * 1000 / metrics['prompt_ms']
    metrics['tg_tok_s'] = len(tokens) * 1000 / metrics['decode_ms']
    return metrics


def arm_env(setup, original, cfg, mode):
    env = live_env(original)
    env.update({str(k): str(v) for k, v in cfg.get('env', {}).items()})
    env = {k: v for k, v in env.items() if not SECRET.search(k)}
    env['HIP_VISIBLE_DEVICES'] = '0,1'
    env['STRATA_EXP_MODE'] = str(mode)
    for bad in ('STRATA_DECODE_TIMING', 'STRATA_VERIFY_PROFILE', 'STRATA_PREFILL_TIMING'):
        require(bad not in env, 'Profiling variable present: ' + bad)
    return env


def arm_args(setup, cfg):
    args = [a for a in cfg['args'] if a != '--vision']
    require('--expert-profile' in args, 'Expert profile missing')
    require(not any(a.startswith('--expert-profile-save') for a in args), 'Profile writes must stay off')
    replace_arg(args, '--eos-ids', SENTINEL_EOS)
    return args


def cleanup_container(name, process):
    evidence = {'name': name, 'child_exited': False, 'removed': False, 'query_ok': False, 'absent': False}
    try:
        if process is not None and process.poll() is None:
            docker('kill', name, timeout=30, check=False)
        if process is not None:
            try:
                process.wait(timeout=30)
                evidence['child_exited'] = True
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
                evidence['child_exited'] = process.poll() is not None
        docker('rm', '--force', name, timeout=60, check=False)
        evidence['removed'] = True
        q = docker('ps', '--all', '--quiet', '--filter', 'name=^/' + name + '$', check=False)
        evidence['query_ok'] = q.returncode == 0
        evidence['remaining'] = q.stdout.decode().strip()
        evidence['absent'] = q.returncode == 0 and not evidence['remaining']
    except BaseException as exc:
        evidence['error'] = '%s: %s' % (type(exc).__name__, exc)
    evidence['cleanup_ok'] = bool(evidence['child_exited'] and evidence['absent'] and evidence['query_ok'])
    return evidence


def cmd_arm(args):
    setup = load_setup()
    stop = read_json(ROOT / 'evidence' / 'stop.json')
    require(stop.get('quiesced') is True, 'Production stop is not proven')
    original = inspect_production()
    require(original['State']['Running'] is False, 'Production is running during a lab arm')
    require(original['Id'] == setup['production_container_id'], 'Production container identity changed')
    require(digest(setup['config_path']) == setup['config_sha256'], 'Production config changed')
    require(digest(setup['binary_path']) == setup['binary_sha256'], 'Production binary changed')
    cfg = json.loads(Path(setup['config_path']).read_text())
    require(cfg.get('cwd') == '/src', 'Production cwd changed')
    ids = json.loads(Path(setup['fixture']['path']).read_text())[:N_PROMPT]
    mode = args.mode
    require(mode in (16, 17), 'mode must be 16 or 17')
    require(not args.tag.startswith('-') and re.fullmatch(r'[a-z0-9-]+', args.tag), 'Invalid tag')
    name = LAB_PREFIX + args.tag
    require(len(name) < 60, 'Container name too long')
    probe = docker('inspect', name, check=False)
    require(probe.returncode != 0, 'Lab container already exists: ' + name)
    exe = '/qualified-strata' if args.exe == 'P' else '/lab/strata'
    if args.exe == 'P':
        require(mode == 16, 'P arm is the production binary; only mode 16 is defined for it')
    else:
        require((ROOT / 'build' / 'strata').is_file(), 'Built strata binary missing')
    env = arm_env(setup, original, cfg, mode)
    run_args = arm_args(setup, cfg)
    out = ROOT / 'runs' / args.tag
    out.mkdir(parents=True, exist_ok=True)
    manifest = {'tag': args.tag, 'exe': exe, 'mode': mode, 'argv': container_command(name, setup, exe, env, run_args),
                'effective_environment_without_secrets': env, 'prompt_tokens': len(ids),
                'generated_tokens': N_OUTPUT, 'fixture_sha256': setup['fixture']['sha256'],
                'fresh_engine': True, 'bound_s': args.bound, 'utc': utc()}
    write_json(out / 'manifest.json', manifest)
    write_json(out / 'git-inputs.json', {'setup_sha256': digest(setup_path()),
                                         'config_sha256': setup['config_sha256'],
                                         'binary_path': setup['binary_path'],
                                         'binary_sha256': setup['binary_sha256'],
                                         'build_strata_sha256': digest(ROOT / 'build' / 'strata')
                                         if (ROOT / 'build' / 'strata').is_file() else None})
    tokens, stamps, info = [], [], {}
    process = reader = None
    start = time.monotonic()
    request_start = ready = metrics = None
    err = (out / 'stderr.log').open('xb')
    raw = (out / 'stdout.log').open('xb')
    try:
        process = subprocess.Popen(container_command(name, setup, exe, env, run_args),
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                                   env={**os.environ, **env}, bufsize=0)
        lines = queue.Queue()

        def pump():
            try:
                for b in process.stdout:
                    t = time.monotonic_ns()          # stamp before any file I/O
                    raw.write(b)
                    raw.flush()
                    lines.put((t, b.decode('utf-8', errors='strict')))
            finally:
                lines.put((None, None))

        reader = threading.Thread(target=pump, daemon=True)
        reader.start()
        while metrics is None:
            require(time.monotonic() - start < args.bound, 'Per-run time bound exceeded')
            require(not (ROOT / 'cancel').exists(), 'Cancellation marker found')
            try:
                t_ns, line = lines.get(timeout=1)
            except queue.Empty:
                continue
            require(line is not None, 'Native engine exited before DONE')
            require(not line.startswith(('ERR', 'FATAL')), 'Native engine error; see raw logs')
            if line.startswith('INFO '):
                info.update(kv.split('=', 1) for kv in line.split()[1:] if '=' in kv)
            elif line.startswith('RESUME '):
                require(int(line.split()[1]) == 0, 'Native prompt reuse detected')
            elif line.startswith('READY '):
                require(ready is None and int(line.split()[1]) == 262144,
                        'Wrong/repeated READY context')
                require(info.get('kv') == 'int8' and info.get('context') == '262144',
                        'INFO does not match production KV/context')
                ready = time.monotonic()
                request_start = time.monotonic()
                request = ('GEN %d temperature=1 top_p=0.95 top_k=20 seed=12345 ' % N_OUTPUT
                           + ','.join(map(str, ids)) + '\n').encode()

                def send():
                    try:
                        rest = memoryview(request)
                        while rest:
                            written = process.stdin.write(rest)
                            if not written:
                                raise OSError('Short stdin write')
                            rest = rest[written:]
                        process.stdin.flush()
                    except OSError:
                        lines.put((None, 'ERR stdin write failed\n'))

                threading.Thread(target=send, daemon=True).start()
            elif line.startswith('T '):
                require(request_start is not None, 'Token before request')
                tokens.append(int(line[2:]))
                stamps.append(t_ns)
            elif line.startswith('DONE '):
                require(request_start is not None, 'DONE before request')
                metrics = parse_done(line, tokens, len(ids), N_OUTPUT)
                metrics.update(load_startup_wall_s=ready - start,
                               request_wall_s=time.monotonic() - request_start,
                               engine_info=info, tag=args.tag, mode=mode, passed=True)
        process.stdin.write(b'QUIT\n')
        process.stdin.flush()
        process.stdin.close()
        require(process.wait(timeout=120) == 0, 'Native engine nonzero exit')
        reader.join(timeout=10)
        require(not reader.is_alive(), 'Stdout did not close after exit')
    except BaseException as exc:
        write_json(out / 'result.json', {'tag': args.tag, 'passed': False,
                                         'error_type': type(exc).__name__, 'error': str(exc),
                                         'output_count': len(tokens)})
        raise
    finally:
        cleanup = cleanup_container(name, process)
        write_json(out / 'cleanup.json', cleanup)
        try:
            remaining_lab = docker('ps', '--all', '--quiet', '--filter', 'name=^/' + LAB_PREFIX, check=False)
            state = {'utc': utc(), 'last': cleanup, 'lab_query_ok': remaining_lab.returncode == 0,
                     'lab_remaining': remaining_lab.stdout.decode().split() if remaining_lab.returncode == 0 else None}
        except BaseException as exc:
            state = {'utc': utc(), 'last': cleanup, 'lab_query_ok': False,
                     'lab_query_error': '%s: %s' % (type(exc).__name__, exc)}
        write_json(ROOT / 'evidence' / 'cleanup-state.json', state)
        if reader is not None:
            reader.join(timeout=10)
        raw.close()
        err.close()
        if not cleanup['cleanup_ok']:
            write_json(ROOT / 'evidence' / 'operator_recovery.json',
                       {'utc': utc(), 'reason': 'lab cleanup not proven', 'cleanup': cleanup})
            sys.stderr.write('operator_recovery: cleanup not proven\n')
            os._exit(4)
    checkpoints = []
    for i, t_ns in enumerate(stamps, 1):
        if i % 1000 == 0:
            checkpoints.append({'count': i, 'monotonic_ns': t_ns})
    rates = []
    for a, b in zip(checkpoints, checkpoints[1:]):
        dt = (b['monotonic_ns'] - a['monotonic_ns']) / 1e9
        rates.append({'from': a['count'], 'to': b['count'], 'seconds': dt,
                      'tok_s': (b['count'] - a['count']) / dt})
    with (out / 'ids.bin').open('xb') as fbin:
        for t in tokens:
            fbin.write(struct.pack('<i', t))
    tail = None
    if len(stamps) >= N_OUTPUT:
        seconds = (stamps[N_OUTPUT - 1] - stamps[9999]) / 1e9
        tail = {'from': 10000, 'to': N_OUTPUT, 'seconds': seconds, 'tok_s': (N_OUTPUT - 10000) / seconds}
    write_json(out / 'delivery.json', {'checkpoints': checkpoints, 'rates': rates, 'tail_10000_13000': tail,
                                       'source': 'host monotonic_ns at T-line receipt before file I/O; '
                                                 'not native GPU timestamps'})
    metrics['output_ids_sha256'] = digest(out / 'ids.bin')
    metrics['output_count'] = len(tokens)
    metrics['prompt_ids_sha256'] = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    metrics['placement_lines'] = placement(out / 'stderr.log')
    write_json(out / 'result.json', metrics)
    print(json.dumps(metrics, indent=2))


def placement(path):
    keep = ('layer split', 'GPU ', 'R4 hit path', 'token graph hit path', 'device=', 'host-callback')
    out = []
    with path.open('r', errors='replace') as f:
        for line in f:
            if any(k in line for k in keep):
                out.append(line.rstrip()[:300])
                if len(out) >= 20:
                    break
    return out


def restore_guard_failures(setup, cleanup_state, *, query_lab, inspect_fn, digest_fn, kfd):
    failures = []
    last = (cleanup_state or {}).get('last') or {}
    if not last.get('child_exited'):
        failures.append('docker child exit not confirmed')
    if not last.get('query_ok'):
        failures.append('cleanup absence query failed')
    if not last.get('absent'):
        failures.append('lab container absence not proven')
    if (cleanup_state or {}).get('lab_query_ok') is not True:
        failures.append('lab container query failed')
    elif (cleanup_state or {}).get('lab_remaining'):
        failures.append('lab containers remain: %r' % cleanup_state.get('lab_remaining'))
    try:
        running = query_lab()
        if running:
            failures.append('live lab query found containers: %r' % running)
    except BaseException as exc:
        failures.append('live lab query failed: %s' % exc)
    if kfd():
        failures.append('KFD processes still present: %r' % kfd())
    try:
        st = inspect_fn()
        if st['Id'] != setup['production_container_id']:
            failures.append('production container identity changed')
        if st['State']['Running']:
            failures.append('production is already running; refusing blind start')
    except BaseException as exc:
        failures.append('production inspect failed: %s' % exc)
    if digest_fn(setup['config_path']) != setup['config_sha256']:
        failures.append('production config hash changed')
    if digest_fn(setup['binary_path']) != setup['binary_sha256']:
        failures.append('production binary hash changed at mount source')
    return failures


def restore_sequence(setup, cleanup_state, *, query_lab, inspect_fn, digest_fn, kfd, start, health, out):
    failures = restore_guard_failures(setup, cleanup_state, query_lab=query_lab, inspect_fn=inspect_fn,
                                      digest_fn=digest_fn, kfd=kfd)
    if failures:
        result = {'passed': False, 'mode': 'operator_recovery', 'utc': utc(),
                  'failures': failures, 'docker_start_attempted': False}
        write_json(out / 'restore.json', result)
        return result, 3
    start()
    detail = health()
    failures = []
    st = inspect_fn()
    if st['Id'] != setup['production_container_id'] or not st['State']['Running']:
        failures.append('original production container is not running after start')
    if digest_fn(setup['config_path']) != setup['config_sha256']:
        failures.append('production config changed after start')
    if digest_fn(setup['binary_path']) != setup['binary_sha256']:
        failures.append('production binary changed after start')
    result = {'passed': not failures and detail.get('loaded') is True, 'utc': utc(),
              'same_container': st['Id'] == setup['production_container_id'],
              'config_unchanged': digest_fn(setup['config_path']) == setup['config_sha256'],
              'binary_unchanged': digest_fn(setup['binary_path']) == setup['binary_sha256'],
              'health': detail, 'failures': failures, 'docker_start_attempted': True}
    write_json(out / 'restore.json', result)
    return result, 0 if result['passed'] else 3


def real_health(key):
    deadline = time.monotonic() + 900
    last = {}
    while time.monotonic() < deadline:
        try:
            v1 = api('/v1/status', key)
            last = {'loaded': v1.get('loaded'), 'context': v1.get('context'), 'vision': v1.get('vision')}
            if (v1.get('loaded') is True and v1.get('context', {}).get('native') == 262144
                    and v1.get('vision', {}).get('enabled') is True):
                last['ready'] = True
                return last
        except (OSError, ValueError) as exc:
            last = {'error': str(exc)}
        time.sleep(5)
    require(False, 'Production restoration readiness deadline exceeded: %r' % last)


def cmd_restore(args):
    out = ROOT / 'evidence'
    try:
        setup = load_setup()
        cleanup_state = read_json(out / 'cleanup-state.json')
        original = inspect_production()
        key = live_env(original).get('STRATA_API_KEY', '')
        require(bool(key), 'Production API authentication is required')

        def query_lab():
            p = docker('ps', '--all', '--quiet', '--filter', 'name=^/' + LAB_PREFIX)
            return p.stdout.decode().split()

        def start():
            docker('start', PRODUCTION, timeout=180)

        result, code = restore_sequence(
            setup, cleanup_state, query_lab=query_lab, inspect_fn=inspect_production, digest_fn=digest,
            kfd=kfd_pids, start=start, health=lambda: real_health(key), out=out)
    except BaseException as exc:
        marker = {'passed': False, 'mode': 'operator_recovery', 'utc': utc(),
                  'error': '%s: %s' % (type(exc).__name__, exc)}
        for name in ('restore.json', 'operator_recovery.json'):
            try:
                write_json(out / name, marker)
            except OSError:
                pass
        sys.stderr.write('operator_recovery: restore failed; do not retry blindly\n')
        raise
    print(json.dumps(result, indent=2))
    if code:
        sys.exit(code)


def cmd_selftest(args):
    """CPU-only mocked Docker: cleanup success, cleanup failure, identity mismatch."""
    setup = {'production_container_id': 'id-1', 'config_path': '/tmp/labctl-config',
             'config_sha256': 'cfg', 'binary_path': '/tmp/labctl-bin', 'binary_sha256': 'bin'}
    Path(setup['config_path']).write_text('c')
    Path(setup['binary_path']).write_text('b')
    out = ROOT / 'selftest'
    out.mkdir(parents=True, exist_ok=True)
    good_cleanup = {'last': {'child_exited': True, 'query_ok': True, 'absent': True}, 'lab_query_ok': True,
                    'lab_remaining': []}
    bad_cleanup = {'last': {'child_exited': True, 'query_ok': False, 'absent': False}, 'lab_query_ok': True,
                   'lab_remaining': []}
    def hooks(query_lab=None, digest_fn=None):
        calls = {'start': 0}
        running = {'started': False}

        def start():
            calls['start'] += 1
            running['started'] = True

        def health():
            return {'loaded': True, 'context': {'native': 262144}, 'vision': {'enabled': True}}

        def inspect_ok():
            return {'Id': 'id-1', 'State': {'Running': running['started']}}

        return dict(query_lab=query_lab or (lambda: []), inspect_fn=inspect_ok,
                    digest_fn=digest_fn or (lambda p: {'/tmp/labctl-config': 'cfg',
                                                       '/tmp/labctl-bin': 'bin'}[p]),
                    kfd=lambda: [], start=start, health=health, out=out), calls

    base, calls = hooks()
    result, code = restore_sequence(setup, good_cleanup, **base)
    assert code == 0 and result['passed'] and calls['start'] == 1, result

    def expect_failure(cleanup, needle, **over):
        base_case, calls_case = hooks(**over)
        result, code = restore_sequence(setup, cleanup, **base_case)
        assert code == 3 and calls_case['start'] == 0 and result['mode'] == 'operator_recovery', result
        assert any(needle in f for f in result['failures']), result
        assert not any('already running' in f for f in result['failures']), result

    expect_failure(bad_cleanup, 'cleanup absence query failed')
    expect_failure(good_cleanup, 'config hash changed', digest_fn=lambda p: 'wrong')
    expect_failure(good_cleanup, 'live lab query failed',
                   query_lab=lambda: (_ for _ in ()).throw(RuntimeError('daemon query failed')))
    no_child = {'last': {'child_exited': False, 'query_ok': True, 'absent': True}, 'lab_query_ok': True,
                'lab_remaining': []}
    expect_failure(no_child, 'docker child exit not confirmed')
    print('selftest: 5/5 passed (cleanup success, cleanup query failure, config/binary mismatch, '
          'daemon query failure, unconfirmed docker child exit)')


def cmd_status(args):
    original = inspect_production()
    print(json.dumps({'container': original['Id'], 'running': original['State']['Running'],
                      'health': (original['State'].get('Health') or {}).get('Status'),
                      'gpu': gpu_state(), 'kfd_pids': kfd_pids(), 'listening_8080': listening(8080),
                      'lab_containers': docker('ps', '--all', '--quiet', '--filter',
                                               'name=^/' + LAB_PREFIX, check=False).stdout.decode().split()},
                     indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('preflight')
    sub.add_parser('stop')
    a = sub.add_parser('arm')
    a.add_argument('--tag', required=True)
    a.add_argument('--exe', choices=['P', 'B'], required=True)
    a.add_argument('--mode', type=int, choices=[16, 17], required=True)
    a.add_argument('--bound', type=int, default=5400)
    sub.add_parser('restore')
    sub.add_parser('selftest')
    sub.add_parser('status')
    cli = ap.parse_args()
    {'preflight': cmd_preflight, 'stop': cmd_stop, 'arm': cmd_arm, 'restore': cmd_restore,
     'selftest': cmd_selftest, 'status': cmd_status}[cli.cmd](cli)


if __name__ == '__main__':
    main()
