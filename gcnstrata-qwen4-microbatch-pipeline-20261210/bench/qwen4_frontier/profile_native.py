#!/usr/bin/env python3
"""Diagnostic cold PP: production cache0 trace, separate owner/MTP state gates.

Run inside an admitted GPU lease. Outputs contain private operational bindings.
Neither sampled utilization nor overlapping device intervals are request wall time.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]

def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value

q = module('frontier_qualification', ROOT / 'bench/results/2026-12-08-qwen4-prefill-frontier/qualify.py')
mtp = module('frontier_mtp_compare', ROOT / 'bench/qwen4_mtp_prefill_compare.py')
hidden = module('frontier_hidden_index', ROOT / 'bench/qwen4_frontier/index_mtp_hidden_capture.py')
phase = module('frontier_mtp_profile', ROOT / 'bench/mtp_prefill_profile.py')
CAPTURE_ENV = 'STRATA_MTP_HIDDEN_CAPTURE'
CAPTURE_ROOT = '/strata-mtp-capture'
CAPTURE_LEAF = CAPTURE_ROOT + '/capture'
EXPORT_HELPER = ROOT / 'bench/qwen4_frontier/mtp_capture_export.py'

def capture_enabled(arm):
    value = arm.get('mtp_hidden_capture', False)
    q.need(isinstance(value, bool), 'mtp_hidden_capture must be an explicit boolean')
    return value

def resolve_arm(cfg, arm):
    state = arm.get('state', False)
    q.need(isinstance(state, bool), 'State mode must be an explicit boolean')
    capture = capture_enabled(arm)
    env = dict(cfg['env'])
    q.need(CAPTURE_ENV not in env and CAPTURE_ENV not in arm.get('env', {}),
           'Caller-supplied capture env is forbidden; use mtp_hidden_capture:true')
    q.need(not (set(q.STATE_ENV) & set(env)), 'Base profile contains ambient state observers')
    if state:
        env.update(q.STATE_ENV)
    env.update(arm.get('env', {}))
    q.need(all(isinstance(k, str) and re.fullmatch('[A-Za-z_][A-Za-z_0-9]*', k) for k in env),
           'Invalid environment variable name')
    q.need(state or not (set(q.STATE_ENV) & set(env)), 'Cache0 trace cannot require state hashes')
    if capture:
        q.need(state, 'MTP hidden capture requires state:true')
        q.need(env.get('STRATA_MTP_PREFILL_PROFILE') in ('first', 'middle', 'last'),
               'MTP hidden capture requires PROFILE first/middle/last')
        q.need(str(env.get('STRATA_QWEN4_MTP_PREFILL8')) == '1', 'MTP hidden capture requires the qualified T8 policy')
        q.need(all(env.get(k) == v for k, v in q.STATE_ENV.items()), 'Capture state observers cannot be overridden')
    env['ROCR_VISIBLE_DEVICES'] = '0,1,2,3'
    # Native emits owner hashes only with prompt-cache>0. Preserve actual cache0
    # for the production trace, and use the established cache qualification
    # profile explicitly for both sides of the separate observer parity gate.
    args = q.set_args(cfg['args'], q.CACHE_ARGS if state else {})
    q.need(int(args[args.index('--prompt-cache') + 1]) == (4 if state else 0), 'Wrong observer cache scope')
    return env, args, state

def validate_capture_plan(cfg, plan):
    control_seen = False
    for arm in plan['arms']:
        _, _, state = resolve_arm(cfg, arm)
        if capture_enabled(arm):
            q.need(control_seen, 'Capture needs an earlier independent non-capture state control')
        elif state:
            control_seen = True

def prepare_capture_bind(armout):
    root = armout / 'mtp-hidden'
    q.need(':' not in str(root), 'Unsafe capture bind source')
    root.mkdir(mode=0o700)
    root.chmod(0o700)
    q.need(not os.path.lexists(root / 'capture'), 'Capture leaf must be fresh')
    st = root.stat()
    return {'root': str(root), 'leaf': str(root / 'capture'), 'uid': os.getuid(), 'gid': os.getgid(),
            'root_device': st.st_dev, 'root_inode': st.st_ino}

def verify_capture_container(inspected, name, owner, binding, binary):
    q.need(isinstance(inspected, list) and len(inspected) == 1, 'Expected one owned capture container')
    container = inspected[0]
    cid = container.get('Id', '')
    config, state = container.get('Config', {}), container.get('State', {})
    labels = config.get('Labels') or {}
    q.need(re.fullmatch('[0-9a-f]{64}', cid) and container.get('Name') == '/' + name,
           'Capture container identity mismatch')
    q.need(labels.get('qwen4.prefill.frontier') == 'owned' and labels.get('qwen4.qualification.owner') == owner,
           'Capture container is not owned by this arm')
    q.need(state.get('Running') is True and not state.get('Paused', False) and not state.get('Restarting', False),
           'Capture container is not running normally')
    q.need(container.get('Image') == q.IMAGE and config.get('Image') == q.IMAGE,
           'Capture container image identity changed')
    q.need(config.get('User', '') in ('', '0', '0:0', 'root', 'root:root') and
           config.get('Entrypoint') == ['/qualified-strata'], 'Unexpected capture writer process binding')
    mounts = container.get('Mounts', [])
    writable = [m for m in mounts if m.get('Type') == 'bind' and m.get('RW')]
    q.need(len(writable) == 1 and writable[0].get('Source') == binding['root'] and
           writable[0].get('Destination') == CAPTURE_ROOT, 'Capture must be the only writable host bind')
    q.need(not any(m.get('Destination', '').startswith(CAPTURE_ROOT + '/') for m in mounts),
           'Nested mounts in capture path are forbidden')
    executable = [m for m in mounts if m.get('Destination') == '/qualified-strata']
    q.need(len(executable) == 1 and executable[0].get('Type') == 'bind' and
           executable[0].get('Source') == str(Path(binary).resolve()) and executable[0].get('RW') is False,
           'Capture executable mount changed')
    env = config.get('Env') or []
    q.need([v for v in env if v.startswith(CAPTURE_ENV + '=')] == [CAPTURE_ENV + '=' + CAPTURE_LEAF],
           'Capture environment is not the owned fixed leaf')
    return cid

def export_capture(native, binding, binary):
    check = subprocess.run(['docker', 'inspect', native.name], capture_output=True, text=True, timeout=15)
    q.need(check.returncode == 0, 'Cannot inspect owned capture container')
    cid = verify_capture_container(json.loads(check.stdout), native.name, native.owner, binding, binary)
    helper = EXPORT_HELPER.read_text()
    result = subprocess.run(['docker', 'exec', '--user', '0:0', cid, 'python3', '-c', helper,
                             str(binding['uid']), str(binding['gid'])],
                            capture_output=True, text=True, timeout=45)
    q.need(result.returncode == 0, 'Owned capture export failed: ' + result.stderr[-1000:])
    receipt = json.loads(result.stdout)
    q.need(receipt.get('status') == 'OWNED_CAPTURE_EXPORTED', 'Capture helper did not complete')
    for key in ('uid', 'gid', 'root_device', 'root_inode'):
        q.need(receipt.get(key) == binding[key], 'Capture helper binding mismatch: ' + key)
    st = Path(binding['leaf']).lstat()
    q.need(stat.S_ISDIR(st.st_mode) and st.st_uid == binding['uid'] and st.st_gid == binding['gid'] and
           stat.S_IMODE(st.st_mode) == 0o700 and st.st_ino == receipt['leaf_inode'],
           'Capture leaf ownership was not transferred')
    return dict(receipt, container_id=cid, owner=native.owner,
                helper_sha256=hashlib.sha256(helper.encode()).hexdigest())

def match_capture_log(index, rows, log_path, policy):
    """Match immutable samples to ordered stderr callbacks and request summaries."""
    manifest = index['manifest']
    q.need(manifest['sample_policy'] == policy, 'Capture index/profile policy mismatch')
    samples = {s['profile_seq']: s for s in index['samples']}
    q.need(len(samples) == len(index['samples']), 'Duplicate indexed profile sequence')
    profiles, markers, matches = [], [], []
    request_no, previous_seq, armed = 0, 0, 0
    marker_re = re.compile(r'^strata mtp hidden capture: sample=(\d+) profile_seq=(\d+) cell=(\d+) rows=8 bytes_per_tensor=262144$')
    for line in Path(log_path).read_text().splitlines():
        if line.startswith('strata mtp hidden capture: armed '):
            armed += 1
        elif line.startswith('strata mtp hidden capture: '):
            marker = marker_re.fullmatch(line)
            q.need(marker is not None, 'Malformed native capture completion record')
            markers.append(tuple(map(int, marker.groups())))
        elif phase.PREFIX in line:
            q.need(line.startswith(phase.PREFIX), 'MTP profile record framing is not intact')
            profile = json.loads(line[len(phase.PREFIX):])
            phase.validate(profile)
            q.need(profile['seq'] == previous_seq + 1, 'MTP profile sequence is missing or repeated')
            previous_seq = profile['seq']
            q.need(profile['sample_policy'] == policy and profile['device'] == manifest['device'] and
                   profile['group'] == 8, 'Native profile does not match capture geometry/policy')
            profiles.append(profile)
        elif q.SUMMARY_RE.match(line):
            q.need(request_no < len(rows), 'Extra native request summary in capture log')
            row = rows[request_no]
            q.need(line == row['stderr_summary'].rstrip('\n'), 'Capture log/request summary mismatch')
            eligible = [p for p in profiles if p['full_groups'] > 0]
            marker_by_seq = {m[1]: m for m in markers}
            q.need(len(marker_by_seq) == len(markers) == len(eligible) and
                   set(marker_by_seq) == {p['seq'] for p in eligible}, 'Missing/extra capture completion witness')
            for profile in eligible:
                seq = profile['seq']
                q.need(seq in samples, 'Native sample has no indexed tensor pair')
                sample = samples[seq]
                q.need(marker_by_seq[seq] == (sample['sample'], seq, sample['sample_cell']),
                       'Native completion/index identity mismatch')
                for capture_key, profile_key in (('cell0', 'cell0'), ('callback_rows', 'rows'),
                        ('first_needed', 'first_needed'), ('sample_cell', 'sample_cell'), ('sample_rows', 'sample_rows'),
                        ('written_rows', 'written_rows'), ('skipped_rows', 'skipped_rows'), ('per_group_sync', 'per_group_sync')):
                    q.need(sample[capture_key] == profile[profile_key], 'Capture/profile mismatch: ' + capture_key)
                q.need(sample['prompt_rows'] == row['prompt'] and sample['sample_cell'] + 8 <= row['prompt'] - 1 and
                       sample['cell0'] + sample['callback_rows'] <= row['prompt'] - 1,
                       'Capture sample does not belong to the fixed prompt')
                expected_first = row['prompt'] - sample['window'] - 64 if sample['window'] > 0 else 0
                q.need(sample['first_needed'] == expected_first, 'Capture skip frontier differs from prompt/window')
                matches.append({'sample': sample['sample'], 'profile_seq': seq, 'case': row['case'],
                                'input_sha256': row['input_sha256'], 'prompt_rows': row['prompt'],
                                'sample_cell': sample['sample_cell'], 'sample_rows': 8})
            profiles, markers = [], []
            request_no += 1
    q.need(armed == 1 and request_no == len(rows) and not profiles and not markers,
           'Capture log does not end at complete request boundaries')
    q.need(len(matches) == len(samples) and {m['sample'] for m in matches} == set(range(len(samples))),
           'Indexed sample was not bound to exactly one native request')
    return matches

def trajectory_compare(a, b):
    for key in ('case', 'input_sha256', 'tokens', 'finish', 'prompt', 'reused', 'read_n', 'accept', 'offered'):
        q.need(a[key] == b[key], 'Diagnostic trajectory mismatch: ' + key)
    return {'case': a['case'], 'trajectory_compared': True, 'committed_state_compared': False}

class Telemetry:
    def __init__(self, out):
        self.stop = threading.Event()
        self.paths = {}
        for p in sorted(Path('/sys/class/drm').glob('card[0-9]*/device/gpu_busy_percent')):
            dev = p.parent
            bdf = dev.resolve().name
            sensors = {'gpu_busy_percent': str(p)}
            for key, pattern in [('sclk_hz', 'hwmon/hwmon*/freq1_input'), ('mclk_hz', 'hwmon/hwmon*/freq2_input'),
                                 ('power_uw', 'hwmon/hwmon*/power1_average'), ('temperature_mc', 'hwmon/hwmon*/temp1_input')]:
                candidates = list(dev.glob(pattern))
                sensors[key] = str(candidates[0]) if len(candidates) == 1 else None
            self.paths[bdf] = sensors
        q.need(len(self.paths) == 4, 'Expected four gfx906 utilization sensor groups')
        q.dump(out / 'gpu-sensors.private.json', {'clock_domain': 'CLOCK_MONOTONIC', 'target_period_ms': 20,
             'sensors': self.paths, 'scope': 'sampled sysfs readbacks, not hardware-counter occupancy'})
        self.file = (out / 'gpu-samples.private.jsonl').open('x')
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        while not self.stop.is_set():
            row = {'begin_ns': time.monotonic_ns(), 'devices': {}}
            for bdf, sensors in self.paths.items():
                values = {}
                for key, name in sensors.items():
                    try:
                        values[key] = int(Path(name).read_text()) if name else None
                    except (OSError, ValueError):
                        values[key] = None
                row['devices'][bdf] = values
            row['end_ns'] = time.monotonic_ns()
            self.file.write(json.dumps(row, separators=(',', ':')) + '\n')
            self.stop.wait(max(0, .02 - (row['end_ns'] - row['begin_ns']) / 1e9))

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join(timeout=10)
        q.need(not self.thread.is_alive(), 'Telemetry sampler did not stop')
        self.file.close()

def run(a):
    out = Path(a.out).resolve()
    q.need(not out.exists(), 'Refusing to overwrite profile evidence')
    q.need(q.sha(a.config) == a.config_sha256, 'Actual R1 configuration binding changed')
    cfg = json.loads(Path(a.config).read_text())
    plan = json.loads(Path(a.plan).read_text())
    fixture = json.loads(Path(a.fixtures).read_text())
    q.need(len(plan['arms']) >= 2, 'Need original R1 and diagnostic reference/candidate')
    q.need(len({arm['name'] for arm in plan['arms']}) == len(plan['arms']), 'Duplicate arm names')
    validate_capture_plan(cfg, plan)
    capture_tools = ({str(path.relative_to(ROOT)): q.sha(path) for path in
                     (EXPORT_HELPER, Path(hidden.__file__), Path(phase.__file__))}
                     if any(capture_enabled(arm) for arm in plan['arms']) else {})
    for arm in plan['arms']:
        q.need(re.fullmatch('[A-Za-z0-9_-]+', arm['name']), 'Unsafe arm name')
        q.need(re.fullmatch('[0-9a-f]{40}', arm['source_commit']), 'Full source identity required')
        q.need(q.sha(arm['binary']) == arm['elf_sha256'], 'Frozen profile ELF mismatch')
    for n in plan['cold']:
        q.need(q.ids_sha(fixture[str(n)]['ids']) == fixture[str(n)]['sha256'], 'Frozen token IDs changed')
    q.need('--prefill-pipe' in cfg['args'] and cfg['args'][cfg['args'].index('--prefill-pipe') + 1] == '512',
           'Profile must retain qualified startup pipe512')
    q.need(cfg['args'][cfg['args'].index('--prompt-cache') + 1] == '0', 'Profile must retain production cache0')
    name = os.environ.get('QWEN4_LAB_NAME')
    q.need(name and re.fullmatch('qwen4-prefill-frontier-[0-9]+', name), 'Admitted outer lease required')
    out.mkdir()
    identity = {'schema': 1, 'scope': 'diagnostic-only; no clean E2E claim', 'config_sha256': a.config_sha256,
                'fixture_sha256': q.sha(a.fixtures), 'plan_sha256': q.sha(a.plan), 'plan': plan,
                'driver_sha256': q.sha(__file__), 'native_driver_sha256': q.sha(q.__file__),
                'image': q.IMAGE, 'args': cfg['args'], 'per_request_pipe': None}
    if capture_tools:
        identity['capture_tools_sha256'] = capture_tools
    q.dump(out / 'identity.private.json', identity)
    reference = None
    state_reference = None
    state_reference_identity = None
    summaries = []
    with Telemetry(out):
        for arm in plan['arms']:
            armout = out / arm['name']
            armout.mkdir()
            env, args, state_mode = resolve_arm(cfg, arm)
            capture_binding = prepare_capture_bind(armout) if capture_enabled(arm) else None
            if capture_binding:
                env[CAPTURE_ENV] = CAPTURE_LEAF
            owner = uuid.uuid4().hex
            cmd = ['docker', 'run', '--rm', '--init', '-i', '--name', name,
                   '--label', 'qwen4.prefill.frontier=owned', '--label', 'qwen4.qualification.owner=' + owner,
                   '--pull', 'never', '--network', 'none', '--device=/dev/kfd', '--device=/dev/dri', '--group-add=video',
                   '--ipc=host', '--ulimit', 'memlock=-1:-1', '-v', str(Path(arm['binary']).resolve()) + ':/qualified-strata:ro']
            if capture_binding:
                cmd += ['-v', capture_binding['root'] + ':' + CAPTURE_ROOT + ':rw']
            for value in a.mount:
                p = Path(value).absolute()
                q.need(p.is_dir() and ':' not in str(p), 'Expected an explicit model directory')
                cmd += ['-v', str(p) + ':' + str(p) + ':ro']
            for key, value in sorted(env.items()):
                cmd += ['-e', key + '=' + str(value)]
            cmd += ['--entrypoint', '/qualified-strata', q.IMAGE, '--serve', *args]
            resolved = {'env': env, 'cmd': cmd, 'state_mode': state_mode,
                        'cache_overrides': q.CACHE_ARGS if state_mode else {}}
            if capture_binding:
                resolved['mtp_hidden_capture'] = capture_binding
            q.dump(armout / 'resolved.private.json', resolved)
            native = q.Native(cmd, name, owner, armout / 'native.private.log', 1800)
            rows = []
            capture_index = None
            ok = False
            try:
                native.ready(300)
                q.need(float(native.info.get('prefill_pipe', -1)) == 512, 'Resolved startup pipe changed')
                for n in plan['cold']:
                    begin = time.monotonic_ns()
                    row = native.request(fixture[str(n)]['ids'], plan.get('cap', 32), 0, None, 'cold/' + str(n), state_mode, 360)
                    row.update(host_begin_ns=begin, host_end_ns=time.monotonic_ns())
                    q.need(row['reused'] == 0, 'Diagnostic input is not cold')
                    rows.append(row)
                    print(json.dumps({'arm': arm['name'], 'n': n, 'pp_ms': row['pp_ms'], 'generated': row['generated'],
                                      'scope': 'DIAGNOSTIC'}), flush=True)
                if capture_binding:
                    # QUIT removes the owned --rm container. Transfer only the
                    # completed bounded leaf while it is still alive and idle.
                    exported = export_capture(native, capture_binding, arm['binary'])
                    q.dump(armout / 'capture-export.private.json', exported)
                    capture_index = hidden.index_capture(Path(capture_binding['leaf']))
                    q.dump(armout / 'capture-index.private.json', capture_index)
                ok = True
            finally:
                native.close(ok)
            q.dump(armout / 'requests.private.json', rows)
            current = {row['case']: row for row in rows}
            comparisons = []
            if reference is None:
                reference = current
            else:
                comparisons = [trajectory_compare(reference[k], current[k]) for k in reference]
            state_comparisons = []
            if state_mode:
                if state_reference is None:
                    state_reference = current
                    state_reference_identity = {k: arm[k] for k in ('name', 'source_commit', 'elf_sha256')}
                else:
                    state_comparisons = [q.compare(state_reference[k], current[k]) for k in state_reference]
                    exact = mtp.compare(state_reference, current, min_cold=32768)
                    q.dump(armout / 'mtp-exact.private.json', exact)
            summary = {'arm': arm['name'], 'info': native.info,
                       'state_mode': state_mode, 'cache_overrides': q.CACHE_ARGS if state_mode else {},
                       'rows': [q.compact(row) for row in rows], 'comparisons': comparisons,
                       'state_comparisons': state_comparisons}
            q.need(q.sha(arm['binary']) == arm['elf_sha256'], 'Profile ELF changed during run')
            if capture_binding:
                q.need(capture_index is not None and len(state_comparisons) == len(rows) > 0,
                       'Capture has no independent exact state comparison')
                q.need(all(c.get('committed_state_compared') is True for c in state_comparisons),
                       'Capture committed state gate was not exercised')
                q.need(all(q.sha(ROOT / path) == digest for path, digest in capture_tools.items()),
                       'Capture tools changed before evidence binding')
                matches = match_capture_log(capture_index, rows, armout / 'native.private.log',
                                            env['STRATA_MTP_PREFILL_PROFILE'])
                receipt = {'status': 'MTP_HIDDEN_CAPTURE_PARITY_PASS', 'scope': 'diagnostic only; no clean performance claim',
                           'source_commit': arm['source_commit'], 'elf_sha256': arm['elf_sha256'],
                           'run_identity_sha256': q.sha(out / 'identity.private.json'),
                           'state_control': state_reference_identity, 'state_comparisons': state_comparisons,
                           'resolved_sha256': q.sha(armout / 'resolved.private.json'),
                           'requests_sha256': q.sha(armout / 'requests.private.json'),
                           'native_log_sha256': q.sha(armout / 'native.private.log'),
                           'index_sha256': q.sha(armout / 'capture-index.private.json'),
                           'export_sha256': q.sha(armout / 'capture-export.private.json'),
                           'raw_mtp_comparison_sha256': q.sha(armout / 'mtp-exact.private.json'),
                           'capture_tools_sha256': capture_tools, 'samples': matches}
                q.dump(armout / 'capture-bound.private.json', receipt)
                summary['mtp_hidden_capture'] = {'status': receipt['status'], 'samples': len(matches),
                                                'receipt_sha256': q.sha(armout / 'capture-bound.private.json')}
            summaries.append(summary)
    q.need(q.sha(a.config) == a.config_sha256 and q.sha(a.plan) == identity['plan_sha256'], 'Profile inputs changed')
    q.need(all(q.sha(ROOT / path) == digest for path, digest in capture_tools.items()), 'Capture tools changed during run')
    q.need(sum(bool(s['state_comparisons']) for s in summaries) >= 1, 'No independent owner/MTP state comparison')
    q.dump(out / 'summary.private.json', {'status': 'PASS',
                                       'scope': 'trajectory across all arms; exact owner/MTP among declared state arms',
                                       'identity': identity, 'arms': summaries})
    print('DIAGNOSTIC_PARITY_PASS', flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('config', 'config-sha256', 'fixtures', 'plan', 'out'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--mount', action='append', required=True)
    run(p.parse_args())
