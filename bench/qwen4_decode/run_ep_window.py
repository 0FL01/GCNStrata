#!/usr/bin/env python3
"""Hash-bound actual-window EP graph bench. Device runs require the root's installed lease.

No service control or implicit GPU lease. The timed component omits the rest of
the verifier; a speedup here is neither model TG nor a capacity qualification.
"""
import argparse
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import stat
import statistics
import subprocess
import time
import uuid

from capture import read_capture

MODES = ('ep2pp4', 'ep2pp2', 'ep4')
TRANSPORTS = ('dma', 'scatter')
SCOPE = 'Forty sequential actual routed operators; router/shared computation/dense/HC/GDN/QSA/head/commit omitted'


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def path_arg(value):
    path = Path(value)
    need(path.is_absolute() and '..' not in path.parts and ':' not in str(path) and
         '\n' not in str(path) and ',' not in str(path), 'Absolute bind-safe single path required')
    return path


def locks(plan_path, expected_sha):
    need(sha(plan_path) == expected_sha, 'Installed lease plan hash differs')
    plan = json.loads(Path(plan_path).read_text())
    need(plan.get('schema') == 'qwen4.ep-window.lease.v1', 'Installed EP lease plan schema differs')
    base = path_arg(plan['base']).resolve(strict=True)
    need(Path.cwd().resolve() == base, 'EP job must run in its admitted campaign base')
    binding_path = base / 'binding.private.json'
    binding = json.loads(binding_path.read_text())
    expected = plan['identity']
    need(set(expected) == {'source_commit', 'elf_sha256', 'config_sha256'} and
         re.fullmatch('[0-9a-f]{40}', expected['source_commit']) and
         all(re.fullmatch('[0-9a-f]{64}', expected[k]) for k in ('elf_sha256', 'config_sha256')),
         'Declared selected source/ELF/config identity required')
    need(binding['status'] == plan['binding_status'] and sha(base / 'lease.sh') == binding['lease_sha256'],
         'Current campaign selected binding/lease script differs')
    need(all(binding['identity'].get(k) == v for k, v in expected.items()) and
         len(binding['selected_pins']) >= 3 and expected['elf_sha256'] in binding['selected_pins'].values() and
         expected['config_sha256'] in binding['selected_pins'].values(), 'Current campaign selected production identity/pins differ')
    rows = plan['locks']
    need(len(rows) == 2 and {x['fd'] for x in rows} == {8, 9}, 'Both inherited installed lock descriptors required')
    result = []
    for row in rows:
        current, installed = os.fstat(row['fd']), path_arg(row['path']).stat()
        need((current.st_dev, current.st_ino) == (installed.st_dev, installed.st_ino), 'Inherited installed lock inode differs')
        info = Path('/proc/self/fdinfo/' + str(row['fd'])).read_text()
        need(re.search(r'^lock:\s+\d+:\s+FLOCK\s+ADVISORY\s+WRITE\s+', info, re.M), 'Installed exclusive flock not held')
        result.append({'fd': row['fd'], 'path': row['path'], 'device': current.st_dev, 'inode': current.st_ino})
    name = os.environ.get('QWEN4_LAB_NAME', '')
    need(re.fullmatch(r'qwen4-prefill-frontier-[A-Za-z0-9_.-]+', name), 'Current admitted lease name required')
    return name, result, sha(binding_path)


def stat_identity(path):
    s = path.lstat()
    need(stat.S_ISREG(s.st_mode), 'Regular non-symlink target file required')
    return {'path': str(path), 'device': s.st_dev, 'inode': s.st_ino, 'bytes': s.st_size,
            'mtime_ns': s.st_mtime_ns, 'ctime_ns': s.st_ctime_ns}


def kfd_pids(root=Path('/sys/class/kfd/kfd/proc')):
    # This installed sysfs observer is readable by the campaign user. Missing
    # paths, permissions and unknown entries fail closed; fuser can be blind to
    # other host users and is deliberately not an empty-context oracle here.
    need(stat.S_ISDIR(root.stat().st_mode), 'KFD process observer is not a directory')
    names = sorted(p.name for p in root.iterdir())
    need(all(re.fullmatch('[0-9]+', name) for name in names), 'Unknown KFD process observer entry')
    return names


def require_kfd_empty():
    pids = kfd_pids()
    need(not pids, 'KFD holders before arm; refusing launch without killing any process: ' + ','.join(pids))
    return {'status': 'EMPTY', 'observer': '/sys/class/kfd/kfd/proc'}


def wait_kfd_empty(timeout=45):
    start = time.monotonic()
    observed = set()
    while True:
        pids = kfd_pids()
        observed.update(pids)
        if not pids:
            return {'status': 'EMPTY', 'observer': '/sys/class/kfd/kfd/proc',
                    'drained_pids': sorted(observed), 'wait_seconds': time.monotonic() - start}
        need(time.monotonic() - start < timeout,
             'KFD holders remain after owned cleanup; refusing next arm: ' + ','.join(pids))
        time.sleep(0.5)


def pin_target(a):
    name, held, binding_sha256 = locks(a.lease_plan, a.lease_plan_sha256)
    before_kfd = require_kfd_empty()
    target, out = path_arg(a.target), path_arg(a.out)
    need(not out.exists(), 'Fresh target witness path required')
    before = stat_identity(target)
    need(before['bytes'] > 1 << 30, 'Full derived target GGUF required')
    begin = time.monotonic()
    with target.open('rb') as f:
        need(f.read(4) == b'GGUF', 'Target is not GGUF')
    full_hash = sha(target)
    need(before == stat_identity(target), 'Target changed during full-file hash')
    after_name, after_held, after_binding = locks(a.lease_plan, a.lease_plan_sha256)
    need((name, held, binding_sha256) == (after_name, after_held, after_binding), 'Lease binding changed during full target hash')
    after_kfd = require_kfd_empty()
    out.parent.mkdir(parents=True, exist_ok=True)
    record = {'status': 'FULL_TARGET_SHA256_PINNED', **before, 'sha256': full_hash,
              'elapsed_seconds': time.monotonic() - begin, 'lease_name': name, 'inherited_locks': held,
              'lease_plan_sha256': a.lease_plan_sha256, 'lease_binding_sha256': binding_sha256, 'driver_sha256': sha(__file__),
              'gpu_execution': False, 'kfd_before': before_kfd, 'kfd_after': after_kfd,
              'scope': 'Fresh hash of current target bytes in this paused lease, not a historical provenance assertion'}
    dump(out, record)
    print(json.dumps(record), flush=True)


def read_target_pin(path, target, lease_name, plan_sha256, binding_sha256):
    pin = json.loads(Path(path).read_text())
    need(pin.get('status') == 'FULL_TARGET_SHA256_PINNED' and re.fullmatch('[0-9a-f]{64}', pin.get('sha256', '')),
         'Full target hash witness required')
    need(all(pin.get(k) == v for k, v in stat_identity(target).items()), 'Target differs from the full-hash witness stat/inode')
    need(pin.get('lease_name') == lease_name and pin.get('lease_plan_sha256') == plan_sha256 and
         pin.get('lease_binding_sha256') == binding_sha256,
         'Target hash witness belongs to another lease name/plan')
    return {'path': str(path), 'receipt_sha256': sha(path), 'witness': pin,
            'revalidation': 'Regular non-symlink path/device/inode/size/mtime/ctime and current lease name/plan; full bytes hashed once in this paused lease'}


def load_windows(capture_dir, expected_source, expected_elf, width):
    """Fail closed on incomplete/duplicate/mixed windows, before any GPU launch."""
    capture_dir = path_arg(capture_dir).resolve(strict=True)
    summary_path, index_path = capture_dir / 'summary.private.json', capture_dir / 'capture-index.private.json'
    summary = json.loads(summary_path.read_text())
    identity = summary['identity']
    need(summary['status'] == 'PASS_NATIVE_DIAGNOSTIC' and identity['mode'] == 'capture' and
         identity['source_commit'] == expected_source and identity['elf_sha256'] == expected_elf,
         'Actual capture source/ELF/completion differs')
    need(identity['expected_pipeline_windows'] == 0 and len(identity['indices']) == 1,
         'Single-request PW0 actual capture required')
    cmd = identity['cmd']
    need(cmd.count('--native') == 1 and cmd.count('--native-dense-gguf') == 1, 'Actual native target arguments required')
    target = cmd[cmd.index('--native') + 1]
    need(target == cmd[cmd.index('--native-dense-gguf') + 1], 'Captured native/dense target differs')
    path_arg(target)
    index = json.loads(index_path.read_text())
    need(len(index['frames']) == 80, 'Exactly two complete 40-layer actual windows required')
    buckets, paths = collections.defaultdict(dict), set()
    request = None
    for row in index['frames']:
        path = path_arg(row['path']).resolve(strict=True)
        need(path.is_relative_to(capture_dir / 'capture') and path not in paths, 'Foreign/duplicate capture path')
        paths.add(path)
        frame = read_capture(path)
        meta = frame['meta']
        need(frame['sha256'] == row['sha256'] and all(row[k] == v for k, v in meta.items()), 'Capture hash/metadata differs')
        need(meta['T'] == width and meta['device'] == meta['layer'] // 10 and meta['flags'] & (1 << 16),
             'Actual full-resident PP4 width/ownership differs')
        need(row['corpus_index'] == identity['indices'][0] and re.fullmatch('[0-9a-f]{64}', row['request_sha256']),
             'Actual request marker differs')
        if request is None:
            request = row['request_sha256']
        need(request == row['request_sha256'], 'Mixed actual requests')
        key = (meta['window'], meta['pos'])
        need(meta['layer'] not in buckets[key], 'Duplicate layer in actual window')
        buckets[key][meta['layer']] = frame
    need(len(buckets) == 2, 'Exactly two distinct actual windows required')
    windows = []
    for key, layers in sorted(buckets.items()):
        need(set(layers) == set(range(40)), 'Incomplete actual 40-layer window')
        ordered = [layers[l] for l in range(40)]
        need(all(f['arrays']['tokens'] == ordered[0]['arrays']['tokens'] for f in ordered), 'Mixed token rows within actual window')
        windows.append(ordered)
    need(windows[0][0]['meta']['window'] != windows[1][0]['meta']['window'] and
         windows[0][0]['meta']['pos'] != windows[1][0]['meta']['pos'], 'Distinct actual positions/windows required')
    for first, second in zip(*windows):
        need(first['meta']['flags'] == second['meta']['flags'], 'Second window changes capture-time combine branch')
        need(first['arrays']['x'] != second['arrays']['x'] and first['arrays']['output'] != second['arrays']['output'],
             'Every layer needs distinct actual activation/output for stale-epoch gate')
    origin = {'capture_dir': str(capture_dir), 'summary_sha256': sha(summary_path), 'index_sha256': sha(index_path),
              'source': expected_source, 'elf_sha256': expected_elf, 'T': width, 'request_sha256': request,
              'corpus_sha256': identity['corpus_sha256'], 'corpus_index': identity['indices'][0],
              'runtime_config_sha256': identity['runtime_config_sha256'], 'target': target,
              'drafter': identity['expected_drafter'], 'spec': identity['expected_spec'],
              'profile_scope': 'Captured source/config only; not asserted to be the currently selected production drafter'}
    return origin, windows


def route_model(frames, mode, transport):
    ep = 4 if mode == 'ep4' else 2
    # sizeof(EpPlan)=1568 at align16; return header is padded to 1792 at256.
    header_bytes = 1792
    input_bytes = useful_bytes = transfer_bytes = serial_unique = critical_unique = 0
    layers = []
    for f in frames:
        m, ids = f['meta'], f['arrays']['ids']
        owner = (0 if m['layer'] < 20 else 2) if mode == 'ep2pp2' else m['layer'] // 10
        owner_rank = owner % ep
        unique = set(ids)
        counts = [sum(e % ep == r for e in ids) for r in range(ep)]
        loads = [sum(e % ep == r for e in unique) for r in range(ep)]
        serial_unique += len(unique)
        critical_unique += max(loads)
        input_bytes += (ep - 1) * (m['T'] * m['N'] // 32 * 36 + m['T'] * m['K'] * 4)
        useful = (len(ids) - counts[owner_rank]) * m['N'] * 4
        useful_bytes += useful
        transfer_bytes += ((ep - 1) * (header_bytes + len(ids) * m['N'] * 4)) if transport == 'dma' else useful
        layers.append({'layer': m['layer'], 'owner': owner, 'unique': len(unique), 'unique_by_rank': loads,
                       'contributions_by_rank': counts})
    transitions = 1 if mode == 'ep2pp2' else 3
    return {'scope': 'Placement and byte model, not measured performance. Uniform unique-expert weight cost proxy only.',
            'mode': mode, 'transport': transport, 'input_payload_bytes': input_bytes,
            'actual_return_bytes': useful_bytes, 'transferred_return_bytes': transfer_bytes,
            'serial_unique_sum': serial_unique, 'critical_unique_sum': critical_unique,
            'ideal_unique_weight_ratio': serial_unique / critical_unique,
            'wait_kernels_per_window': 80 * (ep - 1) + transitions + 1,
            'signal_kernels_per_window': 80 * (ep - 1) + transitions + 1,
            'host_graph_launches_per_window': 4, 'host_calls_per_layer': 0, 'layers': layers}


def prepare_index(a, out):
    origin, windows = load_windows(a.capture_dir, a.capture_source, a.capture_elf, a.width)
    records = []
    for i, frames in enumerate(windows):
        path = out / ('window-' + str(i) + '.list')
        path.write_text(''.join(f['path'] + '\n' for f in frames))
        records.append({'list_path': str(path), 'list_sha256': sha(path),
                        'window': frames[0]['meta']['window'], 'position': frames[0]['meta']['pos'],
                        'tokens': list(frames[0]['arrays']['tokens']),
                        'frames': [{k: f[k] for k in ('path', 'sha256', 'bytes', 'meta')} for f in frames]})
    record = {'status': 'TWO_ACTUAL_COMPLETE_WINDOWS_VALIDATED', 'origin': origin, 'windows': records,
              'stale_epoch_gate': 'Second actual X/output differs in every layer, with unchanged combine branch',
              'selection': 'The two bounded capture windows in order; no route/load/latency selection',
              'model': [route_model(windows[0], mode, transport) for mode in MODES for transport in TRANSPORTS],
              'scope': SCOPE, 'context350000_qualified': False}
    dump(out / 'index.private.json', record)
    return record


def cleanup(name, owner):
    probe = subprocess.run(['docker', 'inspect', name], capture_output=True, text=True, timeout=15)
    if probe.returncode:
        need(any(s in probe.stderr.lower() for s in ('no such object', 'no such container')),
             'Cannot inspect EP owned cleanup state: ' + probe.stderr[-1000:])
        return {'status': 'ABSENT'}
    item = json.loads(probe.stdout)[0]
    labels = item['Config'].get('Labels') or {}
    need(item.get('Name') == '/' + name and re.fullmatch('[0-9a-f]{64}', item.get('Id', '')) and
         labels.get('qwen4.ep.window.owner') == owner and labels.get('qwen4.qualification.owner') == owner and
         labels.get('qwen4.prefill.frontier') == 'owned', 'Container ownership changed; refusing cleanup')
    if item.get('State', {}).get('Running'):
        subprocess.run(['docker', 'stop', '--time', '5', item['Id']], check=True, timeout=15)
    removed = subprocess.run(['docker', 'rm', item['Id']], capture_output=True, text=True, timeout=15)
    need(removed.returncode == 0 or any(s in removed.stderr.lower() for s in ('no such object', 'no such container')),
         'Owned EP container removal failed')
    return {'status': 'REMOVED', 'container_id': item['Id']}


def parse_native(path, mode, transport, iterations, index):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.startswith('{')]
    need(rows and rows[-1] == {'kind': 'closure', 'status': 'PASS', 'actual_layers': 40,
                              'canonical_contributions': True, 'whole_window_device_coordination': True,
                              'distinct_actual_window_transition': True}, 'Native complete-window closure missing')
    transitions = [r for r in rows if r['kind'] == 'epoch_transition']
    need(len(transitions) == 1 and transitions[0]['status'] == 'PASS' and transitions[0]['same_graphs_allocations'] and
         transitions[0]['restored_before_timing'] and transitions[0]['distinct_actual_layers'] == 40,
         'Native second-epoch gate missing')
    candidate = mode + '_' + transport
    scope = [r for r in rows if r['kind'] == 'scope']
    need(len(scope) == 1 and scope[0]['T'] == index['origin']['T'] and
         scope[0]['position'] == index['windows'][0]['position'] and scope[0]['context350000_qualified'] is False,
         'Native component scope/actual width differs')
    parity = [r for r in rows if r['kind'] == 'parity']
    need(len(parity) == 8, 'Native initial/second/restore/final parity gates missing')
    positions = [w['position'] for w in index['windows']]
    for arm in ('reference_pp4', candidate):
        arm_rows = [r for r in parity if r['arm'] == arm]
        need([r['position'] for r in arm_rows] == [positions[0], positions[1], positions[0], positions[0]],
             'Native actual-window transition order differs')
        need(all(r['runtime_output_exact'] and r['guards'] and (arm == 'reference_pp4' or r['contributions_reference_exact'])
                 for r in arm_rows), 'Native output/contribution exact gate differs')
        need([r['epoch'] for r in arm_rows[:3]] == [1, 2, 3], 'Native reused-graph epoch sequence differs')
        need(arm_rows[-1]['epoch'] == 8 + 4 * iterations and
             all(r['output_words'] == 40 * index['origin']['T'] * 2048 and
                 r['contribution_words'] == 40 * index['origin']['T'] * 8 * 2048 for r in arm_rows),
             'Native final epoch/comparison extent differs')
    chains = [r for r in rows if r['kind'] == 'chain']
    need(len(chains) == 2 and all(r['host_launches_per_window'] == 4 and r['host_launches_per_layer'] == 0 and r['layers'] == 40
                                for r in chains), 'Whole-window launch scope differs')
    candidate_chain = next(r for r in chains if r['arm'] == candidate)
    capacity = [r for r in rows if r['kind'] == 'capacity']
    need(len(capacity) == 8 and {(r['point'], r['device']) for r in capacity} ==
         {(point, d) for point in ('before', 'after') for d in range(4)} and
         all(r['free_bytes'] >= 768 << 20 and r['total_bytes'] > r['free_bytes'] and
             r['context350000_qualified'] is False for r in capacity), 'Resident component capacity/reserve gate differs')
    model = next(m for m in index['model'] if m['mode'] == mode and m['transport'] == transport)
    need(all(candidate_chain[k] == model[k] for k in ('input_payload_bytes', 'actual_return_bytes', 'transferred_return_bytes')),
         'Measured chain transfer allocation differs from CPU model')
    timings = [r for r in rows if r['kind'] == 'timing']
    need(len(timings) == 8, 'ABBA timing matrix incomplete')
    result = {}
    for arm in ('reference_pp4', candidate):
        arm_rows = [r for r in timings if r['arm'] == arm]
        need(len(arm_rows) == 4 and [r['round'] for r in arm_rows] == list(range(4)) and
             all(r['iterations'] == iterations for r in arm_rows), 'ABBA rounds/counts differ')
        need([r['first'] for r in arm_rows] == ([True, False, False, True] if arm == 'reference_pp4' else [False, True, True, False]),
             'Paired ABBA order differs')
        need(all(math.isfinite(r[k]) and r[k] > 0 for r in arm_rows for k in ('gpu_median_us', 'wall_median_us', 'gpu_min_us', 'gpu_max_us')),
             'Nonfinite or nonpositive native timing')
        result[arm] = {key: statistics.median(r[key] for r in arm_rows) for key in ('gpu_median_us', 'wall_median_us')}
    return {'status': 'PASS_COMPONENT_ONLY', 'chains': chains, 'capacity': capacity, 'epoch_transition': transitions[0], 'timings': timings,
            'summary': result, 'gpu_component_ratio': result['reference_pp4']['gpu_median_us'] / result[candidate]['gpu_median_us'],
            'wall_component_ratio': result['reference_pp4']['wall_median_us'] / result[candidate]['wall_median_us'],
            'scope': SCOPE, 'model_tg_measured': False, 'context350000_qualified': False}


def run(a):
    name, held, binding_sha256 = locks(a.lease_plan, a.lease_plan_sha256)
    need(re.fullmatch(r'sha256:[0-9a-f]{64}', a.image), 'Pinned runtime image required')
    need(re.fullmatch('[0-9a-f]{40}', a.source), 'Full benchmark source commit required')
    need(1 <= a.iterations <= 100 and 30 <= a.timeout <= 900, 'Bounded runtime required')
    binary, target, out = map(path_arg, (a.binary, a.target, a.out))
    build = json.loads(Path(a.build_receipt).read_text())
    need(build['status'] == 'COMPILE_LINK_PASS' and build['source'] == a.source and sha(binary) == build['elf_sha256'],
         'Benchmark build source/ELF differs')
    witness = read_target_pin(path_arg(a.target_pin), target, name, a.lease_plan_sha256, binding_sha256)
    out.mkdir(parents=True, exist_ok=False)
    index = prepare_index(a, out)
    need(str(target) == index['origin']['target'], 'Benchmark target differs from actual capture target')
    env = {'ROCR_VISIBLE_DEVICES': '0,1,2,3', 'DO_NOT_TRACK': '1', 'STRATA_DISABLE_TELEMETRY': '1'}
    record = {'status': 'RUNNING', 'source': a.source, 'build_receipt_sha256': sha(a.build_receipt), 'elf_sha256': sha(binary),
              'driver_sha256': sha(__file__), 'capture_reader_sha256': sha(Path(__file__).with_name('capture.py')),
              'index_sha256': sha(out / 'index.private.json'), 'target_pin': witness, 'image': a.image, 'env': env,
              'lease_name': name, 'inherited_locks': held, 'lease_plan_sha256': a.lease_plan_sha256,
              'lease_binding_sha256': binding_sha256,
              'scope': SCOPE, 'production_changed': False, 'arms': []}
    receipt = out / 'result.private.json'
    dump(receipt, record)
    previous = {}
    def interrupted(sig, _frame):
        raise RuntimeError('EP benchmark interrupted by signal %d' % sig)
    for sig in (signal.SIGINT, signal.SIGTERM):
        previous[sig] = signal.signal(sig, interrupted)
    try:
        for mode, transport in a.arms:
            current_name, current_held, current_binding = locks(a.lease_plan, a.lease_plan_sha256)
            need((name, held, binding_sha256) == (current_name, current_held, current_binding), 'Campaign lease binding changed between arms')
            read_target_pin(path_arg(a.target_pin), target, name, a.lease_plan_sha256, binding_sha256)
            before_kfd = require_kfd_empty()
            owner = uuid.uuid4().hex
            cmd = ['docker', 'run', '--rm', '--name', name, '--pull', 'never', '--network', 'none',
                   '--device=/dev/kfd', '--device=/dev/dri', '--group-add=video', '--ipc=host', '--ulimit', 'memlock=-1:-1',
                   '--label', 'qwen4.ep.window.owner=' + owner, '--label', 'qwen4.qualification.owner=' + owner,
                   '--label', 'qwen4.prefill.frontier=owned', '-v', str(binary) + ':/ep-window-benchmark:ro',
                   '-v', str(target) + ':' + str(target) + ':ro', '-v', str(path_arg(a.capture_dir)) + ':' + str(path_arg(a.capture_dir)) + ':ro',
                   '-v', str(out) + ':' + str(out) + ':ro']
            for key, value in env.items():
                cmd += ['-e', key + '=' + value]
            cmd += ['--entrypoint', '/ep-window-benchmark', a.image, str(target),
                    index['windows'][0]['list_path'], index['windows'][1]['list_path'], mode, transport, str(a.iterations)]
            item = {'mode': mode, 'transport': transport, 'owner': owner, 'command': cmd,
                    'kfd_before': before_kfd, 'status': 'RUNNING'}
            record['arms'].append(item)
            dump(receipt, record)
            log_path = out / (mode + '-' + transport + '.log')
            begin = time.monotonic()
            try:
                with log_path.open('wb') as log:
                    proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=a.timeout)
                item.update(returncode=proc.returncode, elapsed_seconds=time.monotonic() - begin)
            finally:
                for sig in previous:
                    signal.signal(sig, signal.SIG_IGN)
                try:
                    item['cleanup'] = cleanup(name, owner)
                    item['kfd_after'] = wait_kfd_empty()
                finally:
                    for sig in previous:
                        signal.signal(sig, interrupted)
            item['log_sha256'] = sha(log_path)
            need(proc.returncode == 0, 'Native EP benchmark failed: ' + str(log_path))
            item.update(parse_native(log_path, mode, transport, a.iterations, index))
            dump(receipt, record)
            print(json.dumps({k: item[k] for k in ('mode', 'transport', 'status', 'gpu_component_ratio', 'wall_component_ratio')}), flush=True)
        record['status'] = 'PASS_COMPONENT_MATRIX'
    except BaseException as exc:
        record.update(status='FAIL', error=str(exc))
        raise
    finally:
        dump(receipt, record)
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def arms_arg(text):
    arms = [tuple(x.split(':')) for x in text.split(',')]
    need(1 <= len(arms) <= 6 and len(set(arms)) == len(arms) and
         all(len(x) == 2 and x[0] in MODES and x[1] in TRANSPORTS for x in arms), 'Invalid bounded mode:transport arms')
    return arms


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    pin = sub.add_parser('pin-target')
    prepare = sub.add_parser('index')
    runtime = sub.add_parser('run')
    for q in (pin, runtime):
        q.add_argument('--lease-plan', required=True)
        q.add_argument('--lease-plan-sha256', required=True)
        q.add_argument('--target', required=True)
    for q in (prepare, runtime):
        q.add_argument('--capture-dir', required=True)
        q.add_argument('--capture-source', required=True)
        q.add_argument('--capture-elf', required=True)
        q.add_argument('--width', type=int, choices=(1, 2, 4, 8), required=True)
    for q in (pin, prepare, runtime):
        q.add_argument('--out', required=True)
    runtime.add_argument('--binary', required=True)
    runtime.add_argument('--build-receipt', required=True)
    runtime.add_argument('--source', required=True)
    runtime.add_argument('--image', required=True)
    runtime.add_argument('--target-pin', required=True)
    runtime.add_argument('--arms', type=arms_arg, default=arms_arg('ep2pp4:dma,ep2pp4:scatter,ep4:dma,ep4:scatter'))
    runtime.add_argument('--iterations', type=int, default=30)
    runtime.add_argument('--timeout', type=int, default=300)
    a = p.parse_args()
    if a.action == 'pin-target':
        pin_target(a)
    elif a.action == 'index':
        out = path_arg(a.out)
        out.mkdir(parents=True, exist_ok=False)
        prepare_index(a, out)
    else:
        run(a)


if __name__ == '__main__':
    main()
