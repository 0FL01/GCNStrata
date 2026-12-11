#!/usr/bin/env python3
"""Campaign-owned fixed32 e12/phase vision diagnostic; never selects production."""
from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import socket
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = Path('/home/radneon/strata-rd/qwen4-decode-frontier-20261209')
SELECTED = {'source_commit': 'e12e899feb9d40353267c149f2876946aa184e56',
            'elf_sha256': 'ae46a9d6372bee221386f938dc46f307a98de05d9615572ee2b55b408291d0b2',
            'config_sha256': '860168c06d5ca213d7853bf7291dfe827617c5cd00117364eead536f5f75b37a'}
PHASE = {'source_commit': '96d59d2632657e5e281116c37a8bf837dcfd568c',
         'elf_sha256': '53630831c0956da2bd10ab4e78a7d90582b2782001199be71ccb6a9f3e7b7707',
         'config_sha256': 'cb80b0b3c7beccfcd83fbe02f096ea2abdab24afe7e7bc4738d718f59ea54dfc'}
PROFILE = 'qwen4-expert-affine-w4a4-g16-decode-g32-prefill-v3'


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def admission(args):
    need(sha(args.plan) == args.plan_sha256, 'Immutable paired vision plan changed')
    plan = load(args.plan)
    need(plan['schema'] == 'qwen4.paired-red224-plan.v1' and plan['driver_sha256'] == sha(__file__), 'Driver/schema differs')
    base = Path(args.lease_plan).resolve().parent
    need(base == ROOT / 'selected-decode-r14', 'Fresh recovered-e12 campaign required')
    need(plan['selected_identity'] == SELECTED and plan['phase_identity'] == PHASE, 'Closed pair identities required')
    need(plan['lease_plan_sha256'] == args.lease_plan_sha256 == sha(args.lease_plan)
         and plan['binding_sha256'] == args.binding_sha256 == sha(base / 'binding.private.json'), 'Lease/binding changed')
    need(plan['pair_order'] == ['e12', 'phase'] and plan['history'] == 'fresh-process-no-preceding-inference'
         and plan['max_tokens'] == 32 and plan['physical_gpus'] == [0, 1, 2, 3]
         and plan['exclusive'] is True and plan['production_promotion'] is False, 'Bounded diagnostic scope differs')
    for path, expected in plan['pins'].items():
        need(sha(path) == expected, 'Pinned vision input differs: ' + path)
    binding, lease = load(base / 'binding.private.json'), load(args.lease_plan)
    need(binding['identity'] == lease['identity'] == SELECTED, 'Actual selected reference is not e12')
    prior = load(HERE / 'phase-v2-recovered.private.json')
    need(prior['status'] == 'FAILED_VISION_RESTORED_E12' and prior['candidate_qualified'] is False
         and prior['identity'] == SELECTED and prior['owner']['identity'] == PHASE
         and prior['owner_exit']['returncode'] == 1 and prior['healthy_loaded_idle'], 'Retained failed promotion differs')
    target = load(base / 'target-sha256.private.json')
    terminal = load(base / 'jobs/001-target-pin.result.json')
    need(target['status'] == 'FULL_TARGET_SHA256_PINNED'
         and target['lease_plan_sha256'] == plan['lease_plan_sha256']
         and target['lease_binding_sha256'] == plan['binding_sha256']
         and terminal['returncode'] == 0 and terminal['timed_out'] is False
         and terminal['cleanup_error'] is None, 'Current target pin incomplete')
    source = Path(target['path']).stat()
    need({k: getattr(source, v) for k, v in [('device', 'st_dev'), ('inode', 'st_ino'), ('bytes', 'st_size'),
         ('mtime_ns', 'st_mtime_ns'), ('ctime_ns', 'st_ctime_ns')]} ==
         {k: target[k] for k in ('device', 'inode', 'bytes', 'mtime_ns', 'ctime_ns')}, 'Same-lease target changed')
    manifests = {}
    for arm, identity in [('e12', SELECTED), ('phase', PHASE)]:
        root = HERE / arm
        manifest = load(root / 'manifest.private.json')
        need(manifest['schema'] == 'qwen4.vision-owned-arm.v1' and manifest['identity'] == identity
             and manifest['arm'] == arm and manifest['production_selected'] is False, 'Arm identity differs')
        need(sha(root / 'candidate.json') == identity['config_sha256']
             and sha(root / 'candidate.native') == identity['elf_sha256'], 'Exact config/ELF required')
        recipe = manifest['recipe']
        need(recipe['production']['source_commit'] == SELECTED['source_commit']
             and recipe['production']['binary']['sha256'] == SELECTED['elf_sha256']
             and recipe['production']['config']['sha256'] == SELECTED['config_sha256'], 'Arm references uninstalled phase')
        need(recipe['candidate']['numerical_transition']['kind'] == PROFILE
             and recipe['candidate']['environment_delta'] == ({} if arm == 'e12' else {'STRATA_Q4_W4A4': 'g16-g32pp'}),
             'Observed reference/phase delta differs')
        need(recipe['port'] == (18110 if arm == 'e12' else 18111), 'Owned endpoint differs')
        manifests[arm] = manifest
    e12, phase = load(HERE / 'e12/candidate.json'), load(HERE / 'phase/candidate.json')
    expected = copy.deepcopy(e12)
    need('STRATA_Q4_W4A4' not in expected['env'], 'Selected reference unexpectedly numerical')
    expected['env']['STRATA_Q4_W4A4'] = 'g16-g32pp'
    need(phase == expected, 'Pair changes more than the explicit phase control')
    return base, plan, manifests


PROBE_RUNNER = r'''import base64,hashlib,json,os,runpy,sys,tempfile
from pathlib import Path
p=json.loads(sys.stdin.buffer.read(1<<20));assert p['schema']=='qwen4.observed-red224-container.v1'
with tempfile.TemporaryDirectory(prefix='qwen4-red224-',dir='/tmp') as d:
 root=Path(d);(root/'harness').mkdir();out=root/'out'
 for name,record in p['files'].items():
  assert name in {'probe.py','red224.png','harness/protocol.py','harness/common.py'}
  raw=base64.b64decode(record['base64'],validate=True);assert hashlib.sha256(raw).hexdigest()==record['sha256']
  (root/name).write_bytes(raw)
 sys.argv=[str(root/'probe.py'),'--root',str(root),'--model',p['model'],'--out',str(out),'--base-url','http://127.0.0.1:8080']
 import contextlib,io
 with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
  try:runpy.run_path(str(root/'probe.py'),run_name='__main__');code=0
  except SystemExit as e:code=e.code
 records={}
 for f in sorted(out.iterdir()):
  assert f.is_file() and f.stat().st_size <= 10<<20
  raw=f.read_bytes();records[f.name]={'sha256':hashlib.sha256(raw).hexdigest(),'base64':base64.b64encode(raw).decode()}
 print(json.dumps({'exit_code':code,'files':records},sort_keys=True))
'''


def observe(C, manifest, cid, out):
    names = {'probe.py': HERE / 'vision_observed_probe.py', 'red224.png': HERE / 'red224.png',
             'harness/protocol.py': HERE / 'harness/protocol.py', 'harness/common.py': HERE / 'harness/common.py'}
    payload = {'schema': 'qwen4.observed-red224-container.v1', 'model': manifest['recipe']['production']['model'],
               'files': {name: {'sha256': sha(path), 'base64': base64.b64encode(path.read_bytes()).decode()}
                         for name, path in names.items()}}
    result = C.run(['docker', 'exec', '-i', cid, 'python3', '-B', '-c', PROBE_RUNNER],
                   input=json.dumps(payload).encode(), timeout=650)
    (out / 'probe-transport.stdout.private.log').write_bytes(result.stdout)
    (out / 'probe-transport.stderr.private.log').write_bytes(result.stderr)
    need(result.returncode == 0, 'Owned probe transport failed')
    captured = json.loads(result.stdout)
    allowed = {'health.private.json', 'request-body.json', 'metrics-before.private.json', 'response.sse',
               'response.private.json', 'metrics-after.private.json', 'observation.private.json',
               'result.private.json', 'error.private.json'}
    need(set(captured['files']) <= allowed, 'Unexpected probe evidence path')
    for name, record in captured['files'].items():
        raw = base64.b64decode(record['base64'], validate=True)
        need(hashlib.sha256(raw).hexdigest() == record['sha256'], 'Probe evidence transfer changed')
        with (out / name).open('xb') as f:
            f.write(raw)
    write(out / 'probe-transport.private.json', {'exit_code': captured['exit_code'],
          'files_sha256': {name: record['sha256'] for name, record in captured['files'].items()}})
    need(captured['exit_code'] in (0, 1), 'Owned vision probe infrastructure/accounting error')
    verdict = load(out / 'result.private.json')
    need(verdict['schema'] == 'qwen4.observed-red224.v1' and verdict['max_tokens'] == 32
         and verdict['status'] == ('PASS' if captured['exit_code'] == 0 else 'FAIL'), 'Probe verdict/exit differs')
    need(load(out / 'metrics-before.private.json')['totals']['requests'] == 0
         and verdict['observation']['reused_tokens'] == 0, 'Fresh process history differs')
    return verdict


def arm_run(C, N, arm, manifest, out):
    root = HERE / arm
    os.chdir(root)
    name = C.lease(root, manifest)
    p = manifest['recipe']['production']
    command = ['docker', 'compose', '--env-file', p['credential_env_file'], '--project-directory',
               p['project_directory'], '-p', name, '-f', str(root / 'candidate.compose.yaml')]
    resolved = C.run(command + ['config', '--format', 'json'], timeout=30)
    need(resolved.returncode == 0, 'Owned Compose configuration refused')
    C.effective_compose(C.data(resolved.stdout), name, manifest, root)
    del resolved  # Resolved credential values remain in memory only.
    with socket.socket() as reservation:
        reservation.bind(('127.0.0.1', manifest['recipe']['port']))
    cid = network_id = None
    attempted = False
    row = {'arm': arm, 'identity': manifest['identity'], 'status': 'STARTING', 'production_selected': False}
    try:
        attempted = True
        result = C.run(command + ['up', '-d', '--no-build', '--pull', 'never', 'strata'], timeout=120)
        (out / 'startup-command.private.log').write_bytes(result.stdout + result.stderr)
        need(result.returncode == 0, 'Owned startup failed')
        state = C.inspect('container', name)
        need(C.owned(state, name, manifest['packet_id']), 'Started container ownership differs')
        cid = state['Id']
        network = C.inspect('network', name + '_default')
        need(C.network_owned(network, name, manifest['packet_id']), 'Started network ownership differs')
        network_id = network['Id']
        deadline = time.monotonic() + 180
        while True:
            state = C.inspect('container', name)
            need(C.owned(state, name, manifest['packet_id'], cid) and state['State']['Running'], 'Owned endpoint exited/replaced')
            if state['State'].get('Health', {}).get('Status') == 'healthy':
                break
            need(time.monotonic() < deadline, 'Owned startup health deadline')
            time.sleep(1)
        before = C.snapshot(root, manifest, name, cid)
        write(out / 'binding-before.private.json', before)
        if arm == 'phase':
            logs = C.run(['docker', 'logs', cid], timeout=30)
            need(logs.returncode == 0, 'Phase startup unavailable')
            raw = logs.stdout + logs.stderr
            (out / 'phase-bank-startup.private.log').write_bytes(raw)
            banks = N.bank_witness(raw.decode(), N.resolved_implementation({'STRATA_Q4_W4A4': 'g16-g32pp'}))
            write(out / 'phase-banks.private.json', banks)
        row['verdict'] = observe(C, manifest, cid, out)
        after = C.snapshot(root, manifest, name, cid)
        write(out / 'binding-after.private.json', after)
        need(before == after, 'Native process/config changed during fixed request')
        row.update(status='COMPLETE', container_id=cid, network_id=network_id)
    except BaseException as exc:
        row.update(status='ERROR', error=repr(exc))
        raise
    finally:
        if attempted:
            try:
                row['diagnostics'] = C.retain_candidate_diagnostics(out, name, manifest, cid)
            except BaseException as exc:
                row['diagnostics'] = {'status': 'UNAVAILABLE', 'error': repr(exc)}
        try:
            if attempted:
                C.cleanup(name, manifest, cid, network_id)
            row['owned_cleanup'] = True
        except BaseException as exc:
            row.update(status='ERROR', owned_cleanup=False, cleanup_error=repr(exc))
            raise
        finally:
            write(out / 'arm.private.json', row)
    return row


def run(args):
    base, plan, manifests = admission(args)
    if args.check_only:
        print(json.dumps({'status': 'PASS_CPU_PAIRED_VISION_ADMISSION', 'pins': len(plan['pins']), 'gpu_execution': False}))
        return
    resources = module('vision_campaign_resources', HERE / 'campaign_resources.py')
    lease = resources.validate_lease(base, args.lease_plan, args.lease_plan_sha256)
    registry = resources.read_registry(base)
    need(os.environ.get('ROCR_VISIBLE_DEVICES') == '0,1,2,3' and len(registry['jobs']) == 1
         and registry['jobs'][0]['resources'] == {'gpus': [0, 1, 2, 3], 'exclusive': True, 'labels': []}
         and resources.is_descendant(os.getpid(), registry['jobs'][0]['pid'], registry['jobs'][0]['start_ticks']),
         'Inherited exclusive all-four worker required')
    need(re.fullmatch('[A-Za-z0-9_.-]+', args.name), 'Output name invalid')
    out = base / args.name
    out.mkdir(mode=0o700)
    sys.path.insert(0, str(HERE))
    C = module('vision_owned_http', HERE / 'agentops_http_candidate.py')
    N = C.numerical_policy
    row = {'schema': 'qwen4.paired-red224-result.v1', 'status': 'RUNNING', 'plan_sha256': args.plan_sha256,
           'selected_identity': SELECTED, 'phase_identity': PHASE, 'history': plan['history'],
           'production_promotion': False, 'arms': []}
    def interrupted(signum, _frame):
        raise KeyboardInterrupt('Paired vision worker signal ' + str(signum))
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, interrupted)
    try:
        for arm in plan['pair_order']:
            arm_out = out / arm
            arm_out.mkdir(mode=0o700)
            row['arms'].append(arm_run(C, N, arm, manifests[arm], arm_out))
        first, second = [x['verdict'] for x in row['arms']]
        need(all(x['owned_cleanup'] is True and x['diagnostics']['status'] == 'RETAINED' for x in row['arms']),
             'Owned pair diagnostics/cleanup incomplete')
        need(first['request_wire_sha256'] == second['request_wire_sha256'], 'Paired HTTP request bytes differ')
        need(first['observation']['fresh_tokens'] == second['observation']['fresh_tokens'], 'Paired vision input work differs')
        admission(args)  # Rehash the complete frozen input closure after both arms.
        row['decision'] = {'e12': first['status'], 'phase': second['status'], 'original_v2_failure_retained': True,
                           'scope': 'Fresh-process fixed32 diagnostic; no installed qualification override.'}
        row['status'] = 'COMPLETE_PAIRED_FIXED32_VISION_DIAGNOSTIC'
    except BaseException as exc:
        row.update(status='ERROR', error=repr(exc))
        raise
    finally:
        try:
            row['kfd_after'] = resources.campaign_kfd([0, 1, 2, 3], timeout=40)
            need(row['kfd_after']['status'] == 'OWN_DEVICES_EMPTY', 'GPU cleanup incomplete')
            need(resources.validate_lease(base, args.lease_plan, args.lease_plan_sha256) == lease, 'Campaign owner changed')
        except BaseException as exc:
            row.update(status='ERROR', closure_error=repr(exc))
        write(out / 'receipt.private.json', row)
    need(row['status'] == 'COMPLETE_PAIRED_FIXED32_VISION_DIAGNOSTIC', 'Paired closure failed')
    print(json.dumps({'status': row['status'], 'decision': row['decision'], 'plan_sha256': args.plan_sha256}, sort_keys=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('plan', 'plan-sha256', 'lease-plan', 'lease-plan-sha256', 'binding-sha256', 'name'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--check-only', action='store_true')
    os.umask(0o077)
    run(parser.parse_args())
