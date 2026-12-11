#!/usr/bin/env python3
"""Collect a fresh selected-runtime baseline with an explicitly frozen replay.

The selected service stays running. A bounded remote holder owns both installed
locks; the pinned maintenance lease is preserved, but is not invoked because it
would stop this baseline. The existing candidate worker supplies actual profile
and renderer witnesses. This is a separate reference kind, never an upgrade of
an older measurement to a new harness identity.
"""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys

sys.dont_write_bytecode = True
import agentops_http_window as W
from agentops_http_candidate import data, digest, encoded, load, need, pin, sha, write

KIND = 'selected-fixed-replay-v1'
FILES = ('receipt.private.json', 'plan.private.json', 'live-r0/run.json',
         'live-r1/run.json', 'replay-r0/run.json', 'selected-input-witness.private.json',
         'selected-input-witness-after.private.json')
SOURCE_FILES = ('agentops_http_selected.py', 'agentops_http_window.py',
                'agentops_http_candidate.py', 'agentops_http_container.py')


def source_binding(plan):
    commit = plan['wrapper_source_commit']
    need(re.fullmatch('[0-9a-f]{40}', commit), 'explicit wrapper source commit required')
    for name in SOURCE_FILES:
        source = Path(__file__).with_name(name)
        result = subprocess.run(['git', '-C', str(source.parents[2]), 'show',
            commit + ':bench/qwen4_frontier/' + name], capture_output=True, timeout=10)
        need(result.returncode == 0 and digest(result.stdout) == sha(source),
             'selected wrapper commit/bytes differ: ' + name)


def inputs(plan):
    need(plan.get('schema') == 1 and plan.get('kind') == 'agentops-selected-fixed-replay-plan', 'selected plan schema')
    need(isinstance(plan['ssh']['argv'], list) and plan['ssh']['argv'][0] == 'ssh' and
         all(isinstance(s, str) and '\x00' not in s and '\n' not in s for s in plan['ssh']['argv']), 'SSH argument vector')
    need(re.fullmatch('[A-Za-z0-9_@.:-]+', plan['ssh']['host']), 'SSH host')
    need(Path(plan['remote_packet']).is_absolute() and '..' not in Path(plan['remote_packet']).parts, 'absolute packet')
    manifest = load(pin(plan['manifest']))
    need(manifest.get('kind') == 'agentops-owned-http-packet' and manifest.get('schema') == 1, 'actual staged packet required')
    need(manifest['recipe']['lease']['sha256'] == plan['recovery_lease_sha256'], 'admitted recovery lease differs')
    need(type(plan['selected_port']) is int and plan['selected_port'] == 8080, 'selected API loopback port')
    need({r['fd'] for r in manifest['recipe']['locks']} == {8, 9} and len(manifest['recipe']['locks']) == 2, 'both installed locks')
    package_path = pin(plan['replay_package']); package = load(package_path)
    need(package.get('kind') == 'agentops-exact-http-requests' and
         type(plan['replay_request_count']) is int and 0 < plan['replay_request_count'] <= 48 and
         len(package['rows']) == plan['replay_request_count'] and
         digest(encoded(package)) == plan['replay_package']['sha256'], 'explicit complete frozen replay')
    source_binding(plan)
    plan['_manifest'] = manifest
    return manifest, package, package_path


def local_binding(plan, manifest):
    harness = Path(plan['harness']['directory']).resolve(); sys.path.insert(0, str(harness))
    import harness as H
    from oracle import load_task
    need(Path(H.__file__).resolve() == harness / 'harness.py', 'harness module path differs')
    qualification = load(pin(plan['harness']['qualification']))
    implementation = H.implementation_identity()
    need(implementation == plan['harness']['implementation_sha256'] == manifest['recipe']['harness_implementation_sha256'], 'new harness binding differs')
    need(qualification.get('kind') == 'agentops-cpu-qualification' and qualification.get('status') == 'PASS' and
         qualification['implementation_sha256'] == implementation, 'matching CPU qualification required')
    tasks = {name: load_task(name).identity for name in W.TASKS}
    need({r['task_id']: r['task_sha256'] for r in qualification['tasks']} == tasks and
         all(r['initial_fails'] and r['reference_passes'] for r in qualification['tasks']), 'bad/reference task qualification')
    need(H.DEFAULT_SAMPLING == W.SAMPLING, 'matched sampling required')
    commit = plan['harness']['source_commit']
    need(re.fullmatch('[0-9a-f]{40}', commit), 'explicit harness source commit')
    for source in sorted(harness.glob('*.py')):
        result = subprocess.run(['git', '-C', str(harness.parents[1]), 'show',
            commit + ':tools/agentops/' + source.name], capture_output=True, timeout=10)
        need(result.returncode == 0 and digest(result.stdout) == sha(source), 'harness source commit/bytes differ')
    for name in ('render.py', 'common.py'):
        need(sha(harness / name) == manifest['files'][name], 'actual renderer helper differs')
    for name in ('agentops_http_candidate.py', 'agentops_http_container.py'):
        need(sha(Path(__file__).with_name(name)) == manifest['files'][name], 'remote worker differs')
    return H, {'implementation_sha256': implementation, 'source_commit': commit,
        'qualification_sha256': plan['harness']['qualification']['sha256'],
        'image_sha256': qualification['image_sha256'], 'tasks': tasks}


# Runs only on the owner-invoked remote host. It cannot stop, start, select or
# remove a service. All status/renderer logic is the existing pinned worker.
HOLD = r'''
import contextlib,fcntl,hashlib,io,json,os,select,socket,sys,time
from pathlib import Path
root=Path(PACKET);os.chdir(root)
assert hashlib.sha256((root/'manifest.private.json').read_bytes()).hexdigest()==MANIFEST
manifest=json.loads((root/'manifest.private.json').read_text())
assert socket.gethostname().split('.')[0]==manifest['recipe']['host']
for name in ('agentops_http_candidate.py','agentops_http_container.py'):
 assert hashlib.sha256((root/name).read_bytes()).hexdigest()==manifest['files'][name]
sys.path.insert(0,str(root));import agentops_http_candidate as C
assert manifest['recipe']['lease']['sha256']==LEASE
locks=[]
for row in manifest['recipe']['locks']:
 handle=open(row['path'],'r');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(handle)
 C.lock_binding(handle.fileno(),row['path'])
def observe():
 out=io.StringIO()
 with contextlib.redirect_stdout(out):C.selected(root,MANIFEST)
 value=C.data(out.getvalue().encode());assert value['status']=='PASS'
 return value
before=observe()
print('AGENTOPS_CANDIDATE_READY '+json.dumps({'status':'READY','before':before,'both_installed_locks':True,'recovery_lease_sha256':LEASE}),flush=True)
assert select.select([sys.stdin],[],[],5700)[0], 'selected hold deadline'
assert sys.stdin.readline(256)=='finish\n','selected owner disconnected or unexpected command'
after=observe();assert before==after,'selected native process/profile changed'
print('AGENTOPS_CANDIDATE_CLOSED '+json.dumps({'status':'COMPLETE','before':before,'after':after,'both_installed_locks':True,'recovery_lease_sha256':LEASE,'selected_service_changed':False}),flush=True)
'''


def hold_source(plan):
    return ('PACKET=' + repr(plan['remote_packet']) + '\nMANIFEST=' + repr(plan['manifest']['sha256']) +
            '\nLEASE=' + repr(plan['recovery_lease_sha256']) + '\n' + HOLD)


def read_results(out, identity, binding, package, input_witness):
    live = [load(out / (name + '/run.json')) for name in ('live-r0', 'live-r1')]
    replay = load(out / 'replay-r0/run.json')
    for run in live:
        W.admit_live_result(run, 0 if run['status'] == 'PASS' else 1)
        need(run['image_sha256'] == binding['image_sha256'], 'baseline sandbox image differs')
    for run in [*live, replay]:
        need(run['identity'] == identity and run['implementation_sha256'] == binding['implementation_sha256'], 'baseline source/ELF/config/harness differs')
        need(run['tasks'] == binding['tasks'] and run['sampling'] == W.SAMPLING and run['limits'] == W.LIMITS and
             run['runtime_policy'] == live[0]['runtime_policy'], 'baseline task/sampling/limits/policy differs')
    need(replay['kind'] == 'agentops-replay' and replay['status'] in ('PASS', 'MISMATCH'), 'completed replay required')
    executed = W.executed_package(replay, package)
    need(replay['input_witness_sha256'] == digest(encoded(input_witness)), 'actual replay renderer witness differs')
    exact = replay['status'] == 'PASS' and all(r['application_exact'] and r['usage_exact'] and r['counters_exact'] for r in replay['rows'])
    success = all(run['status'] == 'PASS' and all(r['status'] == 'success' for r in run['results']) for run in live)
    return live, replay, executed, {'all_live_tasks_successful': success, 'exact_frozen_replay': exact}


def reference(plan):
    ref = plan['reference']; root = Path(ref['directory'])
    need(ref.get('kind') == KIND and set(ref['files']) == set(FILES), 'complete selected fixed replay reference required')
    for name, expected in ref['files'].items(): pin({'path': str(root / name), 'sha256': expected})
    receipt = load(root / 'receipt.private.json'); original_plan = load(root / 'plan.private.json')
    need(receipt.get('kind') == 'agentops-owned-selected-fixed-replay' and receipt.get('status') == 'COMPLETE' and
         receipt.get('qualification') == 'PASS' and not receipt.get('errors') and
         type(receipt.get('hold_exit')) is int and receipt['hold_exit'] == 0 and receipt.get('owned_forward_closed') is True and
         receipt.get('selected_service_changed') is False, 'completed selected baseline closure required')
    need(receipt['sandboxes_before'] == receipt['sandboxes_after'] == {'containers': [], 'volumes': []}, 'selected sandbox cleanup differs')
    need(receipt['plan_sha256'] == ref['files']['plan.private.json'] and
         receipt['wrapper_source_commit'] == ref['supervisor']['source_commit'] == original_plan['wrapper_source_commit'] and
         sha(pin(ref['supervisor'])) == receipt['supervisor_sha256'], 'selected supervisor source/plan binding differs')
    source_binding(original_plan)
    manifest = load(pin(original_plan['manifest'])); production = manifest['recipe']['production']
    identity = {key: production[name]['sha256'] for key, name in (('elf_sha256', 'binary'), ('config_sha256', 'config'))}
    identity['source_commit'] = production['source_commit']
    need(identity == receipt['identity'], 'selected reference actual identity differs')
    need(receipt['remote_manifest_sha256'] == original_plan['manifest']['sha256'] and
         receipt['recovery_lease_sha256'] == original_plan['recovery_lease_sha256'] == manifest['recipe']['lease']['sha256'], 'selected manifest/recovery binding differs')
    need(receipt['hold_closed'] == {'status': 'COMPLETE', 'before': receipt['production_before'],
         'after': receipt['production_after'], 'both_installed_locks': True,
         'recovery_lease_sha256': receipt['recovery_lease_sha256'], 'selected_service_changed': False}, 'selected lock closure differs')
    need(receipt['production_before'] == receipt['production_after'], 'selected process changed')
    state = receipt['production_before']; b = state['binding']
    need(state['status'] == 'PASS' and all(b[k] is True for k in ('loaded', 'idle', 'auth')) and
         b['elf_sha256'] == identity['elf_sha256'] and b['config_sha256'] == identity['config_sha256'], 'selected health/identity differs')
    package_path = pin(ref['replay_package']); package = load(package_path)
    need(ref['replay_package'] == original_plan['replay_package'] and
         digest(encoded(package)) == ref['replay_package']['sha256'] and
         len(package['rows']) == original_plan['replay_request_count'], 'explicit executed package differs')
    binding = receipt['local_binding']; qualification = load(pin(original_plan['harness']['qualification']))
    need(binding['implementation_sha256'] == plan['harness']['implementation_sha256'] == original_plan['harness']['implementation_sha256'] ==
         manifest['recipe']['harness_implementation_sha256'] == qualification['implementation_sha256'] and
         binding['source_commit'] == original_plan['harness']['source_commit'] and
         binding['qualification_sha256'] == original_plan['harness']['qualification']['sha256'] and
         qualification['kind'] == 'agentops-cpu-qualification' and qualification['status'] == 'PASS' and
         binding['image_sha256'] == qualification['image_sha256'] and
         binding['tasks'] == {r['task_id']: r['task_sha256'] for r in qualification['tasks']} and
         all(r['initial_fails'] and r['reference_passes'] for r in qualification['tasks']), 'new harness/CPU/task/image binding differs')
    before = load(root / 'selected-input-witness.private.json'); after = load(root / 'selected-input-witness-after.private.json')
    need(before['binding'] == after['binding'] == b, 'selected witness process differs')
    need(W.witness_match(before, after, package, production, production) == receipt['input_identity'], 'selected input witness differs')
    live, replay, executed, comparison = read_results(root, identity, binding, package, before['witness'])
    need(all(r['model'] == production['model'] for r in live) and live[0]['runtime_policy'] == b['runtime_policy'], 'actual selected model/policy differs')
    need(executed == receipt['executed_replay_package'] and comparison == receipt['comparison'] ==
         {'all_live_tasks_successful': True, 'exact_frozen_replay': True}, 'selected actual live/replay failed')
    need([(r['name'], r['exit_code'], r['status']) for r in receipt['runs']] ==
         [('live-r0', 0, 'PASS'), ('live-r1', 0, 'PASS'), ('replay-r0', 0, 'PASS')], 'selected process exits incomplete')
    return {'receipt': receipt, 'identity': identity, 'selected_identity': identity, 'live': live, 'replay': replay,
        'package': package, 'package_path': str(package_path), 'scope': {'kind': KIND, 'ttcr': 'fresh selected live-r0/live-r1',
        'exact_replay': 'explicit frozen package actually executed by fresh selected replay-r0',
        'replay_package_sha256': executed['sha256'], 'original_receipts_unchanged': True}}


def window(plan_path, out):
    original_plan = load(plan_path); plan = dict(original_plan)
    manifest, package, package_path = inputs(plan); H, binding = local_binding(plan, manifest)
    out = Path(out).resolve(); need(not out.exists() and out.parent.is_dir(), 'fresh output required'); out.mkdir(mode=0o700)
    write(out / 'plan.private.json', original_plan, fresh=True)
    production = manifest['recipe']['production']; identity = {'source_commit': production['source_commit'],
        'elf_sha256': production['binary']['sha256'], 'config_sha256': production['config']['sha256']}
    write(out / 'identity.json', identity, fresh=True)
    receipt = {'schema': 1, 'kind': 'agentops-owned-selected-fixed-replay', 'status': 'RUNNING', 'identity': identity,
        'plan_sha256': sha(out / 'plan.private.json'), 'wrapper_source_commit': plan['wrapper_source_commit'],
        'supervisor_sha256': sha(__file__), 'remote_manifest_sha256': plan['manifest']['sha256'],
        'recovery_lease_sha256': plan['recovery_lease_sha256'], 'local_binding': binding,
        'selected_service_changed': False, 'runs': []}
    write(out / 'receipt.private.json', receipt, fresh=True)
    hold = tunnel = output = env = None; errors = []
    def interrupted(signum, _frame): raise KeyboardInterrupt('selected supervisor signal ' + str(signum))
    for signum in (signal.SIGINT, signal.SIGTERM): signal.signal(signum, interrupted)
    with (out / 'hold.stderr').open('xb') as hold_err, (out / 'forward.stderr').open('xb') as forward_err:
        try:
            receipt['sandboxes_before'] = W.sandboxes()
            need(receipt['sandboxes_before'] == {'containers': [], 'volumes': []}, 'existing AgentOps sandbox resources')
            hold = subprocess.Popen(plan['ssh']['argv'] + [plan['ssh']['host'], W.remote_command(hold_source(plan))],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=hold_err)
            output = W.LeaseOutput(hold, out / 'hold.stdout'); ready = output.message(b'AGENTOPS_CANDIDATE_READY ',240)
            need(ready['status'] == 'READY' and ready['both_installed_locks'] is True and
                 ready['recovery_lease_sha256'] == plan['recovery_lease_sha256'], 'selected hold READY differs')
            before = ready['before']; receipt['production_before'] = before
            need(before['binding']['elf_sha256'] == identity['elf_sha256'] and before['binding']['config_sha256'] == identity['config_sha256'], 'actual HC binding differs')
            witness = W.remote_json(plan, W.worker_args(plan, 'witness', '--role', 'production', '--container-id', before['container_id']), payload=encoded(package))
            need(witness['binding'] == before['binding'], 'selected witness process changed')
            write(out / 'selected-input-witness.private.json', witness, fresh=True)
            env = dict(os.environ, STRATA_API_KEY=W.fetch_credential(plan, before['container_id']))
            with socket.socket() as reservation: reservation.bind(('127.0.0.1', 0)); port = reservation.getsockname()[1]
            forward_plan = {**plan, '_manifest': {'recipe': {'port': plan['selected_port']}}}
            tunnel = W.open_forward(forward_plan, port, forward_err)
            common = ['--base-url', 'http://127.0.0.1:' + str(port) + '/v1', '--key-env', 'STRATA_API_KEY', '--identity', str(out / 'identity.json')]
            for repeat in range(2):
                name = 'live-r' + str(repeat)
                argv = [sys.executable, str(Path(plan['harness']['directory']) / 'harness.py'), 'live', '--image', binding['image_sha256'],
                    '--qualification', plan['harness']['qualification']['path'], '--tasks', ','.join(W.TASKS), '--model', production['model'],
                    '--reasoning-effort', 'low', '--seed', '1234', '--out', str(out / name), *common]
                for key, value in W.LIMITS.items(): argv.extend(['--' + key.replace('_', '-'), str(value)])
                with (out / (name + '.log')).open('xb') as log: code = W.run_monitored(argv, env, log, hold, tunnel, 1500, output)
                record = load(out / name / 'run.json'); receipt['runs'].append({'name': name, 'exit_code': code, 'status': record['status']})
                write(out / 'receipt.private.json', receipt); W.admit_live_result(record, code)
            argv = [sys.executable, str(Path(plan['harness']['directory']) / 'harness.py'), 'replay', '--record', str(package_path),
                '--input-witness', str(out / 'selected-input-witness.private.json'), '--request-timeout', '180', '--out', str(out / 'replay-r0'), *common]
            # The witness file passed to the harness is its schema object, not
            # the remote probe envelope retained above.
            write(out / 'input-witness.private.json', witness['witness'], fresh=True)
            argv[argv.index('--input-witness') + 1] = str(out / 'input-witness.private.json')
            with (out / 'replay-r0.log').open('xb') as log: code = W.run_monitored(argv, env, log, hold, tunnel, 1800, output)
            replay = load(out / 'replay-r0/run.json'); receipt['runs'].append({'name': 'replay-r0', 'exit_code': code, 'status': replay['status']})
            need(code in (0, 1), 'replay process failed')
            after_witness = W.remote_json(plan, W.worker_args(plan, 'witness', '--role', 'production', '--container-id', before['container_id']), payload=encoded(package))
            write(out / 'selected-input-witness-after.private.json', after_witness, fresh=True)
            receipt['input_identity'] = W.witness_match(witness, after_witness, package, production, production)
            live, _, receipt['executed_replay_package'], receipt['comparison'] = read_results(out, identity, binding, package, witness['witness'])
            need(all(r['model'] == production['model'] for r in live) and live[0]['runtime_policy'] == before['binding']['runtime_policy'], 'actual selected model/policy differs')
            receipt['qualification'] = 'PASS' if all(receipt['comparison'].values()) and all(r['exit_code'] == 0 for r in receipt['runs']) else 'FAIL'
            receipt['status'] = 'COMPLETE'
        except BaseException as error:
            receipt.update(status='ERROR', qualification='FAIL', error_type=type(error).__name__, detail=str(error)[:600]); errors.append(error)
        finally:
            for signum in (signal.SIGINT, signal.SIGTERM): signal.signal(signum, signal.SIG_IGN)
            if env is not None: env.pop('STRATA_API_KEY', None)
            if tunnel is not None:
                try:
                    if tunnel.poll() is None: tunnel.terminate()
                    try: tunnel.wait(timeout=15)
                    except subprocess.TimeoutExpired: tunnel.kill(); tunnel.wait(timeout=10)
                    receipt['owned_forward_closed'] = True
                except BaseException as error: errors.append(error)
            if hold is not None:
                try:
                    if hold.poll() is None: hold.stdin.write(b'finish\n'); hold.stdin.flush()
                    hold.stdin.close(); receipt['hold_exit'] = hold.wait(timeout=240); output.thread.join(timeout=5)
                    closed = output.message(b'AGENTOPS_CANDIDATE_CLOSED ',1); receipt['hold_closed'] = closed
                    need(receipt['hold_exit'] == 0 and output.error is None and closed['status'] == 'COMPLETE' and
                         closed['both_installed_locks'] is True and closed['selected_service_changed'] is False and
                         closed['recovery_lease_sha256'] == plan['recovery_lease_sha256'] and
                         closed['before'] == closed['after'] == receipt['production_before'], 'selected postflight/lock closure failed')
                    receipt['production_after'] = closed['after']
                except BaseException as error: errors.append(error)
                finally:
                    if hold.poll() is None:
                        hold.terminate()
                        try: hold.wait(timeout=15)
                        except subprocess.TimeoutExpired: hold.kill(); hold.wait(timeout=10)
                    if output is not None: output.thread.join(timeout=5)
            try:
                receipt['sandboxes_after'] = W.sandboxes()
                need(receipt['sandboxes_after'] == receipt.get('sandboxes_before') == {'containers': [], 'volumes': []}, 'NC sandbox cleanup differs')
                inputs(dict(original_plan)); local_binding(plan, manifest)
            except BaseException as error: errors.append(error)
            if errors:
                receipt['status'] = 'ERROR'; receipt['qualification'] = 'FAIL'
                receipt['errors'] = [{'type': type(e).__name__, 'detail': str(e)[:600]} for e in errors]
            write(out / 'receipt.private.json', receipt)
    print(json.dumps({'status': receipt['status'], 'qualification': receipt.get('qualification', 'FAIL'),
        'hold_exit': receipt.get('hold_exit'), 'selected_service_changed': False}, sort_keys=True))
    return 0 if receipt['status'] == 'COMPLETE' and receipt['qualification'] == 'PASS' else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--plan', required=True); parser.add_argument('--out', required=True)
    args = parser.parse_args(); os.umask(0o077); return window(args.plan, args.out)


if __name__ == '__main__': sys.exit(main())
