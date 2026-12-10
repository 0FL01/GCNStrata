#!/usr/bin/env python3
"""Real AgentOps tasks and own-target replay under an existing GPU campaign.

CPU preparation finishes before the independently queued HTTP worker starts.
This supervisor owns only its SSH forward, local task sandboxes and the exact
packet finish control. It never acquires another GPU lease or changes services.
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
import time

import agentops_http_candidate as C
import agentops_http_window as W
import agentops_http_selected as S
import agentops_numerical_policy as N


def reference(plan, manifest, harness, binding):
    ref = plan['reference']; root = Path(ref['directory'])
    names = ('receipt.private.json', 'live-r0/run.json', 'live-r1/run.json')
    C.need(ref.get('kind') == 'completed-candidate-live-reference-v1' and set(ref['files']) == set(names),
           'Complete pinned live reference required')
    for name in names: C.pin({'path': str(root / name), 'sha256': ref['files'][name]})
    receipt = C.load(root / 'receipt.private.json')
    identity = {key: manifest['recipe']['production'][field]['sha256']
                for key, field in (('elf_sha256', 'binary'), ('config_sha256', 'config'))}
    identity['source_commit'] = manifest['recipe']['production']['source_commit']
    C.need(receipt.get('status') == 'COMPLETE' and receipt.get('qualification') == 'PASS' and
           receipt.get('candidate_identity') == identity and receipt.get('lease_exit') == 0 and not receipt.get('errors') and
           receipt.get('owned_forward_closed') is True and receipt.get('candidate_closed') ==
           {'status': 'COMPLETE', 'owned_cleanup': True, 'production_selected': False} and
           receipt.get('sandboxes_before') == receipt.get('sandboxes_after') and 'sandboxes_before' in receipt,
           'Live reference did not finish and close its owned resources')
    live = [C.load(root / ('live-r' + str(i) + '/run.json')) for i in range(2)]
    for row in live:
        W.admit_live_result(row, 0)
        C.need(row['identity'] == identity and row['implementation_sha256'] == harness.implementation_identity() and
               row['sampling'] == W.SAMPLING and row['limits'] == W.LIMITS and row['tasks'] == binding['tasks'] and
               row['image_sha256'] == binding['image_sha256'] and row['model'] == manifest['recipe']['production']['model'] and
               row['status'] == 'PASS' and all(task['status'] == 'success' for task in row['results']),
               'Live reference task/harness/identity differs')
    C.need(live[0]['runtime_policy'] == live[1]['runtime_policy'], 'Reference policy changed')
    return {'receipt': receipt, 'identity': identity, 'live': live}


def inputs(path):
    plan = C.load(path)
    C.need(plan.get('schema') == 'agentops-inherited-numerical-window.v1', 'Inherited window schema')
    C.need(isinstance(plan['ssh']['argv'], list) and plan['ssh']['argv'][0] == 'ssh' and
           all(isinstance(s, str) and '\x00' not in s and '\n' not in s for s in plan['ssh']['argv']) and
           re.fullmatch('[A-Za-z0-9_@.:-]+', plan['ssh']['host']), 'Owner-supplied SSH route required')
    manifest = C.load(C.pin(plan['manifest']))
    worker = C.load(C.pin(plan['worker_plan']))
    C.need(worker.get('schema') == 'agentops-inherited-http-worker.v1' and
           worker['manifest'] == {'path': plan['remote_packet'] + '/manifest.private.json', 'sha256': plan['manifest']['sha256']},
           'Remote worker/HTTP packet binding differs')
    candidate = manifest['recipe']['candidate']; declared = candidate['numerical_transition']
    C.need(declared['kind'] in N.SUPPORTED_PROFILES, 'Supported own-target numerical profile required')
    contract = plan.get('own_replay_contract')
    C.need(contract is None or (contract == N.ADAPTIVE_REPLAY_CONTRACT and
           candidate.get('speculative_policy', {}).get('kind') == contract['scheduler_policy']),
           'Adaptive own replay requires its explicit prospective DFlash2 contract')
    commit = plan['wrapper_source_commit']; C.need(re.fullmatch('[0-9a-f]{40}', commit), 'Exact source commit required')
    for name in ('agentops_inherited_window.py', 'agentops_inherited_http.py', 'agentops_http_candidate.py',
                 'agentops_http_container.py', 'agentops_http_window.py', 'agentops_http_selected.py',
                 'agentops_numerical_policy.py', 'agentops_spec_policy.py', 'agentops_kernel_policy.py', 'agentops_head_policy.py', 'agentops_hc_bank_witness.py'):
        source = Path(__file__).with_name(name)
        raw = subprocess.check_output(['git', '-C', str(source.parents[2]), 'show', commit + ':bench/qwen4_frontier/' + name], timeout=10)
        C.need(C.digest(raw) == C.sha(source), 'Window committed source differs: ' + name)
        if name in manifest['files']: C.need(C.sha(source) == manifest['files'][name], 'Remote/local helper differs: ' + name)
    harness, binding = S.local_binding(plan, manifest)
    baseline = reference(plan, manifest, harness, binding)
    plan['_manifest'] = manifest
    return plan, manifest, worker, harness, binding, baseline


def remote_read(plan, worker):
    root = worker['out']; base = worker['campaign']['base']; job = worker['job']
    source = ('import json,stat\nfrom pathlib import Path\n'
              'paths=' + repr({'ready': root + '/ready.private.json', 'receipt': root + '/receipt.private.json',
                              'job_result': base + '/jobs/' + job + '.result.json', 'registry': base + '/worker.active.json'}) + '\n'
              'values={}\nfor key,value in paths.items():\n p=Path(value)\n if not p.exists():values[key]=None;continue\n'
              ' assert not p.is_symlink() and stat.S_ISREG(p.stat().st_mode) and p.stat().st_size<4194304\n'
              ' values[key]=json.loads(p.read_text())\nprint(json.dumps(values))\n')
    proc = subprocess.run(plan['ssh']['argv'] + [plan['ssh']['host'], W.remote_command(source)], capture_output=True, timeout=30)
    C.need(proc.returncode == 0 and len(proc.stdout) <= 8 << 20, 'Inherited remote status unavailable')
    return C.data(proc.stdout)


class WorkerMonitor:
    def __init__(self, plan, worker): self.plan, self.worker, self.last, self.value = plan, worker, 0, None
    def poll(self):
        if time.monotonic() - self.last >= 3:
            self.value = remote_read(self.plan, self.worker); self.last = time.monotonic()
        result = self.value['job_result']
        if result is not None: return result.get('returncode') if result.get('returncode') is not None else 1
        registry = self.value.get('registry') or {}
        C.need(any(row['job'] == self.worker['job'] for row in registry.get('jobs', [])), 'HTTP reservation no longer active')
        return None


def finish(plan, worker):
    value = {'kind': 'agentops-inherited-finish-v1', 'plan_sha256': plan['worker_plan']['sha256'],
             'packet_id': plan['_manifest']['packet_id']}
    source = ('import json,os\nfrom pathlib import Path\n'
              'p=Path(' + repr(worker['out'] + '/finish.private.json') + ')\nv=' + repr(value) + '\n'
              'assert p.parent.is_dir() and not p.is_symlink()\n'
              'if p.exists():assert json.loads(p.read_text())==v\n'
              'else:\n q=p.with_name(p.name+".local-tmp")\n with q.open("x") as f:json.dump(v,f,sort_keys=True);f.write("\\n")\n'
              ' q.chmod(0o600);os.rename(q,p)\nprint("finished")\n')
    proc = subprocess.run(plan['ssh']['argv'] + [plan['ssh']['host'], W.remote_command(source)], capture_output=True, timeout=30)
    C.need(proc.returncode == 0 and proc.stdout.strip() == b'finished', 'Exact inherited finish control failed')


def window(a):
    plan, manifest, worker, harness, binding, baseline = inputs(a.plan)
    if a.check_only:
        print(C.encoded({'status': 'CPU_INHERITED_WINDOW_ADMISSION_PASS', 'gpu_execution': False,
                         'worker_plan_sha256': plan['worker_plan']['sha256'], 'harness': binding}).decode(), end=''); return 0
    from compare import compare
    from protocol import canonical_message
    out = Path(a.out).resolve(); C.need(not out.exists() and out.parent.is_dir(), 'Fresh inherited window output required'); out.mkdir(mode=0o700)
    candidate = manifest['recipe']['candidate']; model = manifest['recipe']['production']['model']
    identity = {'source_commit': candidate['source_commit'], 'elf_sha256': candidate['binary']['sha256'], 'config_sha256': candidate['config']['sha256']}
    C.write(out / 'identity.json', identity, fresh=True)
    receipt = {'schema': 'agentops-inherited-numerical-result.v1', 'status': 'RUNNING', 'candidate_identity': identity,
               'reference_identity': baseline['identity'], 'plan_sha256': C.sha(a.plan), 'worker_plan_sha256': plan['worker_plan']['sha256'],
               'manifest_sha256': plan['manifest']['sha256'], 'wrapper_source_commit': plan['wrapper_source_commit'],
               'harness': binding, 'runs': [], 'production_selected': False, 'selected_service_actions': False,
               'outer_campaign_recovery_claim': False, 'old_target_equality_claim': False}
    receipt['own_replay_contract'] = plan.get('own_replay_contract')
    C.write(out / 'receipt.private.json', receipt)
    tunnel = env = ready = None; errors = []
    def interrupted(signum, _frame): raise KeyboardInterrupt('Inherited supervisor signal ' + str(signum))
    for signum in (signal.SIGINT, signal.SIGTERM): signal.signal(signum, interrupted)
    try:
        receipt['sandboxes_before'] = W.sandboxes()
        deadline = time.monotonic() + a.wait_timeout
        while True:
            status = remote_read(plan, worker)
            C.need(status['job_result'] is None, 'Inherited HTTP job finished before workload admission')
            if status['ready'] is not None: break
            C.need(time.monotonic() < deadline, 'Inherited HTTP READY deadline'); time.sleep(3)
        ready = status['ready']; observed = ready['candidate']
        C.need(ready['status'] == 'READY' and ready['plan_sha256'] == plan['worker_plan']['sha256'] and
               observed['packet_id'] == manifest['packet_id'] and observed['port'] == manifest['recipe']['port'] and
               observed['source_commit'] == identity['source_commit'] and observed['binding']['elf_sha256'] == identity['elf_sha256'] and
               observed['binding']['config_sha256'] == identity['config_sha256'] and
               ready['owner']['binding_sha256'] == worker['campaign']['binding_sha256'] and
               ready['owner']['lease_plan_sha256'] == worker['campaign']['plan']['sha256'], 'Inherited actual READY identity differs')
        N.http_runtime_transition(baseline['receipt']['candidate_before']['binding'], observed['binding'],
                                 candidate['numerical_transition']['kind'], N.reference_context(candidate['numerical_transition']))
        banks = observed['numerical_resident_banks']
        N.require_bank_summary(banks, candidate['numerical_transition']['kind'])
        receipt['candidate_before'] = observed; receipt['campaign_owner'] = ready['owner']
        env = dict(os.environ, STRATA_API_KEY=W.fetch_credential(plan, observed['container_id']))
        monitor = WorkerMonitor(plan, worker)
        with socket.socket() as reserve: reserve.bind(('127.0.0.1', 0)); port = reserve.getsockname()[1]
        with (out / 'forward.stderr').open('xb') as error: tunnel = W.open_forward(plan, port, error)
        common = ['--base-url', 'http://127.0.0.1:' + str(port) + '/v1', '--key-env', 'STRATA_API_KEY', '--identity', str(out / 'identity.json')]
        hroot = Path(plan['harness']['directory'])
        live = []
        for repeat in range(2):
            name = 'live-r' + str(repeat)
            argv = [sys.executable, '-B', str(hroot / 'harness.py'), 'live', '--image', binding['image_sha256'],
                    '--qualification', plan['harness']['qualification']['path'], '--tasks', ','.join(W.TASKS),
                    '--model', model, '--reasoning-effort', 'low', '--seed', '1234', '--out', str(out / name), *common]
            for key, value in W.LIMITS.items(): argv.extend(['--' + key.replace('_', '-'), str(value)])
            with (out / (name + '.log')).open('xb') as log: code = W.run_monitored(argv, env, log, monitor, tunnel, 1500)
            run = C.load(out / name / 'run.json'); W.admit_live_result(run, code)
            C.need(run['identity'] == identity and run['runtime_policy'] == baseline['live'][repeat]['runtime_policy'], 'Live observed profile differs')
            live.append(run); receipt['runs'].append({'name': name, 'exit_code': code, 'status': run['status']})
            C.write(out / ('compare-' + name + '.json'), compare(baseline['live'][repeat], run), fresh=True)
            C.write(out / 'receipt.private.json', receipt)
        package = C.load(out / 'live-r0/private/replay.json')
        C.need(package['tasks'] == binding['tasks'] and package['sampling'] == W.SAMPLING and package['limits'] == W.LIMITS,
               'Own live replay task contract differs')
        C.write(out / 'own-package.private.json', package, fresh=True)
        witness = W.remote_json(plan, W.worker_args(plan, 'witness', '--role', 'candidate', '--container-id', observed['container_id']), payload=C.encoded(package))
        C.need(witness['binding'] == observed['binding'] and witness['witness']['package_sha256'] == C.digest(C.encoded(package)),
               'Own replay actual renderer/profile binding differs')
        C.write(out / 'own-input-witness.private.json', witness['witness'], fresh=True)
        argv = [sys.executable, '-B', str(hroot / 'harness.py'), 'replay', '--record', str(out / 'own-package.private.json'),
                '--input-witness', str(out / 'own-input-witness.private.json'), '--request-timeout', '180', '--out', str(out / 'own-replay-r0'), *common]
        with (out / 'own-replay-r0.log').open('xb') as log: code = W.run_monitored(argv, env, log, monitor, tunnel, 1800)
        replay = C.load(out / 'own-replay-r0/run.json'); receipt['runs'].append({'name': 'own-replay-r0', 'exit_code': code, 'status': replay['status']})
        C.need(replay['identity'] == identity and replay['implementation_sha256'] == binding['implementation_sha256'], 'Own replay source/harness differs')
        receipt['own_replay'] = N.http_own_replay(replay, package, out / 'own-replay-r0/private', canonical_message, harness.aggregate,
                                               candidate['numerical_transition']['kind'], plan.get('own_replay_contract'))
        receipt['comparison'] = [compare(baseline['live'][i], live[i]) for i in range(2)]
        receipt['all_tasks_successful_both_arms'] = all(row['all_tasks_successful_both_arms'] for row in receipt['comparison'])
        receipt['task_counts'] = {'reference': 8, 'candidate': 8, 'candidate_pass': sum(task['status'] == 'success' for run in live for task in run['results'])}
        receipt['totals'] = {key: harness.aggregate([turn for run in rows for task in run['results'] for turn in task['turns']])
                             for key, rows in (('reference', baseline['live']), ('candidate', live))}
        if receipt['all_tasks_successful_both_arms']:
            receipt['ttcr_s'] = {key: sum(task['ttcr_s'] for run in rows for task in run['results'])
                                 for key, rows in (('reference', baseline['live']), ('candidate', live))}
        receipt.update(status='COMPLETE', qualification='PASS' if receipt['all_tasks_successful_both_arms'] else 'FAIL')
    except BaseException as error:
        errors.append(error); receipt.update(status='ERROR', qualification='FAIL', detail=str(error)[:600])
    finally:
        for signum in (signal.SIGINT, signal.SIGTERM): signal.signal(signum, signal.SIG_IGN)
        if env is not None: env.pop('STRATA_API_KEY', None)
        if tunnel is not None:
            if tunnel.poll() is None: tunnel.terminate()
            try: tunnel.wait(timeout=15)
            except subprocess.TimeoutExpired: tunnel.kill(); tunnel.wait(timeout=10)
            receipt['owned_forward_closed'] = True
        if ready is not None:
            try:
                finish(plan, worker); deadline = time.monotonic() + 180
                while True:
                    state = remote_read(plan, worker)
                    if state['job_result'] is not None: break
                    C.need(time.monotonic() < deadline, 'Inherited cleanup deadline'); time.sleep(2)
                result, closed = state['job_result'], state['receipt']
                C.need(result['returncode'] == 0 and not result['timed_out'] and result['cleanup_error'] is None and
                       closed['status'] == 'COMPLETE' and closed['kfd_after'] == 'EMPTY' and closed['ready'] == ready['candidate'] and
                       closed['owner'] == ready['owner'], 'Inherited worker closure differs')
                N.require_http_closed(closed['candidate_closed'], candidate['numerical_transition']['kind'])
                receipt['worker_closed'] = closed
            except BaseException as error: errors.append(error)
        try:
            receipt['sandboxes_after'] = W.sandboxes()
            C.need(receipt['sandboxes_after'] == receipt.get('sandboxes_before'), 'Owned AgentOps sandbox cleanup differs')
            S.local_binding(plan, manifest); reference(plan, manifest, harness, binding)
        except BaseException as error: errors.append(error)
        if errors:
            receipt.update(status='ERROR', qualification='FAIL', errors=[{'type': type(e).__name__, 'detail': str(e)[:600]} for e in errors])
        C.write(out / 'receipt.private.json', receipt)
    print(C.encoded({k: receipt.get(k) for k in ('status', 'qualification', 'task_counts', 'ttcr_s', 'totals')}).decode(), end='')
    return 0 if receipt['status'] == 'COMPLETE' and receipt['qualification'] == 'PASS' else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True); parser.add_argument('--out', required=True)
    parser.add_argument('--check-only', action='store_true'); parser.add_argument('--wait-timeout', type=int, default=2400)
    os.umask(0o077); sys.exit(window(parser.parse_args()))
