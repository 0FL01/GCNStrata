#!/usr/bin/env python3
"""Owned HTTP child inside an existing exclusive campaign reservation.

This process never acquires another lease or recovers/selects production. The
existing candidate lifecycle owns its container; the outer campaign retains
both installed locks, its deadline, and selected-service recovery.
"""
import argparse
import importlib.util
import os
from pathlib import Path
import re
import signal
import subprocess
import time

import agentops_http_candidate as C
import agentops_http_window as W


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec); spec.loader.exec_module(obj)
    return obj


def check_reservation(resources, base, plan):
    lease = plan['campaign']
    owner = resources.validate_lease(base, lease['plan']['path'], lease['plan']['sha256'])
    C.need(C.sha(Path(base) / 'binding.private.json') == lease['binding_sha256'], 'Campaign binding changed')
    registry = resources.read_registry(base)
    jobs = registry['jobs']
    C.need(len(jobs) == 1 and jobs[0]['job'] == plan['job'] == os.environ.get('QWEN4_CAMPAIGN_JOB') and
           jobs[0]['resources']['gpus'] == [0, 1, 2, 3] and jobs[0]['resources']['exclusive'] is True and
           os.environ.get('ROCR_VISIBLE_DEVICES') == '0,1,2,3' and
           resources.is_descendant(os.getpid(), jobs[0]['pid'], jobs[0]['start_ticks']),
           'Inherited HTTP requires its live exclusive four-device worker descendant')
    return owner


def finish_matches(value, plan_sha, packet_id):
    return value == {'kind': 'agentops-inherited-finish-v1', 'plan_sha256': plan_sha, 'packet_id': packet_id}


def inputs(path, expected):
    C.need(C.sha(path) == expected, 'Inherited HTTP worker plan changed')
    plan = C.load(path)
    C.need(plan.get('schema') == 'agentops-inherited-http-worker.v1' and
           plan.get('driver_sha256') == C.sha(__file__), 'Inherited HTTP source/schema differs')
    for filename, digest in plan['pins'].items(): C.pin({'path': filename, 'sha256': digest})
    manifest_path = C.pin(plan['manifest']); root = manifest_path.parent
    manifest = C.check_pins(root)
    C.validate_recipe(manifest['recipe'])
    C.need(manifest['recipe']['candidate'].get('numerical_transition') is not None,
           'Explicit numerical profile required for inherited quality window')
    base = Path(plan['campaign']['base'])
    C.need(base.is_absolute() and '..' not in base.parts and
           Path(plan['campaign']['plan']['path']).parent == base and
           Path(plan['campaign']['resources']['path']) == base / 'campaign_resources.py', 'Campaign path binding differs')
    C.pin(plan['campaign']['plan']); C.pin(plan['campaign']['resources'])
    C.need(C.sha(base / 'binding.private.json') == plan['campaign']['binding_sha256'], 'Campaign binding changed')
    C.need(re.fullmatch('[A-Za-z0-9_.-]+', plan['job']) and Path(plan['out']) == base / plan['job'],
           'Inherited output must name its campaign job')
    C.need(type(plan['startup_timeout']) is int and 1 <= plan['startup_timeout'] <= 600 and
           type(plan['hold_timeout']) is int and 1 <= plan['hold_timeout'] <= 3600,
           'Bounded inherited HTTP timeouts required')
    for name in ('agentops_http_candidate.py', 'agentops_http_container.py', 'agentops_spec_policy.py',
                 'agentops_kernel_policy.py', 'agentops_head_policy.py', 'agentops_numerical_policy.py', 'agentops_hc_bank_witness.py'):
        C.need(C.sha(Path(__file__).with_name(name)) == manifest['files'][name], 'Worker/helper bytes differ: ' + name)
    return plan, root, manifest, base


def run(a):
    plan, root, manifest, base = inputs(a.plan, a.plan_sha256)
    if a.check_only:
        print(C.encoded({'status': 'CPU_INHERITED_HTTP_ADMISSION_PASS', 'gpu_execution': False,
                         'manifest_sha256': plan['manifest']['sha256'], 'plan_sha256': a.plan_sha256}).decode(), end='')
        return
    resources = module('inherited_http_resources', plan['campaign']['resources']['path'])
    owner = check_reservation(resources, base, plan)
    C.need(not list(Path('/sys/class/kfd/kfd/proc').iterdir()), 'Unexpected initial GPU owner')
    out = Path(plan['out']); C.need(not out.exists(), 'Fresh inherited HTTP output required'); out.mkdir(mode=0o700)
    C.need(not (out / 'finish.private.json').exists(), 'Unexpected preexisting finish control')
    receipt = {'schema': 'agentops-inherited-http-result.v1', 'status': 'RUNNING', 'plan_sha256': a.plan_sha256,
               'owner': owner, 'packet_id': manifest['packet_id'], 'production_selected': False,
               'selected_service_actions': False, 'outer_recovery_owned_by_campaign': True}
    child = output = None
    def interrupted(signum, _frame): raise KeyboardInterrupt('Inherited HTTP worker signal ' + str(signum))
    for signum in (signal.SIGINT, signal.SIGTERM): signal.signal(signum, interrupted)
    try:
        with (out / 'candidate.stderr').open('xb') as error:
            argv = ['python3', '-B', str(root / 'agentops_http_candidate.py'), 'serve', '--packet', str(root),
                    '--manifest-sha256', plan['manifest']['sha256'], '--startup-timeout', str(plan['startup_timeout']),
                    '--hold-timeout', str(plan['hold_timeout'])]
            child = subprocess.Popen(argv, cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=error, pass_fds=(8, 9))
            output = W.LeaseOutput(child, out / 'candidate.stdout')
            ready = output.message(b'AGENTOPS_CANDIDATE_READY ', plan['startup_timeout'] + 150)
            C.need(ready['packet_id'] == manifest['packet_id'] and ready['name'] == owner['owner'] and
                   ready['source_commit'] == manifest['recipe']['candidate']['source_commit'] and
                   ready['binding']['elf_sha256'] == manifest['recipe']['candidate']['binary']['sha256'] and
                   ready['binding']['config_sha256'] == manifest['recipe']['candidate']['config']['sha256'],
                   'Inherited candidate READY identity differs')
            receipt['ready'] = ready
            C.write(out / 'ready.private.json', {'status': 'READY', 'plan_sha256': a.plan_sha256,
                                                'owner': owner, 'candidate': ready})
            deadline = time.monotonic() + plan['hold_timeout']
            while True:
                C.need(child.poll() is None and output.error is None, 'Inherited candidate owner exited')
                C.need(check_reservation(resources, base, plan) == owner, 'Inherited owner changed')
                finish = out / 'finish.private.json'
                if finish.exists():
                    C.need(finish_matches(C.load(finish), a.plan_sha256, manifest['packet_id']), 'Foreign finish control')
                    break
                C.need(time.monotonic() < deadline, 'Inherited HTTP completion deadline')
                time.sleep(.5)
            child.stdin.write(b'finish\n'); child.stdin.flush(); child.stdin.close()
            closed = output.message(b'AGENTOPS_CANDIDATE_CLOSED ', 120)
            code = child.wait(timeout=30)
            C.need(code == 0, 'Inherited candidate cleanup failed')
            C.numerical_policy.require_http_closed(closed, manifest['recipe']['candidate']['numerical_transition']['kind'])
            receipt.update(status='COMPLETE', candidate_closed=closed, candidate_exit=code)
    except BaseException as error:
        receipt.update(status='FAIL', error_type=type(error).__name__, detail=str(error)[:600]); raise
    finally:
        for signum in (signal.SIGINT, signal.SIGTERM): signal.signal(signum, signal.SIG_IGN)
        if child is not None and child.poll() is None:
            child.terminate()
            try: child.wait(timeout=75)
            except subprocess.TimeoutExpired:
                child.kill(); child.wait(timeout=10)
        if output is not None: output.thread.join(timeout=5)
        receipt['kfd_after'] = 'EMPTY' if not list(Path('/sys/class/kfd/kfd/proc').iterdir()) else 'HOLDERS_REMAIN'
        if receipt['kfd_after'] != 'EMPTY': receipt['status'] = 'FAIL'
        try: C.need(check_reservation(resources, base, plan) == owner, 'Inherited closure owner changed')
        except Exception as error: receipt.update(status='FAIL', closure_error=str(error)[:600])
        C.write(out / 'receipt.private.json', receipt)
    C.need(receipt['status'] == 'COMPLETE', 'Inherited HTTP closure failed')
    print(C.encoded({'status': receipt['status'], 'out': str(out), 'selected_service_actions': False}).decode(), end='')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True); parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--check-only', action='store_true')
    os.umask(0o077); run(parser.parse_args())
