#!/usr/bin/env python3
"""Direct owned warm AgentOps qualification using the maintained HTTP/harness APIs.

Run only as the exclusive campaign child with both installed lock descriptors.
The caller supplies actual build/config/native receipts and owns production
recovery. This program never builds, creates a lease or selects a deployment.
"""
import argparse
import importlib.util
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import threading
import uuid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import agentops_http_candidate as C
import agentops_http_window as HTTP
import agentops_inherited_http as INHERITED
import native_text_policy as P

SCHEMA = 'qwen4.native-text-warm-run.v1'
KEY = 'LLAMA_API_KEY'
LIMITS = dict(max_turns=12, max_tools=24, max_tokens=4096, max_output_tokens=16384,
              task_timeout=300.0, request_timeout=180.0, tool_timeout=20.0)
STAGES = ('live-r0', 'live-r1', 'own-replay-r0')
SOURCES = ('qualify_native_text.py', 'native_text_policy.py', 'agentops_http_candidate.py',
           'agentops_http_container.py', 'agentops_http_window.py', 'agentops_inherited_http.py',
           'agentops_spec_policy.py', 'agentops_kernel_policy.py', 'agentops_head_policy.py',
           'agentops_numerical_policy.py', 'agentops_hc_bank_witness.py')


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


def ref(path):
    return {'path': str(path), 'sha256': C.sha(path)}


def read(item):
    return C.load(C.pin(item))


def prior_native(item, kind, target, reference):
    """Read a real terminal receipt; selected-reference reuse is explicit."""
    receipt = read(item['receipt']); summary = read(item['summary'])
    C.need(receipt['status'] == 'PASS_WARM_' + kind.upper() and receipt['summary'] == item['summary'] and
           receipt['kfd_after']['status'] == 'OWN_DEVICES_EMPTY', 'Actual native gate did not close cleanly')
    job = Path(item['receipt']['path']).parent
    terminal = read(item['terminal'])
    C.need(Path(item['terminal']['path']) == job.parent/'jobs'/(job.name+'.result.json') and
           terminal['job'] == job.name and terminal['returncode'] == 0 and terminal['timed_out'] is False and
           terminal['cleanup_error'] is None and terminal.get('stop_reason') is None,
           'Native evidence is not its actual clean job terminal')
    if reference:
        closure = read(item['closure'])
        C.need(Path(item['closure']['path']).parent == job.parent and closure['lease_exit'] == 0 and
               closure['status'] == 'CLOSED_RECOVERED_SELECTED_PRODUCTION' and
               closure['native_gate_outcomes'][job.name]['receipt_sha256'] == item['receipt']['sha256'],
               'Selected reference native evidence must come from its actual closed owner')
    (P.state_gate if kind == 'state' else P.capacity_gate)(summary, target, reference=reference)
    return summary


def harness(plan):
    item = plan['harness']; root = Path(item['root'])
    sys.path.insert(0, str(root))
    import harness as H
    C.need(Path(H.__file__).resolve() == root/'harness.py' and H.implementation_identity() == item['implementation_sha256'],
           'Actual official harness changed')
    qualified = read(item['qualification'])
    tasks = {name: H.load_task(name).identity for name in P.TASKS}
    C.need(qualified['status'] == 'PASS' and qualified['kind'] == 'agentops-cpu-qualification' and
           qualified['implementation_sha256'] == item['implementation_sha256'] and
           qualified['image_sha256'] == item['image_sha256'] and
           {r['task_id']: r['task_sha256'] for r in qualified['tasks'] if r['initial_fails'] and r['reference_passes']} == tasks,
           'Actual independent bad/reference oracle qualification differs')
    C.need(item['limits'] == LIMITS and item['sampling'] == H.DEFAULT_SAMPLING,
           'Unchanged official task limits and sampling required')
    return H, tasks


def inputs(path, digest):
    plan = read({'path': str(path), 'sha256': digest})
    C.need(plan['schema'] == SCHEMA and plan['driver_sha256'] == C.sha(__file__) and
           plan['production_actions'] is False and plan['transport'] == C.WARM_TRANSPORT,
           'Direct warm qualification source and serving contract required')
    for name, expected in plan['pins'].items(): C.pin({'path': name, 'sha256': expected})
    for name in SOURCES:
        source = HERE/name
        C.need(plan['pins'].get(str(source)) == C.sha(source), 'Runner/helper outside pinned source closure: '+name)
    recipe = plan['http_recipe']; transition = P.declaration(recipe['candidate']['warm_text'])
    reference = plan['evaluation_role'] == 'reference'
    C.need(plan['evaluation_role'] in ('reference', 'candidate') and
           (transition['candidate'] == transition['reference']) is reference,
           'A fresh reference must be exactly the actual selected source/ELF/config/math')
    C.need(Path(plan['out']) == Path(plan['campaign']['base'])/plan['job'], 'Output is not this inherited job')
    C.pin(plan['campaign']['resources']); C.pin(plan['campaign']['plan'])
    for kind in ('state', 'capacity'):
        prior_native(plan['native'][kind], kind, transition['candidate'], reference)
    C.need(recipe['candidate']['native_qualification'] == plan['native']['state']['summary'],
           'HTTP startup must use this exact own native state proof')
    C.validate_recipe(recipe)
    H, tasks = harness(plan)
    contract = {'tasks': tasks, 'limits': LIMITS, 'sampling': H.DEFAULT_SAMPLING,
                'image_sha256': plan['harness']['image_sha256'], 'implementation_sha256': H.implementation_identity(),
                'renderer': read(recipe['renderer_admission'])['renderer'], 'transport': plan['transport'],
                'cache_policy': P.CACHE_POLICY, 'model': plan['harness']['model']}
    C.need(plan['comparison_contract'] == contract, 'Reference comparison assumptions are not explicit and exact')
    baseline = None
    if not reference:
        baseline = P.reusable_reference(read(plan['baseline']), transition['reference']['identity'], contract)
    return plan, H, contract, baseline


def ticks(pid):
    return Path('/proc', str(pid), 'stat').read_text().rsplit(')', 1)[1].split()[19]


def client_argv(plan, stage):
    C.need(stage in STAGES, 'Undeclared official client stage')
    root = Path(plan['out']); item = plan['harness']
    common = ['--base-url', f"http://127.0.0.1:{plan['http_recipe']['port']}/v1", '--key-env', KEY,
              '--identity', str(root/'identity.json'), '--out', str(root/stage)]
    if stage.startswith('live'):
        command = ['live', '--image', item['image_sha256'], '--qualification', item['qualification']['path'],
                   '--model', item['model'], '--tasks', ','.join(P.TASKS), '--reasoning-effort', 'low', '--seed', '1234']
        for name, value in LIMITS.items(): command += ['--'+name.replace('_', '-'), str(value)]
    else:
        command = ['replay', '--record', str(root/'own-package.private.json'), '--input-witness',
                   str(root/'own-input-witness.private.json'), '--request-timeout', '180']
    return ['harness.py', *command, *common]


def client(args):
    # The key is read only inside this separate trusted process. The actual
    # libc environment passed to Docker/tool children is cleared before H.main.
    plan = read({'path': str(args.plan), 'sha256': args.plan_sha256})
    C.need(plan['driver_sha256'] == C.sha(__file__) and args.stage in STAGES and
           ticks(args.owner_pid) == args.owner_ticks, 'Client source or parent changed')
    fd = os.pidfd_open(args.owner_pid)
    C.need(ticks(args.owner_pid) == args.owner_ticks, 'Client parent PID was reused')
    def watch():
        poll = select.poll(); poll.register(fd, select.POLLIN); poll.poll()
        os.kill(os.getpid(), signal.SIGTERM)
    threading.Thread(target=watch, daemon=True).start()
    key = os.environ.get(KEY)
    C.need(key and key.isascii() and all(32 < ord(c) < 127 for c in key), 'Existing injected client credential missing')
    runtime = os.environ.get('XDG_RUNTIME_DIR'); home = os.environ.get('HOME')
    clean = {'PATH': '/usr/bin:/bin', 'HOME': home or '/tmp', 'LANG': 'C.UTF-8'}
    if runtime == f'/run/user/{os.getuid()}': clean['XDG_RUNTIME_DIR'] = runtime
    os.environ.clear(); os.environ.update(clean); os.environ = dict(clean, **{KEY: key})
    H, _ = harness(plan)
    root = Path(plan['out']); item = plan['harness']
    target = plan['http_recipe']['candidate']['warm_text']['candidate']['identity']
    C.need((root/'identity.json').read_bytes() == C.encoded(target), 'Actual canonical client identity differs')
    sys.argv = client_argv(plan, args.stage)
    try: return H.main()
    finally: os.environ.pop(KEY, None)


def launch_client(plan, path, digest, stage):
    unit = 'strata-native-text-' + uuid.uuid4().hex + '.service'
    limit = 1260 if stage.startswith('live') else 1100
    argv = ['systemd-run', '--user', '--wait', '--collect', '--quiet', '--unit', unit,
            '-p', 'EnvironmentFile='+plan['http_recipe']['production']['credential_env_file'],
            '-p', f'RuntimeMaxSec={limit}s', '-p', 'TimeoutStopSec=45s', '-p', 'KillMode=control-group',
            '-p', 'LimitCORE=0', '-p', 'StandardOutput=null', '-p', 'StandardError=null',
            '/usr/bin/python3', '-I', '-B', str(Path(__file__).resolve()), 'client', '--plan', str(path),
            '--plan-sha256', digest, '--stage', stage, '--owner-pid', str(os.getpid()), '--owner-ticks', ticks(os.getpid())]
    try:
        return subprocess.run(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=limit+75).returncode
    finally:
        subprocess.run(['systemctl', '--user', 'stop', unit], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=55)
        state = subprocess.run(['systemctl', '--user', 'show', '--property=ActiveState', '--value', unit],
                               capture_output=True, text=True, timeout=15)
        C.need(state.stdout.strip() in ('inactive', 'failed'), 'Trusted client execution still active')


def accounting(run, package, root, witness, replay=False):
    rows = run['rows'] if replay else [r for task in run['results'] for r in task['turns']]
    C.need(len(rows) == len(package['rows']) == len(witness['rows']) == len(witness['warm_prefixes']), 'Missing raw HTTP/input accounting')
    result = []
    for i, (row, frozen, rendered, prefix) in enumerate(zip(rows, package['rows'], witness['rows'], witness['warm_prefixes']), 1):
        response_path = root/'private'/('response-%04d.json' % i) if replay else root/'private'/frozen['task_id']/('turn-%02d' % frozen['index'])/'response.json'
        response = C.load(response_path); usage = response['usage']; timing = response['timings']
        C.need(row['request_sha256'] == frozen['request_sha256'] == rendered['request_sha256'] == prefix['request_sha256'] and
               rendered['token_count'] == usage['prompt_tokens'] and
               timing['prompt_n'] == row['fresh_tokens'] and timing['cache_n'] == row['reused_tokens'] and
               timing['predicted_n'] == row['engine_generated'], 'Raw HTTP/native counters changed')
        cached = usage.get('prompt_tokens_details', {}).get('cached_tokens')
        joined = dict(row, counts_complete=True, cached_tokens=cached, prompt_tokens=usage['prompt_tokens'])
        C.need(row['reused_tokens'] >= prefix['stable_turn_prefix'], 'Warm tool turn reread an available stable prefix')
        result.append(joined)
    return result


def own_replay(H, run, package, root):
    C.need(run['status'] in ('PASS', 'MISMATCH') and len(run['rows']) == len(package['rows']), 'Own replay incomplete')
    changed_draft_rows = 0
    for i, (row, frozen) in enumerate(zip(run['rows'], package['rows']), 1):
        response = C.load(root/'private'/('response-%04d.json' % i)); expected = frozen['expected_observation']
        C.need(H.canonical_message(response['message']) == frozen['expected_message'] and
               response['usage'] == frozen['expected_usage'] and response['finish_reason'] == expected['finish_reason'] and
               all(row[k] == expected[k] for k in P.REPLAY_EXACT) and
               row['application_exact'] is True and row['usage_exact'] is True,
               'Own committed text, usage, finish or target work changed on replay')
        changed_draft_rows += any(row[k] != expected[k] for k in ('draft_offered', 'draft_accepted'))
    return {'requests': len(run['rows']), 'committed_text_usage_and_work_exact': True,
            'changed_adaptive_draft_rows': changed_draft_rows, 'raw_status': run['status']}


def run(args):
    plan, H, contract, baseline = inputs(args.plan, args.plan_sha256)
    if args.check_only:
        print(C.encoded({'status': 'CPU_NATIVE_TEXT_ADMISSION_PASS', 'gpu_execution': False, 'contract': contract}).decode(), end='')
        return
    resources = module(C.pin(plan['campaign']['resources']), 'native_text_campaign_resources')
    base = Path(plan['campaign']['base'])
    owner = INHERITED.check_reservation(resources, base, plan)
    C.need(resources.campaign_kfd([0, 1, 2, 3], timeout=40)['status'] == 'OWN_DEVICES_EMPTY', 'Unexpected initial GPU holder')
    out = Path(plan['out']); out.mkdir(mode=0o700, exist_ok=False)
    transition = plan['http_recipe']['candidate']['warm_text']; target = transition['candidate']
    C.write(out/'identity.json', target['identity'], fresh=True)
    receipt = {'schema': SCHEMA, 'status': 'RUNNING', 'identity': target['identity'], 'math_profile': target['math_profile'],
               'contract': contract, 'plan': ref(args.plan), 'owner': owner, 'native_evidence': plan['native'],
               'evaluation_role': plan['evaluation_role'], 'production_selected': False, 'production_qualified': False}
    runs, turns, packets = [], [], []
    def interrupted(sig, _): raise KeyboardInterrupt('Native text campaign signal '+str(sig))
    for sig in (signal.SIGINT, signal.SIGTERM): signal.signal(sig, interrupted)
    try:
        for stage in STAGES:
            recipe_path = out/(stage+'-recipe.private.json'); C.write(recipe_path, plan['http_recipe'], fresh=True)
            packet = out/(stage+'-http'); C.prepare(recipe_path, packet)
            manifest = C.load(packet/'manifest.private.json'); manifest_sha = C.sha(packet/'manifest.private.json')
            child = output = None
            with (out/(stage+'-server.stderr')).open('xb') as errors:
                try:
                    child = subprocess.Popen(['/usr/bin/python3', '-B', str(packet/'agentops_http_candidate.py'), 'serve',
                        '--packet', str(packet), '--manifest-sha256', manifest_sha, '--startup-timeout', '300',
                        '--hold-timeout', '1400'], cwd=packet, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                        stderr=errors, pass_fds=(8, 9))
                    output = HTTP.LeaseOutput(child, out/(stage+'-server.stdout'))
                    ready = output.message(b'AGENTOPS_CANDIDATE_READY ', 450)
                    C.need(ready['name'] == owner['owner'] and ready['binding']['warm_text_identity'] == target,
                           'Fresh owned process belongs to another target')
                    C.need(ready['warm_transport']['kind']==plan['transport'] and
                           ready['warm_transport']['container_id']==ready['container_id'] and
                           ready['warm_transport']['host_unauthenticated_status']==401,
                           'Actual owned host transport is not ready')
                    if stage == 'own-replay-r0':
                        package = C.load(out/'own-package.private.json')
                        witness = C.cpu_helper(packet, manifest, ready['container_id'], 'candidate', 'render', package)['witness']
                        C.write(out/'own-input-witness.private.json', witness, fresh=True)
                    exit_code = launch_client(plan, args.plan, args.plan_sha256, stage)
                    record = C.load(out/stage/'run.json')
                    if stage.startswith('live'):
                        expected = dict(contract, runtime_policy=ready['binding']['runtime_policy'])
                        P.task_contract(record, expected, target['identity'])
                        C.need(exit_code == 0, 'Official live client failed')
                        package = C.load(out/stage/'private/replay.json')
                        witness = C.cpu_helper(packet, manifest, ready['container_id'], 'candidate', 'render', package)['witness']
                        C.write(out/(stage+'-inputs.private.json'), witness, fresh=True)
                        C.need(record['results'][0]['turns'][0]['reused_tokens'] == 0, 'Fresh round did not start cold')
                        turns.extend(accounting(record, package, out/stage, witness)); runs.append(record)
                        if stage == 'live-r0': C.write(out/'own-package.private.json', package, fresh=True)
                    else:
                        C.need(exit_code in (0, 1), 'Own replay failed before a completed raw verdict')
                        C.need(record['identity'] == target['identity'] and record['runtime_policy'] == ready['binding']['runtime_policy'] and
                               record['implementation_sha256'] == contract['implementation_sha256'] and
                               record['tasks'] == contract['tasks'] and record['sampling'] == contract['sampling'] and
                               record['limits'] == contract['limits'], 'Own replay identity or task policy changed')
                        accounting(record, package, out/stage, witness)
                        receipt['own_replay'] = own_replay(H, record, package, out/stage)
                    C.need(INHERITED.check_reservation(resources, base, plan) == owner, 'Campaign reservation changed')
                    child.stdin.write(b'finish\n'); child.stdin.flush(); child.stdin.close()
                    closed = output.message(b'AGENTOPS_CANDIDATE_CLOSED ', 120)
                    C.need(child.wait(timeout=45) == 0 and closed['status'] == 'COMPLETE' and closed['owned_cleanup'] is True,
                           'Owned native segment did not close cleanly')
                    packets.append(ref(packet/'candidate-lifecycle.private.json'))
                finally:
                    if child is not None and child.poll() is None:
                        child.terminate()
                        try: child.wait(timeout=75)
                        except subprocess.TimeoutExpired:
                            child.kill(); child.wait(timeout=10)
                    if output is not None:
                        output.thread.join(timeout=5)
                        C.need(not output.thread.is_alive() and output.error is None, 'Owned output reader did not close cleanly')
        C.need(len(runs) == 2 and runs[0]['runtime_policy'] == runs[1]['runtime_policy'], 'Matched warm round policy changed')
        receipt.update(status='PASS_NATIVE_TEXT_WARM_QUALIFICATION', task_passes=8, own_replay_equal=True,
                       warm_counts=P.warm_counts(turns), pooled=H.aggregate(turns),
                       runtime_policy=runs[0]['runtime_policy'],
                       cold_prefill_ms=sum(row['prefill_ms'] for row in turns if row['reused_tokens'] == 0),
                       warm_prefill_ms=sum(row['prefill_ms'] for row in turns if row['reused_tokens'] > 0),
                       total_ttcr_s=sum(run['total_ttcr_s'] for run in runs), serving_segments=packets)
        if baseline:
            C.need(baseline['runtime_policy'] == receipt['runtime_policy'], 'Matched selected reference runtime policy changed')
            ratio = receipt['pooled']['tg_tps']/baseline['pooled']['tg_tps']
            ttcr = receipt['total_ttcr_s']/baseline['total_ttcr_s']
            receipt.update(baseline=plan['baseline'], decode_ratio=ratio, ttcr_ratio=ttcr,
                           useful_improvement=ratio > 1 and ttcr <= 1)
    except BaseException as error:
        receipt.update(status='FAIL', error_type=type(error).__name__, detail=str(error)[:600])
        raise
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM): signal.signal(sig, signal.SIG_IGN)
        receipt['kfd_after'] = resources.campaign_kfd([0, 1, 2, 3], timeout=40)
        if receipt['kfd_after']['status'] != 'OWN_DEVICES_EMPTY': receipt['status'] = 'FAIL_CLOSURE'
        try: C.need(INHERITED.check_reservation(resources, base, plan) == owner, 'Final campaign reservation changed')
        except Exception as error: receipt.update(status='FAIL_CLOSURE', closure_error=str(error)[:600])
        receipt['raw_files_sha256'] = {str(p): C.sha(p) for p in out.rglob('*') if p.is_file()}
        C.write(out/'receipt.private.json', receipt, fresh=True)
    C.need(receipt['status'] == 'PASS_NATIVE_TEXT_WARM_QUALIFICATION', 'Final own resource closure failed')
    print(C.encoded({k: receipt[k] for k in ('status', 'task_passes', 'pooled', 'warm_counts', 'total_ttcr_s')}).decode(), end='')


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'client'))
    parser.add_argument('--plan', type=Path, required=True); parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--stage', choices=STAGES); parser.add_argument('--owner-pid', type=int); parser.add_argument('--owner-ticks')
    args = parser.parse_args()
    return client(args) if args.action == 'client' else run(args)


if __name__ == '__main__':
    sys.exit(main())
