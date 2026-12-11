#!/usr/bin/env python3
"""CPU reparse of the immutable R13/034 composition quality failure.

All raw receipts remain unchanged. Complete own-state, capacity and prefill
closure is separate from the eight failed real tasks; this is not admission.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'qwen4_frontier'))
import agentops_http_candidate as C
import agentops_http_window as W
import agentops_inherited_window as I
import agentops_http_selected as S
import agentops_numerical_policy as N


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path): return json.loads(Path(path).read_text())
def need(condition, reason):
    if not condition: raise RuntimeError(reason)


def inventory(root):
    files = sorted(path for path in root.rglob('*') if path.is_file())
    need(all(not path.is_symlink() for path in files), 'Regular immutable HTTP evidence required')
    return {path.relative_to(root).as_posix(): sha(path) for path in files}


def run(a):
    root = Path(a.window); evidence = Path(a.worker_evidence)
    before = inventory(root)
    receipt = load(root / 'receipt.private.json'); plan = load(a.plan)
    need(receipt['status'] == 'COMPLETE' and receipt['qualification'] == 'FAIL' and
         not receipt.get('errors') and receipt['plan_sha256'] == sha(a.plan), 'Completed negative composition window differs')
    need(plan.get('own_replay_contract') == receipt.get('own_replay_contract') == N.ADAPTIVE_REPLAY_CONTRACT,
         'Own replay contract must be declared in the immutable pre-execution plan')
    frontend_sources = {
        'serve/server.py': 'd4798614d72323b60c5f2941b5417f72705dfe835bb7beca0eacd40b74979f4c',
        'serve/test_request_accounting.py': 'c2a414e3bd9420619c2a3122329a03bb54960ac119f951fa8c1c1243cbd90f53',
    }
    renderer = receipt['candidate_before']['binding']['renderer']['renderer_files']
    repo = Path(__file__).resolve().parents[2]
    for name, digest in frontend_sources.items():
        need(renderer[name] == sha(repo / name) == digest, 'Pinned frontend accounting source differs: ' + name)
    manifest = load(C.pin(plan['manifest']))
    harness, binding = S.local_binding(plan, manifest)
    from protocol import canonical_message
    from compare import compare
    identity = {'source_commit': '475a0428e2ec887f9a21302d54ec766ad534500d',
                'elf_sha256': '3164faed01afc5ac4b2aa39cd012513cca791401ac266f177ad40ea50dda4aad',
                'config_sha256': '135a2de25e1a0febab371502234425f073f196d448c7051b7880a1cfb5912da1'}
    need(receipt['candidate_identity'] == identity, 'Expected frozen composition runtime identity')
    worker = load(evidence / '034-composition-live-agentops/receipt.private.json')
    terminal = load(evidence / 'jobs/034-composition-live-agentops.result.json')
    need(terminal['job_sha256'] == sha(evidence / 'jobs/034-composition-live-agentops.json') and
         terminal['returncode'] == 0 and not terminal['timed_out'] and terminal['cleanup_error'] is None,
         'Inherited worker terminal closure differs')
    need(worker == receipt['worker_closed'] and worker['status'] == 'COMPLETE' and
         worker['kfd_after'] == 'EMPTY' and worker['candidate_exit'] == 0,
         'Owned candidate closure differs')
    need(receipt['owned_forward_closed'] is True and
         receipt['sandboxes_before'] == receipt['sandboxes_after'] == {'containers': [], 'volumes': []},
         'Owned local resources not clean')
    N.require_http_closed(worker['candidate_closed'], N.COMPOSITION_PROFILE)
    runtime_root = Path(a.runtime_evidence)
    runtime_before = inventory(runtime_root)
    startup = runtime_root / 'numerical-bank-startup.private.log'
    final_log = runtime_root / 'numerical-runtime.private.log'
    normalize = lambda value: json.loads(json.dumps(value))
    banks = normalize(N.bank_witness(startup.read_text(), 'native-composition'))
    need(sha(startup) == receipt['candidate_before']['numerical_bank_log_sha256'] and
         banks == receipt['candidate_before']['numerical_resident_banks'],
         'Raw complete joint startup banks differ')
    need(sha(final_log) == worker['candidate_closed']['numerical_runtime_log_sha256'] and
         normalize(N.bank_witness(final_log.read_text(), 'native-composition')) == banks and
         N.runtime_witness(final_log.read_text(), 'native-composition') ==
         worker['candidate_closed']['numerical_runtime_witness'], 'Raw complete post-live banks/router consumers differ')
    lifecycle = load(runtime_root / 'candidate-lifecycle.private.json')
    need(lifecycle['status'] == 'COMPLETE' and lifecycle['owned_cleanup'] is True and
         lifecycle['before'] == lifecycle['after'] == receipt['candidate_before']['binding'],
         'Candidate process/profile did not remain identical through cleanup')
    job = load(evidence / 'jobs/034-composition-live-agentops.json')
    pin_record = load(runtime_root / 'original-job-pins-rehashed.private.json')
    need(pin_record == {'status': 'PASS_ORIGINAL_HTTP_JOB_PINS_REHASHED',
        'job_sha256': terminal['job_sha256'], 'pins': job['pins'], 'gpu_execution': False,
        'service_actions': False}, 'Original worker source/prerequisite pin rehash differs')
    package = load(root / 'own-package.private.json')
    need(package == load(root / 'live-r0/private/replay.json'), 'Own replay was not frozen from live-r0')
    replay = load(root / 'own-replay-r0/run.json')
    need(replay['identity'] == identity and replay['status'] == 'MISMATCH', 'Original raw replay changed')
    own = N.http_own_replay(replay, package, root / 'own-replay-r0/private', canonical_message,
                            harness.aggregate, N.COMPOSITION_PROFILE, plan['own_replay_contract'])
    need(own['request_count'] == 20 and own == receipt['own_replay'], 'Expected complete own replay request inventory')
    observed = load(a.observer_evidence)
    need(sha(a.observer_evidence) == '7ef08d90344534ad523256af262a942d7aeed1162453edbdb5d2eb703e5f575a',
         'Independent adaptive-policy source evidence changed')
    live = []; failures = []; accounting = []
    for repeat in range(2):
        directory = root / ('live-r' + str(repeat)); result = load(directory / 'run.json')
        W.admit_live_result(result, 1)
        need(result['identity'] == identity and result['implementation_sha256'] == binding['implementation_sha256'] and
             result['tasks'] == binding['tasks'] and result['sampling'] == W.SAMPLING and result['limits'] == W.LIMITS,
             'Live task/harness/identity differs')
        frozen = load(directory / 'private/replay.json')
        turns = {(task['task_id'], row['index']): row for task in result['results'] for row in task['turns']}
        turn_count = sum(len(task['turns']) for task in result['results'])
        frozen_keys = [(item['task_id'], item['index']) for item in frozen['rows']]
        need(len(turns) == turn_count == len(frozen_keys) == len(set(frozen_keys)) == 20 and
             set(turns) == set(frozen_keys), 'Live frozen request inventory differs or has duplicate turns')
        rows = []
        for item in frozen['rows']:
            key = (item['task_id'], item['index']); row = turns[key]
            need(item['expected_observation'] == row, 'Frozen live observation differs')
            turn = directory / 'private' / key[0] / ('turn-%02d' % key[1])
            need(load(turn / 'request.json') == item['request'] and
                 N.S.digest(N.S.encoded(item['request'])) == item['request_sha256'], 'Raw live request differs')
            raw = load(turn / 'response.json'); usage, timing, history = raw['usage'], raw['timings'], row['history']
            need(raw['request_sha256'] == item['request_sha256'] and raw['usage'] == item['expected_usage'] and
                 canonical_message(raw['message']) == item['expected_message'] and raw['finish_reason'] == row['finish_reason'],
                 'Frozen live response differs')
            N.http_raw_accounting(row, raw, item['request'])
            rows.append(row)
        accounting.append({'status': 'LIVE_RAW_ACCOUNTING_RECOMPUTED', 'rows': rows})
        for task in result['results']:
            private = load(directory / 'private' / task['task_id'] / 'summary.json')
            need(all(private.get(key) == task.get(key) for key in ('status', 'reason', 'detail', 'task_sha256', 'tool_calls', 'totals')),
                 'Private/public task result differs')
            if task['status'] != 'success':
                last = task['turns'][-1]
                raw = load(directory / 'private' / task['task_id'] / ('turn-%02d' % last['index']) / 'response.json')
                artifacts = load(directory / 'private' / task['task_id'] / 'final-artifacts.json')
                failure = {'round': repeat, 'task_id': task['task_id'], 'reason': task['reason'],
                           'detail': task.get('detail'), 'incomplete_request': task['incomplete_request'],
                           'tool_argument_errors': task['tool_argument_errors'],
                           'trajectory_sha256': task['trajectory_sha256'],
                           'final_workspace_sha256': task['final_workspace_sha256'],
                           'final_raw_response_sha256': sha(directory / 'private' / task['task_id'] /
                               ('turn-%02d' % last['index']) / 'response.json'),
                           'last_finish_reason': raw['finish_reason'], 'last_native_generated': last['engine_generated'],
                           'time_to_public_tests_pass_s': task['time_to_tests_pass_s']}
                need(task['incomplete_request'] is False and task['tool_argument_errors'] == 0,
                     'Failure classification must not hide transport/tool-argument errors')
                if task['task_id'] == 'admission':
                    need(task['reason'] == 'completion_token_limit' and raw['finish_reason'] == 'length' and
                         last['engine_generated'] == 4096 and 'NotImplementedError' in artifacts['app.py'],
                         'Observed completion-limit failure changed')
                    failure.update(classification='completion_limit_before_implementation',
                                   final_allowed_artifact_still_unimplemented=True)
                else:
                    backup = 'analysis.json.bak' if task['task_id'] == 'cache-audit' else 'app.py.orig'
                    original = 'analysis.json' if task['task_id'] == 'cache-audit' else 'app.py'
                    calls = raw['message'].get('tool_calls', [])
                    need(task['reason'] == 'BoundaryError' and task['detail'] == 'protected task files changed' and
                         raw['finish_reason'] == 'tool_calls' and len(calls) == 1 and
                         calls[0]['function']['name'] == 'shell', 'Observed boundary failure changed')
                    command = json.loads(calls[0]['function']['arguments'])['command']
                    need('cp ' + original + ' ' + backup in command,
                         'Raw failing tool call must contain the observed extra backup file')
                    failure.update(classification='boundary_failure_on_extra_backup_command',
                                   backup_name_in_raw_command=backup,
                                   scope='Harness reports illegal workspace change after this exact shell call; no rerun or acceptance relaxation')
                failures.append(failure)
        live.append(result)
    passed = sum(task['status'] == 'success' for result in live for task in result['results'])
    need(passed == 0 and len(failures) == 8 and
         receipt['task_counts'] == {'reference': 8, 'candidate': 8, 'candidate_pass': 0},
         'Expected all eight original task failures')
    for first, second in zip(live[0]['results'], live[1]['results']):
        need(all(first.get(k) == second.get(k) for k in ('task_id', 'reason', 'detail',
             'trajectory_sha256', 'final_workspace_sha256')), 'Repeated failure trajectory/artifact differs')
    totals = harness.aggregate([row for result in live for task in result['results'] for row in task['turns']])
    baseline = I.reference(plan, manifest, harness, binding)
    reference_totals = harness.aggregate([row for result in baseline['live'] for task in result['results'] for row in task['turns']])
    reference_ttcr = sum(task['ttcr_s'] for result in baseline['live'] for task in result['results'])
    need(receipt['totals'] == {'candidate': totals, 'reference': reference_totals} and
         receipt.get('ttcr_s') is None and all(result['total_ttcr_s'] is None for result in live),
         'Raw work/times differ or failed tasks were assigned successful TTCR')
    need(receipt['comparison'] == [compare(baseline['live'][i], live[i]) for i in range(2)] and
         receipt['all_tasks_successful_both_arms'] is False, 'Unchanged task comparison differs')
    need(sha(a.state_capacity) == '4f8b3e7698ae4459d64a3ead45a0cf636805b9ef88f24a2ffd590254fd7c199f',
         'Independently reparsed composition native closure differs')
    native = load(a.state_capacity)
    need(native['status'] == 'PASS_STATE_350K_AND_ACTUAL64K_FROM_RAW' and
         native['numerical_target'] == N.COMPOSITION_PROFILE and native['hardware']['state']['requests'] == 21 and
         native['hardware']['state']['raw_gdn_layer_witnesses'] == 570 and native['hardware']['capacity']['requests'] == 2 and
         native['hardware']['prefill']['requests'] == 6 and native['original_passing_receipts_unchanged'] is True,
         'Complete own-state/capacity/prefill scope differs')
    need(inventory(root) == before and inventory(runtime_root) == runtime_before,
         'Original HTTP or runtime raw receipts changed during CPU analysis')
    result = {'schema': 'qwen4.native-composition-http-negative-closure.v1', 'status': 'CLOSED_QUALITY_FAIL_WITH_EXACT_COMMITTED_REPLAY',
        'identity': identity, 'original_wrapper_status': receipt['status'], 'original_raw_replay_status': replay['status'],
        'original_contract_satisfied': True, 'quality_status': 'FAIL', 'tasks_passed': passed, 'tasks_total': 8,
        'task_failures': failures, 'own_replay_explanation': own, 'live_raw_accounting_valid': True,
        'live_request_counts': [len(row['rows']) for row in accounting], 'measured_live_totals': totals,
        'full_successful_task_ttcr_s': None, 'reference_successful_ttcr_s': reference_ttcr,
        'reference_totals': reference_totals, 'production_qualified': False,
        'native_prerequisites': {'status': native['status'], 'closure_sha256': sha(a.state_capacity),
             'actual64k_cost': native['hardware']['prefill']['checks']['actual64k_cost'],
             'quality_inheritance_claim': False},
        'joint_banks': banks, 'post_live_consumers': worker['candidate_closed']['numerical_runtime_witness'],
        'failure_counts': {'boundary_failure_on_extra_backup_command': 6, 'completion_limit_before_implementation': 2},
        'aggregate_speed_improvement_claim': False, 'changed_output_work_explicit': True,
        'prospective_contract_executed': plan['own_replay_contract'],
        'original_receipts_unchanged': True, 'owned_cleanup': True, 'gpu_execution': False, 'service_actions': False,
        'files_sha256': before, 'worker_evidence_sha256': inventory(evidence),
        'runtime_evidence_sha256': runtime_before,
        'plan_sha256': sha(a.plan), 'helper_sha256': sha(__file__),
        'independent_policy_source_evidence_sha256': sha(a.observer_evidence),
        'prospective_policy_helper_sha256': sha(N.__file__),
        'pinned_frontend_accounting_sources_sha256': frontend_sources,
        'accounting_semantics': {'output_tokens': 'API emitted tokens including inserted wrap-up/tool opening tokens',
                                 'engine_generated': 'Sum of native DONE generated across request segments; pooled throughput numerator',
                                 'length_finish': 'May be an early frontend stop, not proof of native budget exhaustion'}}
    with Path(a.out).open('x') as output: json.dump(result, output, sort_keys=True, indent=2); output.write('\n')
    print(json.dumps({key: result[key] for key in ('status', 'tasks_passed', 'tasks_total', 'measured_live_totals')}, sort_keys=True))
    print(json.dumps({'out': a.out, 'sha256': sha(a.out), 'raw_files': len(before)}, sort_keys=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('window', 'plan', 'worker-evidence', 'runtime-evidence', 'observer-evidence', 'state-capacity', 'out'): parser.add_argument('--' + name, required=True)
    run(parser.parse_args())
