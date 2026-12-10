#!/usr/bin/env python3
"""CPU reparse of R13 phase W4A4 live quality and its own-replay contract.

All raw receipts remain unchanged. The same frozen runtime has independent
short/state/350K and actual64K gates; production installation is still separate.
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
    need(receipt['status'] == 'COMPLETE' and receipt['qualification'] == 'PASS' and
         not receipt.get('errors') and receipt['plan_sha256'] == sha(a.plan), 'Completed phase window differs')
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
    identity = {'source_commit': '96d59d2632657e5e281116c37a8bf837dcfd568c',
                'elf_sha256': '53630831c0956da2bd10ab4e78a7d90582b2782001199be71ccb6a9f3e7b7707',
                'config_sha256': 'cb80b0b3c7beccfcd83fbe02f096ea2abdab24afe7e7bc4738d718f59ea54dfc'}
    need(receipt['candidate_identity'] == identity, 'Expected frozen phase runtime identity')
    worker = load(evidence / '044-w4a4-phase-live-agentops/receipt.private.json')
    terminal = load(evidence / 'jobs/044-w4a4-phase-live-agentops.result.json')
    need(terminal['job_sha256'] == sha(evidence / 'jobs/044-w4a4-phase-live-agentops.json') and
         terminal['returncode'] == 0 and not terminal['timed_out'] and terminal['cleanup_error'] is None,
         'Inherited worker terminal closure differs')
    need(worker == receipt['worker_closed'] and worker['status'] == 'COMPLETE' and
         worker['kfd_after'] == 'EMPTY' and worker['candidate_exit'] == 0 and
         worker['candidate_closed'] == {'status': 'COMPLETE', 'owned_cleanup': True, 'production_selected': False},
         'Owned candidate closure differs')
    need(receipt['owned_forward_closed'] is True and
         receipt['sandboxes_before'] == receipt['sandboxes_after'] == {'containers': [], 'volumes': []},
         'Owned local resources not clean')
    package = load(root / 'own-package.private.json')
    need(package == load(root / 'live-r0/private/replay.json'), 'Own replay was not frozen from live-r0')
    replay = load(root / 'own-replay-r0/run.json')
    need(replay['identity'] == identity and replay['status'] == 'MISMATCH', 'Original raw replay changed')
    own = N.http_own_replay(replay, package, root / 'own-replay-r0/private', canonical_message,
                            harness.aggregate, N.W4A4_PHASE_PROFILE, plan['own_replay_contract'])
    need(own['request_count'] == 26 and own == receipt['own_replay'], 'Expected complete own replay request inventory')
    observed = load(a.observer_evidence)
    need(sha(a.observer_evidence) == '7ef08d90344534ad523256af262a942d7aeed1162453edbdb5d2eb703e5f575a',
         'Independent adaptive-policy source evidence changed')
    live = []; failures = []; accounting = []
    for repeat in range(2):
        directory = root / ('live-r' + str(repeat)); result = load(directory / 'run.json')
        W.admit_live_result(result, 0)
        need(result['identity'] == identity and result['implementation_sha256'] == binding['implementation_sha256'] and
             result['tasks'] == binding['tasks'] and result['sampling'] == W.SAMPLING and result['limits'] == W.LIMITS,
             'Live task/harness/identity differs')
        frozen = load(directory / 'private/replay.json')
        turns = {(task['task_id'], row['index']): row for task in result['results'] for row in task['turns']}
        turn_count = sum(len(task['turns']) for task in result['results'])
        frozen_keys = [(item['task_id'], item['index']) for item in frozen['rows']]
        need(len(turns) == turn_count == len(frozen_keys) == len(set(frozen_keys)) == 26 and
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
                failures.append({'round': repeat, 'task_id': task['task_id'], 'reason': task['reason'], 'detail': task['detail']})
        live.append(result)
    passed = sum(task['status'] == 'success' for result in live for task in result['results'])
    need(passed == 8 and not failures and receipt['task_counts'] == {'reference': 8, 'candidate': 8, 'candidate_pass': 8},
         'Expected all eight unchanged real tasks to pass independent acceptance')
    totals = harness.aggregate([row for result in live for task in result['results'] for row in task['turns']])
    baseline = I.reference(plan, manifest, harness, binding)
    reference_totals = harness.aggregate([row for result in baseline['live'] for task in result['results'] for row in task['turns']])
    ttcr = {key: sum(task['ttcr_s'] for result in results for task in result['results'])
            for key, results in [('candidate', live), ('reference', baseline['live'])]}
    need(receipt['totals'] == {'candidate': totals, 'reference': reference_totals} and receipt['ttcr_s'] == ttcr,
         'Raw pooled native work, measured times or complete successful TTCR differ from receipt')
    need(receipt['comparison'] == [compare(baseline['live'][i], live[i]) for i in range(2)] and
         receipt['all_tasks_successful_both_arms'] is True, 'Actual unchanged task comparison differs')
    need(inventory(root) == before, 'Original HTTP receipts changed during CPU analysis')
    need(sha(a.state_capacity) == '1d01485f6c7d9326f08f4ac0ceaf99db2ea1f0dec73ed15006b0cb025085851f',
         'Independently reparsed phase state/capacity closure differs')
    native = load(a.state_capacity)
    need(native['status'] == 'PASS_STATE_AND_350K_FROM_RAW' and native['numerical_target'] == N.W4A4_PHASE_PROFILE and
         native['hardware']['state']['requests'] == 21 and native['hardware']['state']['raw_gdn_layer_witnesses'] == 570 and
         native['hardware']['capacity']['requests'] == 2 and native['original_passing_receipts_unchanged'] is True,
         'Complete phase state and350K scope differs')
    need(sha(a.cost_receipt) == '2750ecf0c4ae52a5182ff930cc7e81e4197d7d4221965562048a52559ea0274b',
         'Original R12 actual64K phase receipt differs')
    cost = load(a.cost_receipt); decision = cost['decision']
    need(cost['status'] == 'PASS_PREFILL_COST_MEASUREMENT' and cost['native_returncode'] == 0 and cost['kfd_after'] == 'EMPTY' and
         decision['status'] == 'PASS_EARLY_PREFILL_COST' and decision['rows_per_arm'] == 2 and
         decision['input_tokens_per_row'] == 65536 and decision['generation_cap'] == 32 and
         decision['maximum_ratio'] == 1.05 and decision['ratio_candidate_over_selected'] ==
         decision['pooled_pp_ms']['candidate'] / decision['pooled_pp_ms']['reference'] <= 1.05,
         'Actual matched64K cost bound differs')
    need(totals['tg_tps'] > reference_totals['tg_tps'] and ttcr['candidate'] < ttcr['reference'],
         'Phase target did not improve actual live throughput and complete successful TTCR')
    result = {'schema': 'qwen4.w4a4-phase-http-closure.v1', 'status': 'CLOSED_QUALITY_PASS_WITH_EXACT_COMMITTED_REPLAY',
        'identity': identity, 'original_wrapper_status': receipt['status'], 'original_raw_replay_status': replay['status'],
        'original_contract_satisfied': True, 'quality_status': 'PASS', 'tasks_passed': passed, 'tasks_total': 8,
        'task_failures': failures, 'own_replay_explanation': own, 'live_raw_accounting_valid': True,
        'live_request_counts': [len(row['rows']) for row in accounting], 'measured_live_totals': totals,
        'full_successful_task_ttcr_s': ttcr, 'reference_totals': reference_totals, 'production_qualified': False,
        'release_candidate_gates': {'status': 'PASS_ALL_PHASE_GATES', 'state_capacity_closure_sha256': sha(a.state_capacity),
             'actual64k_receipt_sha256': sha(a.cost_receipt), 'actual64k_cost': decision,
             'changed_output_work_explicit': True, 'deployment_pending': True},
        'prospective_contract_executed': plan['own_replay_contract'],
        'original_receipts_unchanged': True, 'owned_cleanup': True, 'gpu_execution': False, 'service_actions': False,
        'files_sha256': before, 'worker_evidence_sha256': inventory(evidence),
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
    for name in ('window', 'plan', 'worker-evidence', 'observer-evidence', 'state-capacity', 'cost-receipt', 'out'): parser.add_argument('--' + name, required=True)
    run(parser.parse_args())
