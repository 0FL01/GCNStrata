#!/usr/bin/env python3
"""CPU explanation of preserved R11/044 quality and strict-replay failures.

This does not rerun GPUs, change the historical contract, or qualify a release.
It separates exact committed results, measured adaptive draft work and the
independent real-task quality failure using the original raw HTTP responses.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'qwen4_frontier'))
import agentops_http_candidate as C
import agentops_http_window as W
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
    need(receipt['status'] == 'ERROR' and receipt['qualification'] == 'FAIL' and
         receipt['detail'] == 'Own-target replay must reproduce every application response and counter' and
         receipt['plan_sha256'] == sha(a.plan), 'Original strict failure changed')
    need(receipt['errors'] == [{'type': 'RuntimeError', 'detail': receipt['detail']}], 'Unexpected original window error')
    need('own_replay_contract' not in plan, 'Historical window already declared another contract')
    manifest = load(C.pin(plan['manifest']))
    harness, binding = S.local_binding(plan, manifest)
    from protocol import canonical_message
    identity = {'source_commit': '3f572333ea2bd9280e69f961b564ad3bf5fea66c',
                'elf_sha256': '89178c2c447babd66426b549e1adad50c77d1ae9da7c8f83545f69312916bb50',
                'config_sha256': '94275d466c42e81523dfdddab9030e574b0617cb103684e72423ef900d209091'}
    need(receipt['candidate_identity'] == identity, 'Expected historical W4A4 v1 identity')
    worker = load(evidence / '044-w4a4-live-agentops/receipt.private.json')
    terminal = load(evidence / 'jobs/044-w4a4-live-agentops.result.json')
    need(terminal['job_sha256'] == sha(evidence / 'jobs/044-w4a4-live-agentops.json') and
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
                            harness.aggregate, N.W4A4_PROFILE, N.ADAPTIVE_REPLAY_CONTRACT)
    need(own['request_count'] == 25, 'Expected complete own replay request inventory')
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
        need(len(turns) == len(frozen['rows']), 'Live frozen request inventory differs')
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
            counts = {'fresh_tokens': ('prompt_read', 'prompt_n'), 'reused_tokens': ('reused', 'cache_n'),
                      'engine_generated': ('engine_generated', 'predicted_n'),
                      'draft_offered': ('drafts_offered', 'draft_n'), 'draft_accepted': ('drafts_accepted', 'draft_n_accepted')}
            for name, (hkey, tkey) in counts.items():
                need(type(row[name]) is int and row[name] >= 0 and row[name] == history[hkey] == timing[tkey],
                     'Live raw accounting differs: ' + name)
            need(type(row['output_tokens']) is int and row['output_tokens'] == history['output_tokens'] == usage['completion_tokens'] and
                 usage['prompt_tokens'] == history['prompt_total'] == row['fresh_tokens'] + row['reused_tokens'] and
                 usage['total_tokens'] == usage['prompt_tokens'] + usage['completion_tokens'] and
                 usage.get('prompt_tokens_details', {}).get('cached_tokens', 0) == row['reused_tokens'], 'Live raw usage differs')
            need(0 <= row['output_tokens'] <= row['engine_generated'] <= item['request']['max_tokens'] and
                 0 <= row['draft_accepted'] <= row['draft_offered'], 'Live fixed work budget differs')
            need(row['decode_ms'] == timing['predicted_ms'] and row['prefill_ms'] == timing['prompt_ms'] and
                 row['http_s'] == raw['http_s'] and row['ttft_s'] == raw['ttft_s'], 'Live raw timings differ')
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
    need(passed == 6 and len(failures) == 2 and all(row['task_id'] == 'retry-debug' and
         row['reason'] == 'BoundaryError' and row['detail'] == 'protected task files changed' for row in failures),
         'Expected original six-of-eight real-task quality failure')
    totals = harness.aggregate([row for result in live for task in result['results'] for row in task['turns']])
    need(inventory(root) == before, 'Original HTTP receipts changed during CPU analysis')
    result = {'schema': 'qwen4.w4a4-http-negative-closure.v1', 'status': 'CLOSED_QUALITY_FAIL_WITH_EXACT_COMMITTED_REPLAY',
        'identity': identity, 'original_strict_status': receipt['status'], 'original_raw_replay_status': replay['status'],
        'original_contract_satisfied': False, 'quality_status': 'FAIL', 'tasks_passed': passed, 'tasks_total': 8,
        'task_failures': failures, 'own_replay_explanation': own, 'live_raw_accounting_valid': True,
        'live_request_counts': [len(row['rows']) for row in accounting], 'measured_live_totals': totals,
        'full_successful_task_ttcr_s': None, 'production_qualified': False,
        'prospective_contract_used_only_for_explanation': N.ADAPTIVE_REPLAY_CONTRACT,
        'original_receipts_unchanged': True, 'owned_cleanup': True, 'gpu_execution': False, 'service_actions': False,
        'files_sha256': before, 'worker_evidence_sha256': inventory(evidence),
        'plan_sha256': sha(a.plan), 'helper_sha256': sha(__file__),
        'independent_policy_source_evidence_sha256': sha(a.observer_evidence),
        'prospective_policy_helper_sha256': sha(N.__file__)}
    with Path(a.out).open('x') as output: json.dump(result, output, sort_keys=True, indent=2); output.write('\n')
    print(json.dumps({key: result[key] for key in ('status', 'tasks_passed', 'tasks_total', 'measured_live_totals')}, sort_keys=True))
    print(json.dumps({'out': a.out, 'sha256': sha(a.out), 'raw_files': len(before)}, sort_keys=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('window', 'plan', 'worker-evidence', 'observer-evidence', 'out'): parser.add_argument('--' + name, required=True)
    run(parser.parse_args())
