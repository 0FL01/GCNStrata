"""Explicit Qwen4 MTP4 -> adaptive DFlash2 B8 policy admission and replay proof.

This companion does not change the qualified tools/agentops implementation or
rewrite its raw MISMATCH status when intentional draft counters differ.
"""
import copy
import hashlib
import json
import math
from pathlib import Path
import re

PROFILE = 'qwen4-dflash2-adaptive-v1'
MTP_ENV = {'STRATA_QWEN4_MTP_PREFILL_PIPE': '2', 'STRATA_QWEN4_MTP_PREFILL8': '1',
           'STRATA_MTP_STAGE0': '1', 'STRATA_QWEN4_MTP_HIDDEN_BATCH': '1'}
WORK = ('fresh_tokens', 'reused_tokens', 'output_tokens', 'engine_generated')
COUNTERS = WORK + ('draft_offered', 'draft_accepted')


def need(value, reason):
    if not value:
        raise RuntimeError(reason)


def encoded(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n').encode()


def digest(value):
    return hashlib.sha256(value if isinstance(value, bytes) else encoded(value)).hexdigest()


def option(args, name):
    need(args.count(name) == 1 and args.index(name) + 1 < len(args), 'Unique option required: ' + name)
    return args[args.index(name) + 1]


def artifact_closure(policy):
    """The mixed native loader opens Q4, Q8 sensitive weights and BF16 books."""
    need(isinstance(policy, dict) and set(policy) == {'kind', 'drafter', 'companions'} and policy['kind'] == PROFILE,
         'Explicit supported speculative transition required')
    companions = policy['companions']
    need(isinstance(companions, dict) and set(companions) == {'Q8_0', 'BF16'},
         'Mixed DFlash2 requires both Q8_0 and BF16 companion pins')
    artifacts = [policy['drafter'], companions['Q8_0'], companions['BF16']]
    for artifact in artifacts:
        need(isinstance(artifact, dict) and set(artifact) == {'path', 'sha256'} and
             isinstance(artifact['sha256'], str) and re.fullmatch('[0-9a-f]{64}', artifact['sha256']) and
             isinstance(artifact['path'], str) and re.fullmatch('/[A-Za-z0-9_./-]+', artifact['path']) and
             '..' not in Path(artifact['path']).parts, 'Immutable DFlash2 artifact pin required')
    path = artifacts[0]['path']
    need(path.endswith('Q4_0.gguf'), 'Mixed native loader requires a Q4_0.gguf main filename')
    stem = path[:-len('Q4_0.gguf')]
    need(all(companions[key]['path'] == stem + key + '.gguf' for key in ('Q8_0', 'BF16')),
         'Companion paths must match the native mixed-loader sibling names')
    return artifacts


def config_transition(base, candidate, policy):
    artifact = artifact_closure(policy)[0]
    need(base.get('exe') == '/qualified-strata' and base.get('log') == '/dev/stderr', 'Selected executable/log differs')
    args = list(base['args'])
    need(option(args, '--spec') == '4' and option(args, '--pipeline-windows') == '0' and
         option(args, '--prompt-cache') == '0', 'Transition requires the qualified MTP4 PW0 cache0 baseline')
    need(option(args, '--mtp') and option(args, '--mtp-window') == '32768', 'Qualified MTP baseline required')
    for key in ('--mtp', '--mtp-window'):
        at = args.index(key)
        del args[at:at + 2]
    args[args.index('--spec') + 1] = '8'
    expected = copy.deepcopy(base)
    expected['args'] = args
    for key, value in MTP_ENV.items():
        need(expected['env'].pop(key, None) == value, 'Qualified MTP control differs: ' + key)
    delta = {'STRATA_DFLASH2': artifact['path'], 'STRATA_DFLASH2_TARGET': option(base['args'], '--native'),
             'STRATA_DFLASH2_QWEN_HEAD': 'q8', 'STRATA_DFLASH2_QWEN_PROFILE': 'mixed',
             'STRATA_DFLASH2_QWEN_FAST': '1', 'STRATA_DFLASH2_T': '0'}
    need(not set(delta) & set(expected['env']), 'Unexpected preexisting DFlash2 controls')
    expected['env'].update(delta)
    need(candidate == expected, 'Candidate differs beyond the explicit MTP4 -> adaptive DFlash2 transition')
    return delta


def state_policy_matches(recorded, policy, mounts):
    """Admit the original native directory bind without rewriting its receipt."""
    artifacts = artifact_closure(policy)
    if recorded == policy:
        return True
    legacy = {'kind': policy['kind'], 'drafter': policy['drafter']}
    return (recorded == legacy and isinstance(mounts, list) and
            str(Path(artifacts[0]['path']).parent) in mounts)


def runtime_transition(before, after):
    need(before['runtime_policy'].get('spec') == 4 and after['runtime_policy'].get('spec') == 8,
         'Observed speculative policy differs')
    expected = dict(before['runtime_policy'], spec=8)
    need(after['runtime_policy'] == expected, 'Non-spec runtime properties changed')
    need(after['base_argv_sha256'] == before['argv_sha256'] and
         after['base_environment_sha256'] == before['environment_sha256'],
         'Resolved baseline argv/environment differ beyond the admitted transition')


def replay_compare(a, b, package, response_root, canonical_message, aggregate):
    for key in ('kind', 'implementation_sha256', 'tasks', 'sampling', 'limits', 'package_sha256'):
        need(a[key] == b[key], 'Unmatched replay field: ' + key)
    need(a['kind'] == 'agentops-replay' and a['status'] == 'PASS' and b['status'] in ('PASS', 'MISMATCH'),
         'Completed raw replay records required')
    need(a['package_sha256'] == digest(package), 'Frozen replay package differs')
    need(len(a['rows']) == len(b['rows']) == len(package['rows']) > 0, 'Incomplete replay rows')
    need(a.get('input_witness_sha256') and b.get('input_witness_sha256'), 'Both rendered-input witnesses required')
    need(b['runtime_policy'] == dict(a['runtime_policy'], spec=8) and a['runtime_policy'].get('spec') == 4,
         'Replay has an unqualified policy change')
    rows = []
    for number, (old, new, frozen) in enumerate(zip(a['rows'], b['rows'], package['rows']), 1):
        need(all(old[key] == new[key] == frozen[key] for key in ('task_id', 'index', 'request_sha256')),
             'Frozen request/order differs')
        need(digest(encoded(frozen['request'])) == frozen['request_sha256'], 'Frozen HTTP bytes differ')
        need(re.fullmatch('[0-9a-f]{64}', old.get('input_ids_sha256') or '') and
             old['input_ids_sha256'] == new.get('input_ids_sha256'), 'Rendered token IDs differ')
        expected = frozen['expected_observation']
        need(all(old[key] == new[key] == expected[key] for key in WORK), 'Generated/output/cache work differs')
        need(all(old[key] == expected[key] for key in COUNTERS), 'Baseline is not exact frozen work')
        need(all(old[key] for key in ('application_exact', 'usage_exact', 'counters_exact')) and
             new['application_exact'] is True and new['usage_exact'] is True, 'Application/usage differs')
        need(new['counters_exact'] == all(new[key] == expected[key] for key in COUNTERS), 'Raw counter verdict inconsistent')
        need(type(new['draft_offered']) is int and type(new['draft_accepted']) is int and
             0 <= new['draft_accepted'] <= new['draft_offered'], 'Draft accounting invalid')
        for key in ('decode_ms', 'prefill_ms', 'http_s', 'ttft_s'):
            need(isinstance(new[key], (int, float)) and math.isfinite(new[key]) and new[key] >= 0,
                 'Invalid measured timing: ' + key)
        response = json.loads((Path(response_root) / ('response-%04d.json' % number)).read_text())
        need(response['request_sha256'] == frozen['request_sha256'] and
             response['usage'] == frozen['expected_usage'] and
             canonical_message(response['message']) == frozen['expected_message'] and
             response['finish_reason'] == expected['finish_reason'] and
             response['model'] == frozen['request']['model'], 'Raw HTTP response/finish/usage differs')
        rows.append({'task_id': new['task_id'], 'index': new['index'], 'exact_target_work': True,
                     'baseline_draft': {key: old[key] for key in COUNTERS[4:]},
                     'candidate_draft': {key: new[key] for key in COUNTERS[4:]}})
    need(a['totals'] == aggregate(a['rows']) and b['totals'] == aggregate(b['rows']), 'Pooled totals not reproducible')
    raw_pass = all(x[k] for x in b['rows'] for k in ('application_exact', 'usage_exact', 'counters_exact'))
    need(b['status'] == ('PASS' if raw_pass else 'MISMATCH'), 'Raw replay status inconsistent')
    return {'schema': 1, 'kind': 'agentops-explicit-spec-policy-comparison', 'status': 'EXACT_TARGET_WORK_PASS',
            'comparison_scope': 'policy+runtime', 'policy': PROFILE, 'rows': rows,
            'all_rows_application_exact': True, 'raw_harness_status': b['status'], 'raw_receipts_unchanged': True,
            'ignored_for_equality_only': list(COUNTERS[4:]), 'baseline_totals': a['totals'], 'candidate_totals': b['totals'],
            'metric': '1000 * actually generated tokens / sum decode_ms; one serial request stream',
            'semantic_success': None, 'ttcr_measured': False,
            'input_identity': 'CPU-rendered token IDs and exact HTTP bytes; no native input-buffer claim'}
