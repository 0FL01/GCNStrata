"""Explicit own-target numerical release admission; legacy promotion is unchanged."""
from pathlib import Path
import math

import agentops_http_candidate as C
import agentops_numerical_policy as N

KIND = 'qwen4-dflash2-numerical-production-v1'
PROFILE = N.W4A4_PHASE_PROFILE
TRANSITION = {'kind': PROFILE, 'environment_delta': {'STRATA_Q4_W4A4': 'g16-g32pp'}}
THRESHOLDS = {'max_ttcr_ratio': 1.0, 'min_live_gain': 1.05,
              'max_prefill_ratio': 1.05, 'min_installed_tg_ratio': .95}
need, load, sha = C.need, C.load, C.sha


def transition(plan):
    need(plan.get('kind') == KIND and plan.get('numerical_transition') == TRANSITION and
         plan.get('own_replay_contract') == N.ADAPTIVE_REPLAY_CONTRACT,
         'Explicit phase arithmetic and prospective own replay contract required')
    need(not any(k in plan for k in ('kernel_transition', 'head_transition', 'alternate_mtp1207')),
         'Numerical release cannot inherit another arithmetic or MTP admission')
    need(plan.get('thresholds') == THRESHOLDS, 'Numerical release bounds differ')


def file_set(root, expected):
    need(isinstance(expected, dict) and expected, 'Nonempty exact evidence inventory required')
    for name, digest in expected.items():
        relative = Path(name)
        need(not relative.is_absolute() and '..' not in relative.parts, 'Unsafe evidence path')
        need(sha(root / relative) == digest, 'Raw qualification evidence changed: ' + name)
    observed = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
    need(observed == set(expected), 'Raw evidence inventory gained or lost a file')


def reviewed_closure(root, name, expected_status, review_status):
    value = load(root / (name + '.json'))
    review = load(root / (name + '-root-review.json'))
    need(review['status'] == review_status and review['closure_sha256'] == sha(root / (name + '.json')) and
         review['gpu_execution'] is False and review['service_actions'] is False and
         value['status'] == expected_status and
         value.get('original_receipts_unchanged', value.get('original_passing_receipts_unchanged')) is True,
         'Independent exact raw closure review differs')
    return value


def campaign_closed(plan):
    item = plan['campaign_closure']; C.pin(item)
    check_campaign_recovery(plan, load(item['path']), 'R13')


def check_campaign_recovery(plan, closed, campaign):
    before = plan['before']
    identity = {'source_commit': before['source_commit'], 'elf_sha256': before['binary']['sha256'],
                'config_sha256': before['config']['sha256']}
    need(closed['status'] == 'CLOSED_RECOVERED_SELECTED_PRODUCTION' and
         closed['worker']['error'] is None and closed['worker']['stopping'] is False and
         closed['worker']['stop_reason'] is None and not closed['worker']['pending_jobs'] and
         not closed['worker']['unresolved_jobs'] and
         closed['counts']['submitted'] == closed['worker']['jobs_completed'] == len(closed['results']) and
         closed['campaign'] == campaign and closed['lease_exit'] == 0 and
         closed['counts']['unresolved'] == closed['counts']['timed_out'] == 0 and
         closed['production']['identity'] == identity and
         closed['production']['healthy_loaded_idle'] is True and
         closed['production']['old_owner_processes_gone'] is True and
         closed['production']['selection_changed'] is False and
         closed['production']['authenticated_smoke_and_unauthenticated_rejection'] is True and
         all(x['cleanup_error'] is None and x['timed_out'] is False for x in closed['results']),
         'Closed campaign and exact restored selected service required')


def native_admission(plan, root, manifest):
    native = reviewed_closure(root, 'native/state-capacity', 'PASS_STATE_AND_350K_FROM_RAW',
        'PASS_SOURCE_REVIEW_AND_EXACT_INDEPENDENT_RAW_RECOMPUTE')
    need(native['numerical_target'] == PROFILE and native['original_passing_receipts_unchanged'] is True,
         'State/capacity numerical target differs')
    # The independent reader already reparsed these exact full-state/log bytes.
    # Rehash its complete source, plan, raw and terminal-result closure on this host.
    for name, digest in native['files_sha256'].items():
        need(sha(name) == digest, 'Native raw closure changed: ' + name)
    hardware = native['hardware']; state = hardware['state']; capacity = hardware['capacity']
    need(state['hardware_status'] == 'NUMERICAL_OWN_TARGET_STATE_AND_ROLLBACK_PASS' and
         state['requests'] == 21 and state['raw_gdn_layer_witnesses'] == 570 and
         state['typed_observer']['owners'] == 4 and state['typed_observer']['rows'] == 30 and
         state['typed_observer']['protocol'] == 'qwen4.full-canonical-gdn-state.v1' and
         capacity['hardware_status'] == 'NUMERICAL_CAPACITY_EXECUTED' and capacity['requests'] == 2 and
         all(x['original_job_returncode'] == 0 for x in (state, capacity)),
         'Complete own-state/rollback and actual 350K coverage required')
    summary = load(root / 'native/state.json')
    need(sha(root / 'native/state.json') == state['native_summary_sha256'] and
         sha(root / 'native/capacity.json') == capacity['native_summary_sha256'],
         'Native summaries do not match the independent raw closure')
    recipe = manifest['recipe']
    N.http_state_gate(summary, recipe['production'], recipe['candidate'], recipe['candidate']['speculative_policy'])
    raw_capacity = load(root / 'native/capacity.json')
    candidate = raw_capacity['identity']['plan']['candidate']
    need(all(candidate[k] == v for k, v in plan['identity'].items()) and
         raw_capacity['identity']['plan']['numerical_transition'] == plan['numerical_transition'] and
         {a['arm'] for a in raw_capacity['arms']} == {'reference', 'candidate'},
         'Actual capacity runtime identity differs')
    for arm in raw_capacity['arms']:
        row = arm['rows']['capacity/349000']
        need(row['n'] == row['read_n'] == 349000 and row['generated'] == 16 and row['reused'] == 0 and
             row['tail']['experts_streamed'] == '0', 'Complete actual 349000+16 resident capacity required')
    cost = load(root / 'native/prefill-cost.json'); decision = cost['decision']
    need(cost['status'] == 'PASS_PREFILL_COST_MEASUREMENT' and cost['native_returncode'] == 0 and
         cost['kfd_after'] == 'EMPTY' and decision['status'] == 'PASS_EARLY_PREFILL_COST' and
         decision['rows_per_arm'] == 2 and decision['input_tokens_per_row'] == 65536 and
         decision['generation_cap'] == 32 and decision['maximum_ratio'] == THRESHOLDS['max_prefill_ratio'],
         'Actual matched 64K cost decision required')
    ratio = decision['pooled_pp_ms']['candidate'] / decision['pooled_pp_ms']['reference']
    need(math.isfinite(ratio) and ratio == decision['ratio_candidate_over_selected'] <= THRESHOLDS['max_prefill_ratio'],
         'Actual prefill regression exceeds its frozen bound')
    return {'state_capacity': hardware, 'actual64k': decision,
            'state_capacity_closure_sha256': sha(root / 'native/state-capacity.json'),
            'actual64k_receipt_sha256': sha(root / 'native/prefill-cost.json'),
            'old_target_equality_claim': False}


def http_admission(plan, root, harness, native):
    from protocol import canonical_message
    from compare import compare
    closed = reviewed_closure(root, 'http-closure',
        'CLOSED_QUALITY_PASS_WITH_EXACT_COMMITTED_REPLAY',
        'PASS_SOURCE_REVIEW_AND_INDEPENDENT_EXACT_RAW_HTTP_RECOMPUTE')
    need(closed['identity'] == plan['identity'] and closed['quality_status'] == 'PASS' and
         closed['tasks_passed'] == closed['tasks_total'] == 8 and not closed['task_failures'] and
         closed['original_contract_satisfied'] is True and closed['owned_cleanup'] is True and
         closed['prospective_contract_executed'] == plan['own_replay_contract'],
         'Complete unchanged real tasks and original own replay contract required')
    gates = closed['release_candidate_gates']
    need(gates['status'] == 'PASS_ALL_PHASE_GATES' and
         gates['state_capacity_closure_sha256'] == native['state_capacity_closure_sha256'] and
         gates['actual64k_receipt_sha256'] == native['actual64k_receipt_sha256'] and
         gates['actual64k_cost'] == native['actual64k'] and gates['changed_output_work_explicit'] is True,
         'HTTP closure does not bind every native gate')
    file_set(root / 'http', closed['files_sha256'])
    file_set(root / 'worker-http', closed['worker_evidence_sha256'])
    receipt = load(root / 'http/receipt.private.json')
    need(receipt['plan_sha256'] == closed['plan_sha256'] and receipt['candidate_identity'] == plan['identity'] and
         receipt['status'] == 'COMPLETE' and receipt['qualification'] == 'PASS' and
         receipt['manifest_sha256'] == plan['http_manifest']['sha256'],
         'Original HTTP window identity/binding differs')
    file_set(root / 'baseline', plan['baseline_files'])
    selected = load(root / 'selected-qualification.private.json')
    before = plan['before']
    old_identity = {'source_commit': before['source_commit'], 'elf_sha256': before['binary']['sha256'],
                    'config_sha256': before['config']['sha256']}
    need(selected['status'] == 'PASS' and selected['detail_status'] == 'QUALIFIED_PRODUCTION_PASS' and
         selected['identity'] == old_identity and selected['compose_sha256'] == before['compose']['sha256'] and
         selected['image'] == before['image'], 'Actually selected qualified reference differs')
    live = []; baseline = []
    for name in ('live-r0', 'live-r1'):
        new = load(root / 'http' / name / 'run.json')
        old = load(root / 'baseline' / name / 'run.json')
        for run, identity in ((new, plan['identity']), (old, old_identity)):
            need(run['status'] == 'PASS' and run['identity'] == identity and len(run['results']) == 4 and
                 all(x['status'] == 'success' and math.isfinite(x['ttcr_s']) and x['ttcr_s'] > 0
                     for x in run['results']), 'All eight actual tasks must finish successfully')
        need(all(new[k] == old[k] for k in ('tasks', 'sampling', 'limits', 'implementation_sha256', 'runtime_policy')) and
             new['implementation_sha256'] == plan['harness_implementation_sha256'],
             'Live tasks, policy, budget or harness changed')
        need([(x['task_id'], x['task_sha256']) for x in new['results']] ==
             [(x['task_id'], x['task_sha256']) for x in old['results']], 'Task acceptance inputs changed')
        live.append(new); baseline.append(old)
    need(receipt['comparison'] == [compare(old, new) for old, new in zip(baseline, live)],
         'Retained task comparison is not reproducible')
    def totals(runs):
        return harness.aggregate([t for r in runs for x in r['results'] for t in x['turns']])
    actual, reference = totals(live), totals(baseline)
    ttcr = sum(x['ttcr_s'] for r in live for x in r['results'])
    old_ttcr = sum(x['ttcr_s'] for r in baseline for x in r['results'])
    need(actual == closed['measured_live_totals'] and reference == closed['reference_totals'] and
         closed['full_successful_task_ttcr_s'] == {'candidate': ttcr, 'reference': old_ttcr} and
         selected['admission']['http']['live_pooled'] == reference and
         selected['admission']['http']['live_ttcr_total_s'] == old_ttcr,
         'Native generated work, live timing or selected baseline differs')
    need(actual['tg_tps'] >= THRESHOLDS['min_live_gain'] * reference['tg_tps'] and
         ttcr <= THRESHOLDS['max_ttcr_ratio'] * old_ttcr,
         'Useful live throughput and complete successful task time must improve')
    package = load(root / 'replay-package.json')
    need(package == load(root / 'http/own-package.private.json') ==
         load(root / 'http/live-r0/private/replay.json'), 'Install replay must be the actual new target live package')
    replay = load(root / 'http/own-replay-r0/run.json')
    own = N.http_own_replay(replay, package, root / 'http/own-replay-r0/private',
                           canonical_message, harness.aggregate, PROFILE, plan['own_replay_contract'])
    need(own == closed['own_replay_explanation'] == receipt['own_replay'] and own['request_count'] == 26,
         'Own committed/application/usage/finish proof differs')
    return {'live_pooled': actual, 'baseline_live_pooled': reference, 'live_ttcr_total_s': ttcr,
            'baseline_live_ttcr_total_s': old_ttcr, 'ttcr_ratio': ttcr / old_ttcr,
            'live_tg_ratio': actual['tg_tps'] / reference['tg_tps'], 'tasks_passed': 8,
            'own_replay': own, 'frozen_replay': own['totals'], 'replay_requests': own['request_count'],
            'changed_output_work_explicit': True, 'old_target_equality_claim': False,
            'raw_replay_status': replay['status'], 'qualification_closure_sha256': sha(root / 'http-closure.json')}


def preserved_alternate(plan, root):
    """Keep the qualified MTP config paired with its original e12 ELF."""
    item = plan['preserved_alternate_mtp1207']; selected = load(root / 'selected-qualification.private.json')
    alternate = selected['alternate_mtp1207']; before = plan['before']
    need(alternate['status'] == 'SUPPORTED_MTP1207_ALTERNATE_ADMITTED' and
         alternate['same_head_state_and_capacity_pass'] is True and
         alternate['source_commit'] == before['source_commit'] and
         alternate['elf_sha256'] == before['binary']['sha256'] and
         item['profile']['path'] == alternate['installed_profile'] and
         item['profile']['sha256'] == alternate['profile_sha256'],
         'Preserved alternate must retain its own original qualified runtime')
    C.pin(item['profile']); C.pin(before['binary'])
    for name, digest in alternate['installed_files'].items():
        need(sha(name) == digest, 'Original MTP alternate artifact changed: ' + name)
    profile = load(item['profile']['path'])
    need(profile['exe'] == '/qualified-strata' and
         not {'STRATA_Q4_W4A4', 'STRATA_Q4_HC_DOT2', 'STRATA_Q4_DENSE_W4', 'STRATA_Q4_ROUTER_F32'} & set(profile['env']),
         'Existing alternate arithmetic/config changed')
    need(sha(root / 'before.compose.yaml') == before['compose']['sha256'], 'Preserved selected Compose differs')
    expected = C.replace_one((root / 'before.compose.yaml').read_text(),
                             before['config']['container_path'], item['profile']['container_alias'])
    descriptor = root / 'mtp1207-alternate.compose.yaml'
    need(descriptor.read_text() == expected and sha(descriptor) == item['compose_sha256'],
         'Alternate descriptor must change only the original selected config')
    need(plan['before_mounts']['/qualified-strata'] == [before['binary']['path'], False] and
         plan['installed_mounts']['/qualified-strata'][0] != before['binary']['path'],
         'Distinct explicit ELF binding for each selectable profile required')
    return {**alternate, 'preserved_original_identity': True,
            'selectable_compose': str(Path(plan['destinations']['release']) / descriptor.name),
            'selectable_compose_sha256': sha(descriptor), 'phase_qualification_inherited': False}


def admit(plan, root, harness, manifest):
    transition(plan); campaign_closed(plan)
    recipe = manifest['recipe']
    need(recipe['production'] == plan['before'] and
         recipe['candidate']['numerical_transition'] == plan['numerical_transition'],
         'Numerical promotion and qualified HTTP transition differ')
    native = native_admission(plan, root, manifest)
    http = http_admission(plan, root, harness, native)
    return native, http, preserved_alternate(plan, root)


def installed_proof(plan, actual, package, responses, canonical_message, aggregate):
    transition(plan)
    need(actual['identity'] == plan['identity'], 'Installed numerical identity differs')
    return N.http_own_replay(actual, package, responses, canonical_message, aggregate,
                             PROFILE, plan['own_replay_contract'])


def installed_bank_witness(log):
    need(len(log.encode('utf-8')) <= 16 << 20, 'Installed bank log exceeds bound')
    # The qualified phase packet predates require_bank_summary. Its frozen
    # bank_witness already validates all4 owners/40 layers, full payload extents,
    # phase identity,10240 resident/6144 packed experts and exact extra bytes.
    return N.bank_witness(log, 'w4a4-phase')
