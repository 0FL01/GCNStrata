"""Head revision promotion admission, separate from kernel speedup admission."""
from pathlib import Path

import agentops_head_policy as P
import agentops_http_head_window as W
from agentops_http_candidate import load, need, sha


def compare_http(plan, root, harness):
    import agentops_http_window as OW
    out = root / 'http'; receipt = load(out / 'receipt.private.json')
    before = {'source_commit': plan['before']['source_commit'], 'elf_sha256': plan['before']['binary']['sha256'],
              'config_sha256': plan['before']['config']['sha256']}
    need(plan['kind'] == P.PRODUCTION_KIND and receipt.get('kind') == 'agentops-owned-candidate-window' and
         receipt.get('status') == 'COMPLETE' and receipt.get('qualification') == 'PASS' and
         receipt.get('comparison_scope') == 'head-only-model-revision' and
         receipt.get('head_transition') == plan['head_transition'] and receipt.get('head_reference_only') is False and
         receipt.get('candidate_identity') == plan['identity'] and receipt.get('reference_identity') == before and
         receipt.get('selected_reference_identity') == before and receipt.get('lease_exit') == 0 and not receipt.get('errors') and
         receipt.get('production_selected') is False and receipt.get('owned_forward_closed') is True and
         receipt.get('candidate_closed') == {'status': 'COMPLETE', 'owned_cleanup': True, 'production_selected': False} and
         receipt.get('sandboxes_before') == receipt.get('sandboxes_after') and 'sandboxes_before' in receipt,
         'Complete recovered same-head DFlash HTTP qualification required')
    need(receipt['remote_manifest_sha256'] == plan['http_manifest']['sha256'] and
         receipt['implementation_sha256'] == plan['harness_implementation_sha256'] == harness.implementation_identity(),
         'Head HTTP manifest/harness binding differs')
    manifest = load(plan['http_manifest']['path']); candidate = manifest['recipe']['candidate']
    need(manifest['recipe']['production']==plan['before'] and candidate.get('head_reference_only', False) is False and candidate['head_transition'] == plan['head_transition'] and
         candidate['binary']['sha256'] == plan['identity']['elf_sha256'] == before['elf_sha256'] and
         candidate['source_commit'] == plan['identity']['source_commit'] == before['source_commit'],
         'Head promotion cannot change source, ELF or load a reference-only profile')
    ref = dict(plan['same_head_reference'], directory=str(root / 'head-reference'))
    need(ref['files'] == receipt['same_head_reference']['files'] and
         ref['raw_responses'] == receipt['same_head_reference']['raw_responses'], 'Promotion T1 reference differs from measured HTTP reference')
    canonical = W.reference(ref, candidate, harness)
    package = load(root / 'replay-package.json')
    need(package == canonical['package'], 'Promotion package is not the independent corrected-target reference')
    before_binding=receipt['production_before']['binding'];after_binding=receipt['production_after']['binding']
    observed=receipt['candidate_before']['binding']
    need(OW.stable_binding(before_binding)==OW.stable_binding(after_binding) and
         before_binding['elf_sha256']==before['elf_sha256'] and before_binding['config_sha256']==before['config_sha256'] and
         observed['config_sha256']==plan['identity']['config_sha256'] and
         observed['head_target']==plan['head_transition']['candidate_target'] and
         all(binding[k] is True for binding in (before_binding,after_binding,observed) for k in ('loaded','idle','auth')),
         'Corrected HTTP process/head identity or selected recovery differs')
    P.runtime_transition(before_binding,observed)
    witness={'status':'PASS','binding':load(out/'candidate-witness-binding.private.json'),
             'witness':load(out/'candidate-input-witness.private.json')}
    need(OW.witness_match(load(out/'baseline-input-witness.private.json'),witness,package,
                          plan['before'],candidate)==receipt['input_identity'], 'Actual corrected HTTP rendered inputs differ')
    baseline_root = root / 'performance-baseline'
    live = [load(baseline_root / name / 'run.json') for name in ('live-r0', 'live-r1')]
    old_replay = load(baseline_root / 'replay-r0/run.json')
    installed = load(root / 'selected-qualification.private.json')
    need(installed.get('status') == 'PASS' and installed.get('detail_status') == 'QUALIFIED_PRODUCTION_PASS' and
         installed['identity'] == before and installed['compose_sha256'] == plan['before']['compose']['sha256'] and
         installed['image'] == plan['before']['image'] and installed['max_context'] == 350000 and
         installed['expert_residency'] == 10240 and installed['kv'] == 'int8' and
         receipt['reference_scope']['installed_qualification_sha256'] == sha(root / 'selected-qualification.private.json'),
         'Old-head performance reference is not the selected qualified service')
    for run in live:
        need(run['identity'] == before and run['status'] == 'PASS' and len(run['results']) == 4 and
             all(r['status'] == 'success' and r['ttcr_s'] > 0 for r in run['results']), 'Qualified old-head live baseline incomplete')
    old_ttcr = sum(x['ttcr_s'] for run in live for x in run['results'])
    old_live = harness.aggregate([t for run in live for x in run['results'] for t in x['turns']])
    prior = installed['admission']['http']
    need(old_replay['identity'] == before and old_replay['totals'] == harness.aggregate(old_replay['rows']) and
         prior['live_ttcr_total_s'] == old_ttcr and prior['live_pooled'] == old_live and
         prior['frozen_replay'] == old_replay['totals'], 'Old-head performance provenance differs')
    from compare import compare
    comparison = W.compare_runs(compare, {'live': live, 'identity': before, 'replay': old_replay,
                                'head_reference': canonical, 'package': package}, out, harness, persist=False)
    need(comparison == receipt['comparison'] and comparison['all_tasks_successful_both_arms'] and
         comparison['exact_frozen_replay'] and comparison['quality']['status'] == 'MECHANICAL_NONREGRESSION_PASS',
         'Recomputed task/same-head/quality gate differs')
    review = load(root / 'quality-review.private.json')
    before_qol, after_qol = [load(out / name) for name in ('qol-baseline.private.json', 'qol-candidate.private.json')]
    need(review.get('kind') == 'qwen4-multilingual-semantic-review-v1' and review.get('status') == 'PASS' and
         review.get('baseline_sha256') == sha(out / 'qol-baseline.private.json') and
         review.get('candidate_sha256') == sha(out / 'qol-candidate.private.json') and
         review.get('reviewed_cases') == [x['id'] for x in after_qol['cases']] and len(review['reviewed_cases']) == 20 and
         all(review.get(k) is True for k in ('ru_naturalness_nonregression', 'no_visible_language_regression',
                                            'preserves_intentional_unicode', 'no_code_tool_regression')) and
         isinstance(review.get('notes'), list) and review['notes'], 'All20 actual old/new texts require explicit semantic review')
    runs = [load(out / name / 'run.json') for name in ('live-r0', 'live-r1')]
    need(all(run['status'] == 'PASS' and run['identity'] == plan['identity'] and len(run['results']) == 4 and
             all(r['status'] == 'success' for r in run['results']) for run in runs), 'All eight corrected-head live tasks must pass')
    ttcr = sum(x['ttcr_s'] for run in runs for x in run['results'])
    pooled = harness.aggregate([t for run in runs for x in run['results'] for t in x['turns']])
    replay = load(out / 'replay-r0/run.json')
    for key, lower, upper in (('max_ttcr_ratio', 1., 1.1), ('min_live_tg_ratio', .95, 1.)):
        value = plan['thresholds'][key]
        need(type(value) in (float, int) and lower <= value <= upper, 'Unreviewed head quality/performance threshold')
        need(candidate['head_performance_budget'][key] == value,
             'Promotion threshold differs from the immutable pre-measurement HTTP packet')
    need(ttcr <= plan['thresholds']['max_ttcr_ratio'] * old_ttcr and
         pooled['tg_tps'] >= plan['thresholds']['min_live_tg_ratio'] * old_live['tg_tps'],
         'Head correction exceeds the explicit live TTCR/TG nonregression budget')
    return {'comparison_scope': 'head-only-model-revision', 'head_transition': plan['head_transition'],
            'live_tasks': [{'repeat': i, 'task_id': r['task_id'], 'ttcr_s': r['ttcr_s']}
                           for i, run in enumerate(runs) for r in run['results']],
            'live_ttcr_total_s': ttcr, 'baseline_live_ttcr_total_s': old_ttcr, 'ttcr_ratio': ttcr / old_ttcr,
            'live_pooled': pooled, 'baseline_live_pooled': old_live, 'live_tg_ratio': pooled['tg_tps'] / old_live['tg_tps'],
            'frozen_replay': replay['totals'], 'old_head_frozen_replay': old_replay['totals'],
            'old_head_output_equality_claim': False, 'canonical_reference_identity': canonical['measurement']['identity'],
            'canonical_reference_kind': P.REFERENCE_KIND, 'retained_comparison': comparison,
            'quality_review': review, 'raw_replay_status': replay['status']}


def installed_proof(root, actual, package, response_root, canonical_message, aggregate):
    reference = load(root / 'head-reference/replay-r0/run.json')
    return P.replay_compare(reference, actual, package, response_root, canonical_message, aggregate)
