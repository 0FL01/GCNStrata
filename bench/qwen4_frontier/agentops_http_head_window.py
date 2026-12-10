"""Head revision extensions to the unchanged owned HTTP/lease lifecycle."""
import copy
from pathlib import Path
import socket
import subprocess
import sys

import agentops_head_policy as P
from agentops_http_candidate import digest, encoded, load, need, pin, sha, write

REFERENCE_FILES = ('receipt.private.json', 'identity.json', 'source-package.private.json',
                   'canonical-package.private.json', 'canonical-reference.private.json',
                   'replay-r0/run.json', 'baseline-input-witness.private.json',
                   'candidate-input-witness.private.json', 'candidate-witness-binding.private.json')
QOL_EXTRA = {'top_k': 1, 'min_p': 0.0, 'repetition_penalty': 1.0, 'frequency_penalty': 0.0,
             'presence_penalty': 0.0, 'seed': 1234, 'reasoning_effort': 'low'}


def reference(ref, candidate, harness):
    import agentops_http_window as W
    from protocol import canonical_message
    need(ref.get('kind') == P.REFERENCE_KIND and set(ref['files']) == set(REFERENCE_FILES),
         'Complete separately frozen T1 reference file set required')
    root = Path(ref['directory'])
    for name, value in ref['files'].items(): pin({'path': str(root / name), 'sha256': value})
    receipt = load(root / 'receipt.private.json'); identity = load(root / 'identity.json')
    need(receipt.get('kind') == 'agentops-owned-head-reference-window' and
         receipt.get('status') == 'COMPLETE' and receipt.get('qualification') == 'PASS' and
         receipt.get('comparison_scope') == 'same-head-T1-canonical-reference' and
         receipt.get('candidate_identity') == identity and receipt.get('lease_exit') == 0 and
         not receipt.get('errors') and receipt.get('owned_forward_closed') is True and
         receipt.get('production_selected') is False and receipt.get('candidate_closed') ==
         {'status': 'COMPLETE', 'owned_cleanup': True, 'production_selected': False} and
         receipt.get('sandboxes_before') == receipt.get('sandboxes_after') and 'sandboxes_before' in receipt,
         'T1 canonical reference did not close and restore its selected service')
    need(receipt['head_transition'] == candidate['head_transition'] and
         identity['source_commit'] == candidate['source_commit'] and
         identity['elf_sha256'] == candidate['binary']['sha256'], 'T1 reference head/source/ELF differs')
    before, after = [receipt[key]['binding'] for key in ('production_before', 'production_after')]
    need(W.stable_binding(before) == W.stable_binding(after) and all(after[k] is True for k in ('loaded', 'idle', 'auth')),
         'T1 reference recovery binding differs')
    binding = receipt['candidate_before']['binding']
    need(binding['architecture_profile'] == P.T1_PROFILE and binding['head_reference_only'] is True and
         binding['head_target'] == candidate['head_transition']['candidate_target'] and
         binding['elf_sha256'] == identity['elf_sha256'] and binding['config_sha256'] == identity['config_sha256'] and
         binding['runtime_policy']['spec'] == 2 and binding.get('actual_window_width') == 1 and
         binding.get('verifier_capacity') == 2, 'Canonical reference was not observed on same-head no-drafter T1')
    P.runtime_transition(before, binding, True)
    measured = load(root / 'replay-r0/run.json'); source = load(root / 'source-package.private.json')
    need(measured['identity'] == identity and measured['implementation_sha256'] == harness.implementation_identity(),
         'T1 reference raw measurement identity differs')
    witness = load(root / 'candidate-input-witness.private.json')
    need(measured['input_witness_sha256'] == digest(encoded(witness)) and
         W.stable_binding(load(root / 'candidate-witness-binding.private.json')) == W.stable_binding(binding),
         'T1 reference renderer/process binding differs')
    rebuilt, proof = P.freeze_t1(source, measured, root / 'replay-r0/private', canonical_message, harness.aggregate)
    need(rebuilt == load(root / 'canonical-package.private.json') and proof == load(root / 'canonical-reference.private.json') and
         receipt['canonical_reference'] == proof and ref['raw_responses'] == proof['raw_response_sha256'],
         'Same-head T1 canonical freeze is not reproducible from its unmodified raw responses')
    for name, value in ref['raw_responses'].items(): pin({'path': str(root / 'replay-r0/private' / name), 'sha256': value})
    return {'receipt': receipt, 'measurement': measured, 'proof': proof, 'package': rebuilt,
            'package_path': str(root / 'canonical-package.private.json'), 'reference_files': ref['files']}


def bind_reference(plan, baseline, candidate, harness):
    need(not candidate.get('head_reference_only', False), 'T1 reference cannot depend on another output oracle')
    checked = reference(plan['same_head_reference'], candidate, harness)
    need([(r['request_sha256'], r['request']) for r in baseline['package']['rows']] ==
         [(r['request_sha256'], r['request']) for r in checked['package']['rows']],
         'Corrected canonical package changed the admitted fixed input requests')
    result = dict(baseline, head_reference=checked, package=checked['package'], package_path=checked['package_path'])
    result['scope'] = {**baseline['scope'], 'exact_replay': 'independent same-head no-drafter T1 HTTP responses',
                       'old_head_replay_package_sha256': baseline['scope']['replay_package_sha256'],
                       'replay_package_sha256': digest(encoded(checked['package'])),
                       'canonical_head_reference_kind': P.REFERENCE_KIND, 'old_head_output_equality_claim': False}
    return result


def qol(argv_common, out, env, lease, tunnel, output=None):
    import agentops_http_window as W
    script = Path(__file__).parents[1] / 'qwen4_decode/multilingual_qol.py'
    extra = out.with_name(out.stem + '-controls.json')
    write(extra, QOL_EXTRA, fresh=True)
    argv = [sys.executable, '-B', str(script), '--out', str(out), '--max-tokens', '1024',
            '--extra-body', str(extra), *argv_common]
    with out.with_suffix('.log').open('xb') as log:
        code = W.run_monitored(argv, env, log, lease, tunnel, 900, output)
    result = load(out)
    need(code == 0 and result.get('kind') == 'qwen4-multilingual-http-screen' and len(result['cases']) == 20 and
         all(not x.get('error') for x in result['cases']), 'Focused multilingual screen did not complete all20 cases')
    return result


def baseline_qol(plan, out, env, model):
    import agentops_http_window as W
    route = copy.deepcopy(plan); route['_manifest']['recipe']['port'] = 8080
    with socket.socket() as reserve: reserve.bind(('127.0.0.1', 0)); port = reserve.getsockname()[1]
    tunnel = None
    with (out / 'baseline-qol-forward.stderr').open('xb') as error:
        try:
            tunnel = W.open_forward(route, port, error)
            return qol(['--base-url', 'http://127.0.0.1:' + str(port) + '/v1', '--model', model,
                        '--label', 'selected-old-head'], out / 'qol-baseline.private.json', env, tunnel, tunnel)
        finally:
            if tunnel is not None:
                if tunnel.poll() is None: tunnel.terminate()
                try: tunnel.wait(timeout=15)
                except subprocess.TimeoutExpired: tunnel.kill(); tunnel.wait(timeout=10)


def compare_qol(before, after):
    need(before['case_sha256'] == after['case_sha256'] and before['sampling'] == after['sampling'] and
         len(before['cases']) == len(after['cases']) == 20, 'Matched multilingual experiment required')
    rows = []
    for a, b in zip(before['cases'], after['cases']):
        need(a['id'] == b['id'] and a['language'] == b['language'] and not a.get('error') and not b.get('error'),
             'Multilingual request identity/completion differs')
        ac, bc = a['assessment']['checks'], b['assessment']['checks']
        need(set(ac) == set(bc), 'Multilingual check contract differs')
        regressions = [k for k in ac if ac[k] and not bc[k]]
        rows.append({'id': a['id'], 'baseline_mechanical_pass': a['assessment']['mechanical_pass'],
                     'candidate_mechanical_pass': b['assessment']['mechanical_pass'], 'regressions': regressions,
                     'baseline_finish': a['finish_reason'], 'candidate_finish': b['finish_reason']})
    passed = not any(r['regressions'] for r in rows) and all(r['candidate_finish'] != 'length' for r in rows)
    return {'status': 'MECHANICAL_NONREGRESSION_PASS' if passed else 'REVIEW_REQUIRED', 'rows': rows,
            'baseline_mechanical_passes': before['mechanical_passes'], 'candidate_mechanical_passes': after['mechanical_passes'],
            'semantic_review_required_before_promotion': True, 'quality_improvement_claim': False,
            'baseline_zero_leak_rule': 'If baseline has no leakage, this screen establishes no measured leakage improvement.'}


def finish_reference(baseline, replay, out, harness):
    from protocol import canonical_message
    package, proof = P.freeze_t1(baseline['package'], replay, out / 'replay-r0/private', canonical_message, harness.aggregate)
    write(out / 'source-package.private.json', baseline['package'], fresh=True)
    write(out / 'canonical-package.private.json', package, fresh=True)
    write(out / 'canonical-reference.private.json', proof, fresh=True)
    return proof


def compare_runs(compare, baseline, out, harness, persist=True):
    from protocol import canonical_message
    live = [compare(baseline['live'][i], load(out / ('live-r' + str(i) + '/run.json'))) for i in range(2)]
    replay = P.replay_compare(baseline['head_reference']['measurement'], load(out / 'replay-r0/run.json'),
                              baseline['package'], out / 'replay-r0/private', canonical_message, harness.aggregate)
    quality = compare_qol(load(out / 'qol-baseline.private.json'), load(out / 'qol-candidate.private.json'))
    if persist:
        for i, result in enumerate(live): write(out / ('compare-live-r' + str(i) + '.json'), result, fresh=True)
        write(out / 'compare-replay-r0.json', replay, fresh=True); write(out / 'compare-qol.json', quality, fresh=True)
    return {'live': live, 'replay': replay, 'quality': quality, 'comparison_scope': 'head-only-model-revision',
            'all_tasks_successful_both_arms': all(x['all_tasks_successful_both_arms'] for x in live),
            'exact_frozen_replay': True, 'canonical_reference_kind': P.REFERENCE_KIND,
            'old_head_output_equality_claim': False, 'draft_counter_equality_claim': False,
            'old_head_performance_reference_identity': baseline['identity'],
            'old_head_performance_reference_totals': baseline['replay']['totals']}
