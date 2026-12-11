"""Installed R16 qualification; no other numerical profile can use this path."""
import hashlib
import importlib.util
import io
import math
from pathlib import Path

import agentops_numerical_promotion as phase

KIND = 'qwen4-dflash2-immutable-modality-production-v1'
PROFILE = 'qwen4-expert-phase-image-original-v1'
IMPLEMENTATION = 'qwen4-modality-immutable-host-images-parallel-owners-v1'
TRANSITION = {'kind': PROFILE, 'environment_delta': {'STRATA_Q4_W4A4': 'g16-g32pp-image-original'}}
SOURCE = 'ec76ae28a1c4bde2ba3110a75cc3fc6e7798358e'
TARGET = {'source_commit': SOURCE,
          'elf_sha256': 'e35a81d0bd6619517e6cdbf6725cf1d68fa58208d894bd38a15698b3bf74a804',
          'config_sha256': '71cd4cde6712954e5164fa44a2d8265795def5cfd893df67b13fc9abe302bc6d'}
SELECTED = phase.N.ORIGINAL_DENSE_E12_REFERENCE['identity']
WIRE_SHA = 'f37edd2df2baac300e0e79f954470e3490853bcbd9312312e3ddf7cec70015c7'
TOOL_PINS = {
    'modality_bank_witness.py': '9d7eb828265916a25a742c4782a11788f07717fe5cdfbea8d42b36c2a24e56f5',
    'modality_images_bank_witness.py': '40a28e51094a63ad7e3e83daf8083b87911bc0c77249adb694bb9e3083a86526',
    'vision_observed_probe.py': 'b9d60f29338b1b14824981362fd81445ab7b11e10ba0bb69b2f38fef4a8d5784',
    'agentops_http_container.py': '9d74119ba423d6df3e6f3d07527b2f0737ba542851f03e730b5ad785b8b3266f',
    'harness/protocol.py': '6d4983a6cb1017cdbf5c1a0b5d8b4473669b2295845894916a8fc8d561b9eb3b',
    'harness/common.py': 'c737aeb3cf425340bddb9d21b5e4a051cce8aefc38722d563b8f08231d80a882',
    'red224.png': 'bca744cb09ea50114128c16c1bf819092637a5ad238373c0aab8ff7af1ffb199',
}
need, load, sha = phase.need, phase.load, phase.sha


def identity(value):
    return {'source_commit': value['source_commit'], 'elf_sha256': value['binary']['sha256'],
            'config_sha256': value['config']['sha256']}


def transition(plan):
    target = plan['identity']
    need(plan.get('kind') == KIND and plan.get('numerical_transition') == TRANSITION and
         plan.get('modality_implementation') == IMPLEMENTATION and identity(plan['before']) == SELECTED and
         target == TARGET and
         plan.get('own_replay_contract') == phase.N.ADAPTIVE_REPLAY_CONTRACT and
         plan.get('thresholds') == phase.THRESHOLDS and
         not {'alternate_mtp1207', 'head_transition', 'kernel_transition'} & plan.keys(),
         'Only the exact immutable modality release from restored e12 is supported')
    need(set(TOOL_PINS) <= plan['files'].keys() and
         all(plan['files'][name] == digest for name, digest in TOOL_PINS.items()) and
         {'agentops_modality_promotion.py', 'agentops_numerical_promotion.py', 'agentops_numerical_policy.py',
          'agentops_http_candidate.py', 'identity.json', 'candidate.json', 'production.compose.yaml',
          'before.compose.yaml', 'mtp1207-alternate.compose.yaml', 'modality-release-closure.json', 'modality-release-closure-root-review.json'} <= plan['files'].keys(),
         'Immutable modality readers, probe and reviewed release evidence must be pinned')


def packet_helpers(plan, root, tools):
    need(tools is phase.C and phase.C.numerical_policy is phase.N and
         all(Path(module.__file__).resolve().parent == root for module in (tools, phase, phase.N)) and
         getattr(phase.N, 'R16_DECLARATION', None) == TRANSITION and
         getattr(phase.N, 'R16_SOURCE', None) == SOURCE,
         'Use the pinned R16 text policy/HTTP validator from the actual qualification packet')
    need(load(root/'identity.json') == TARGET and sha(root/'candidate.json') == TARGET['config_sha256'] and
         sha(root/'production.compose.yaml') == plan['installed_compose_sha256'],
         'Staged immutable modality identity/config/Compose differs')


def qualified_tools(plan, manifest):
    # The installed process probe is the frozen R15 modality helper; the
    # recipe/state/replay policy itself must be the one used by the R16 window.
    names = ('agentops_http_candidate.py', 'agentops_numerical_policy.py', 'agentops_spec_policy.py',
             'agentops_kernel_policy.py', 'agentops_head_policy.py', 'agentops_hc_bank_witness.py',
             'modality_bank_witness.py', 'modality_images_bank_witness.py')
    need(all(name in plan['files'] and plan['files'][name] == manifest['files'].get(name) for name in names) and
         plan['locks'] == manifest['recipe']['locks'], 'Installed policy, readers or locks differ from qualified HTTP tools')


def readers(root):
    # The strict wrapper must import the original parser, not a packet shim
    # that replaces the older module name with a different implementation.
    import modality_bank_witness as base
    import modality_images_bank_witness as banks
    for reader in (base, banks):
        path = Path(reader.__file__).resolve()
        need(path.parent == root and sha(path) == TOOL_PINS[path.name], 'Unexpected installed bank reader')
    need(banks.B is base and banks.IMPLEMENTATION == IMPLEMENTATION, 'Wrong modality bank reader implementation')
    path = root / 'vision_observed_probe.py'
    need(sha(path) == TOOL_PINS[path.name], 'Unexpected installed vision reader')
    spec = importlib.util.spec_from_file_location('installed_modality_vision', path)
    vision = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vision)
    return banks, vision


def bank_scope(M, log, stage, text_requests, reference, previous=None):
    need(len(log) <= 64 << 20, 'Installed modality log exceeds bound')
    # Use only the backend's one ordered stream. Non-modality lines may arrive
    # differently from docker stdout; do not treat these ordinals as clocks.
    text = log.decode('utf-8')
    records = [line for line in text.splitlines() if line.startswith(M.PREFIX)]
    if previous is not None:
        prefix = [line for line in previous.decode('utf-8').splitlines() if line.startswith(M.PREFIX)]
        need(records[:len(prefix)] == prefix, 'Installed modality history was replaced or truncated')
    witness = M.parse('\n'.join(records))
    counts = {'startup': (1, 0), 'text': (1, text_requests),
              'vision': (2, text_requests + 1), 'return': (3, text_requests + 2)}
    banks, requests = counts[stage]
    need(text_requests > 0 and len(witness['banks']) == banks and len(witness['requests']) == requests and
         witness['implementation'] == IMPLEMENTATION and witness['banks'] == reference[:banks],
         'Installed generation/request inventory or qualified payload differs: ' + stage)
    expected = [(0, M.PHASE, 0)] * min(requests, text_requests)
    if banks >= 2:
        expected.append((1, M.ORIGINAL, 1))
    if banks == 3:
        expected.append((2, M.PHASE, 0))
    need([(r['generation'], r['leaf'], r['images']) for r in witness['requests']] == expected and
         all(r['compatible_prefix'] == 0 for r in witness['requests'][text_requests:]),
         'Installed text/image request order or cold transition differs: ' + stage)
    return witness


def charged(transition, observation):
    pp, wall = observation['prefill_ms'], observation['http_s']
    need(all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in (pp, wall)) and
         transition['ms'] <= pp + .2 and transition['ms'] <= wall * 1000 + .2,
         'Whole installed modality transition is not charged to request prefill and wall time')
    return {'transition_ms': transition['ms'], 'request_prefill_ms': pp, 'request_wall_s': wall}


def fixed32(probe, protocol, root, raw, model, prior_requests, transition):
    response = load(raw / 'response.private.json')
    parsed = protocol.parse_sse(io.BytesIO((raw / 'response.sse').read_bytes()), lambda: 0.0)
    keys = ('message', 'usage', 'finish_reason', 'timings', 'model')
    need(all(parsed[k] == response[k] for k in keys) and response['model'] == model,
         'Retained fixed32 SSE differs from the parsed response')
    wire = (raw / 'request-body.json').read_bytes()
    need(wire == protocol.encoded(probe.fixed_request(model, (root / 'red224.png').read_bytes())) and
         hashlib.sha256(wire).hexdigest() == response['request_sha256'] == WIRE_SHA,
         'Unchanged R15 fixed32 HTTP bytes required')
    before, after = [load(raw / f'metrics-{label}.private.json') for label in ('before', 'after')]
    health = load(raw / 'health.private.json')
    need(before['totals']['requests'] == prior_requests and
         all(health.get(k) is True for k in ('loaded', 'api_key', 'images')), 'Fixed32 history/health differs')
    obs = protocol.observe_turn(response, before, after)
    verdict = load(raw / 'result.private.json')
    need(probe.color_predicate(response) and all(obs['history'].get(k) == 0 for k in ('ram_blobs', 'file_blobs')) and
         obs['fresh_tokens'] == 91 and obs['reused_tokens'] == 0 and 1 <= obs['engine_generated'] <= 32 and
         obs == verdict['observation'] == load(raw / 'observation.private.json') and
         verdict['schema'] == 'qwen4.observed-red224.v1' and verdict['status'] == 'PASS' and verdict['max_tokens'] == 32 and
         verdict['fixture_sha256'] == probe.FIXTURE_SHA256 and
         verdict['original_color_predicate_passed'] is True and verdict['no_expert_streaming'] is True and
         verdict['request_wire_sha256'] == WIRE_SHA and verdict['finish_reason'] == response['finish_reason'] and
         verdict['raw_sse_sha256'] == sha(raw / 'response.sse') and
         verdict['response_sha256'] == sha(raw / 'response.private.json'), 'Unchanged fixed32 predicate or actual work failed')
    return {**verdict, 'charged_transition': charged(transition, obs)}


def return_package(package):
    # Replay the first qualified cold text verbatim, not a new smoke prompt or
    # an image-history continuation. The installed owner checks its own replay
    # and requires a separately rendered, identical input ID witness.
    row = package['rows'][0]
    need(row['expected_observation']['reused_tokens'] == 0 and
         all(isinstance(m.get('content'), (str, type(None))) for m in row['request']['messages']),
         'Return to Phase requires the first qualified cold text request')
    return {**package, 'rows': [row]}


def installed_proof(plan, actual, package, responses, canonical_message, aggregate):
    need(actual['identity'] == plan['identity'] and all(
         all(row['history'].get(k) == 0 for k in ('ram_blobs', 'file_blobs')) for row in actual['rows']),
         'Modality replay identity or full residency differs')
    return phase.N.http_own_replay(actual, package, responses, canonical_message, aggregate,
                                  PROFILE, plan['own_replay_contract'])


def preserved_alternate(plan, root):
    alternate = phase.preserved_alternate(plan, root)
    profile = plan['preserved_alternate_mtp1207']['profile']
    need(Path(profile['path']).parent == Path(plan['before']['project_directory']) / 'configs' and
         profile['container_alias'] == '/src/configs/' + Path(profile['path']).name and
         'STRATA_Q4_NATIVE_COMPOSITION' not in load(profile['path'])['env'] and
         plan['installed_mounts']['/qualified-strata'][1] is False,
         'MTP alternate is not bound to the preserved original selectable Compose/profile')
    return {**alternate, 'modality_qualification_inherited': False}


def release_evidence(plan, root, M, vision, H, manifest):
    """Consume only independent exact raw closure for the same R16 identity."""
    from protocol import canonical_message
    import protocol
    closure = phase.reviewed_closure(root, 'modality-release-closure', 'PASS_R16_MODALITY_RELEASE_GATES_FROM_RAW',
        'PASS_SOURCE_REVIEW_AND_EXACT_INDEPENDENT_RAW_RECOMPUTE')
    target = plan['identity']
    need(closure['identity'] == target and closure['reference_identity'] == SELECTED and
         closure['implementation'] == IMPLEMENTATION and closure['manifest_sha256'] == plan['http_manifest']['sha256'] and
         closure['production_selected'] is False, 'Reviewed release closure does not bind this modality runtime')
    inventory = closure['files_sha256']
    need(inventory and all(plan['files'].get(name) == digest for name, digest in inventory.items()),
         'Every reviewed raw release input must be pinned in the immutable promotion packet')
    def raw(name):
        need(name in inventory, 'Missing independently reviewed raw evidence: ' + name)
        return root / name
    def no_gpu_left(receipt):
        need(receipt['kfd_after']['status'] == 'OWN_DEVICES_EMPTY', 'Owned GPU cleanup is incomplete')
    recovery = load(raw('campaign-closure.json'))
    phase.check_campaign_recovery(plan, recovery, 'R16')
    resident = load(raw('modality-native/receipt.private.json'))
    need(resident['status'] == 'PASS_IMMUTABLE_MODALITY_OWN_TARGET_TRANSITIONS_AND_CACHE' and
         resident['identity'] == target and resident['own_state_qualified'] is True and
         resident['production_qualified'] is False and
         [arm['arm'] for arm in resident['arms']] == ['own-actual-t1', 'own-spec8'], 'Own native modality gate differs')
    no_gpu_left(resident)
    banks = None
    for arm in resident['arms']:
        parsed = M.parse(raw('modality-native/' + arm['arm'] + '/native.private.log').read_text())
        need(parsed['banks'] == arm['checks']['resident_banks']['banks'] and
             len(arm['rows']) == len(parsed['requests']) == 13 and len(parsed['banks']) == 5,
             'Own modality hardware request/bank inventory differs')
        need(banks is None or parsed['banks'] == banks, 'Own T1/spec8 modality payload differs')
        banks = parsed['banks']
    isolated = load(raw('fixed32/receipt.private.json'))
    need(isolated['status'] == 'COMPLETE_MODALITY_PAIRED_FIXED32_DIAGNOSTIC' and
         isolated['candidate_identity'] == target and isolated['selected_identity'] == SELECTED and
         isolated['decision']['e12'] == isolated['decision']['modality'] == 'PASS' and
         all(arm['owned_cleanup'] is True for arm in isolated['arms']), 'Same ELF isolated fixed32 semantic gate required')
    no_gpu_left(isolated)
    switched = M.parse(raw('fixed32/modality/modality-bank-after.private.log').read_text())
    need(switched['banks'] == banks[:2] and [(r['generation'], r['images'], r['compatible_prefix'])
         for r in switched['requests']] == [(1, 1, 0)], 'Isolated fixed32 did not switch to the qualified Original bank')
    for name in ('response.private.json', 'response.sse', 'request-body.json', 'health.private.json',
                 'metrics-before.private.json', 'metrics-after.private.json', 'result.private.json', 'observation.private.json'):
        raw('fixed32/modality/' + name)
    fixed32(vision, protocol, root, root / 'fixed32/modality', plan['before']['model'], 0, switched['transitions'][0])
    text = {}
    for mode in ('state', 'performance', 'capacity'):
        receipt = load(raw(f'text-{mode}/receipt.private.json'))
        summary = raw(f'text-{mode}/native/summary.private.json')
        need(receipt['status'] == 'PASS_R16_TEXT_' + mode.upper() and receipt['candidate_identity'] == target and
             receipt['reference_identity'] == SELECTED and receipt['native_returncode'] == 0 and
             sha(summary) == receipt['native_summary_sha256'], 'Complete same-ELF text hardware gate required: ' + mode)
        no_gpu_left(receipt)
        text[mode] = load(summary)
        q = text[mode]['identity']['plan']['candidate']
        need(all(q[k] == v for k, v in target.items()), 'Text hardware summary runtime differs')
    need(sha(root / 'text-state/native/summary.private.json') == manifest['recipe']['candidate']['native_qualification']['sha256'],
         'Installed HTTP recipe must bind the independently reviewed own-state gate')
    arms = text['capacity']['arms']
    need([a['arm'] for a in arms] == ['reference', 'candidate'] and all(
         r['read_n'] == 349000 and r['generated'] == r['cap'] == 16 and r['reused'] == 0 and
         int(r['tail']['experts_streamed']) == 0 for r in (a['rows']['capacity/349000'] for a in arms)),
         'Actual 349000+16 text capacity and residency required')
    arms = text['performance']['arms']
    need([a['arm'] for a in arms] == ['reference', 'candidate'], 'Native 64K arms differ')
    times = []
    for arm in arms:
        cold = [arm['rows'][f'pp64k/{i}'] for i in range(2)]
        need(all(r['read_n'] == 65536 and r['reused'] == 0 and r['cap'] == 32 and
                 math.isfinite(r['pp_ms']) and r['pp_ms'] > 0 for r in cold), 'Actual clean 64K work required')
        times.append(sum(r['pp_ms'] for r in cold))
    need(times[1] <= phase.THRESHOLDS['max_prefill_ratio'] * times[0], 'R16 64K prefill regression')
    http = http_admission(plan, root, raw, H, canonical_message, [r['full_payload_fnv'] for r in banks[0]])
    return {'native_payloads': banks[:3], 'actual64k_ratio': times[1] / times[0],
            'reviewed_release_closure_sha256': sha(root / 'modality-release-closure.json')}, http


def http_admission(plan, root, raw, H, canonical_message, reference_fingerprints):
    window = load(raw('http/receipt.private.json'))
    worker = load(raw('http-worker/receipt.private.json'))
    terminal = load(raw('http-worker/job.result.json'))
    need(window['schema'] == 'agentops-inherited-numerical-result.v1' and window['status'] == 'COMPLETE' and
         window['qualification'] == 'PASS' and window['all_tasks_successful_both_arms'] is True and
         window['task_counts'] == {'reference': 8, 'candidate': 8, 'candidate_pass': 8} and
         window['candidate_identity'] == plan['identity'] and window['reference_identity'] == SELECTED and
         window['manifest_sha256'] == plan['http_manifest']['sha256'] and window['production_selected'] is False and
         window['own_replay_contract'] == plan['own_replay_contract'] and not window.get('errors') and
         window['owned_forward_closed'] is True and window['sandboxes_before'] == window['sandboxes_after'] and
         window['worker_closed'] == worker and worker['status'] == 'COMPLETE' and worker['kfd_after'] == 'EMPTY' and
         worker['owner'] == window['campaign_owner'] and worker['ready'] == window['candidate_before'] and
         worker['candidate_exit'] == terminal['returncode'] == 0 and terminal['timed_out'] is False and
         terminal['cleanup_error'] is None, 'Completed own modality live quality window and terminal owner required')
    closed = worker['candidate_closed']
    phase.N.require_http_closed(closed, PROFILE)
    runtime = raw('http-worker/numerical-runtime.private.log')
    need(sha(runtime) == closed['numerical_runtime_log_sha256'] and
         phase.N.text_witness(runtime.read_text(), minimum=1) == closed['numerical_runtime_witness'] and
         closed['numerical_runtime_witness']['bank_fingerprints'] == reference_fingerprints,
         'Candidate hardware text window does not bind the same immutable Phase bank')
    selected = load(raw('selected-qualification.private.json'))
    need(selected['status'] == 'PASS' and selected['detail_status'] == 'QUALIFIED_PRODUCTION_PASS' and
         selected['identity'] == SELECTED and selected['compose_sha256'] == plan['before']['compose']['sha256'] and
         selected['image'] == plan['before']['image'], 'Actual selected e12 reference qualification differs')
    live, base, times = [], [], [0., 0.]
    for name in ('live-r0', 'live-r1'):
        new, old = [load(raw(f'{kind}/{name}/run.json')) for kind in ('http', 'baseline')]
        for i, (run, target, dest) in enumerate(((new, plan['identity'], live), (old, SELECTED, base))):
            need(run['status'] == 'PASS' and run['identity'] == target and len(run['results']) == 4 and
                 all(r['status'] == 'success' and math.isfinite(r['ttcr_s']) and r['ttcr_s'] > 0
                     for r in run['results']), 'All eight unchanged actual tasks must succeed')
            times[i] += sum(r['ttcr_s'] for r in run['results'])
            dest.extend(t for r in run['results'] for t in r['turns'])
        need(all(new[k] == old[k] for k in ('tasks', 'sampling', 'limits', 'implementation_sha256', 'runtime_policy')) and
             new['implementation_sha256'] == plan['harness_implementation_sha256'] and
             [(r['task_id'], r['task_sha256']) for r in new['results']] ==
             [(r['task_id'], r['task_sha256']) for r in old['results']], 'Actual live tasks or runtime policy changed')
    actual, reference = H.aggregate(live), H.aggregate(base)
    prior = selected['admission']['http']
    need(window['totals'] == {'candidate': actual, 'reference': reference} and
         window['ttcr_s'] == {'candidate': times[0], 'reference': times[1]} and
         prior['live_pooled'] == reference and prior['live_ttcr_total_s'] == times[1] and
         actual['tg_tps'] >= phase.THRESHOLDS['min_live_gain'] * reference['tg_tps'] and
         times[0] <= phase.THRESHOLDS['max_ttcr_ratio'] * times[1], 'Actual live TG/TTCR failed the selected comparison')
    package = load(raw('replay-package.json'))
    need(package == load(raw('http/own-package.private.json')) == load(raw('http/live-r0/private/replay.json')),
         'Install replay must be the same target’s actual live package')
    replay = load(raw('http/own-replay-r0/run.json'))
    for i in range(1, len(package['rows']) + 1):
        raw(f'http/own-replay-r0/private/response-{i:04d}.json')
    witness = load(raw('http/own-input-witness.private.json'))
    need(replay['input_witness_sha256'] == phase.N.S.digest(witness) and
         witness['package_sha256'] == phase.N.S.digest(package) and witness['config_sha256'] == TARGET['config_sha256'] and
         len(witness['rows']) == len(package['rows']) == len(replay['rows']) and
         all((w['request_sha256'], w['token_ids_sha256'], w['token_count']) ==
             (r['request_sha256'], r['input_ids_sha256'], r['fresh_tokens']) for w, r in zip(witness['rows'], replay['rows'])) and
         closed['numerical_runtime_witness']['text_requests'] >= len(live) + len(replay['rows']),
         'Own replay actual text inputs or native request inventory incomplete')
    proof = installed_proof(plan, replay, package, root / 'http/own-replay-r0/private', canonical_message, H.aggregate)
    need(proof == window['own_replay'] and proof['request_count'] == len(package['rows']) and
         proof['totals']['tg_tps'] > 0, 'Release own replay proof was not reproduced')
    return {'own_replay': proof, 'frozen_replay': proof['totals'], 'replay_requests': proof['request_count'],
            'live_pooled': actual, 'live_ttcr_total_s': times[0], 'baseline_live_pooled': reference,
            'baseline_live_ttcr_total_s': times[1], 'old_target_equality_claim': False}
