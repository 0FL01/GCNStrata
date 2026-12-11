"""MTP1207 annex for the already qualified, unchanged original-head selected64.

This owner does not admit a new active engine, policy, head or task result. It
keeps the existing eight-task qualification and replays its exact target work
after installing a distinct, inactive, native-qualified MTP1207 profile.
"""
import math
from pathlib import Path

import agentops_mtp_release as MR
import agentops_spec_policy as S
from agentops_http_candidate import load, need, pin, sha

KIND = 'qwen4-mtp1207-original-head-production-v1'
PROFILE = 'qwen4-dflash2-selected-mtp1207-annex-v1'
IDENTITY = {'source_commit': '64fd1568a70aad4d1dc1c1f59babbb9eec2f2843',
            'elf_sha256': 'a87abb1daae7b2a4fca51114566e5bf56ad2d0fe2a530583e8ceba0a7071649d',
            'config_sha256': 'dccea0365201f0273e984cff60bf97e962065dd5f3126168cfadd8971b98df0a'}
SELECTED_SHA = '4281473811cf11a30398db17bbee1865dc2b1910d69b9df56fd127aac47fd491'
MTP_CONFIG_SHA = 'bd183470828138e782921b2bac2735ae9f3e2bfd872449a2e45b7a1f203751f2'
OBSERVATION_KIND = 'qwen4-mtp1207-unchanged-active-observation-v1'
NATIVE = {'state': 'c316dc077e54c4dfc0478d9158b6f86681f19ee9ccb65df6e7df0e3a014ae1d9',
          'capacity': '90fd6f723a7c61ece9347b335a4d18c58399be6424066f889a522b9df8f8ca47',
          'clean': '958c3aa8524b66e935ca4b8c2d17de7bf37f977fa3ad40f4163a662a15cf1aa8'}


def manifest(plan, root, value):
    need(plan['kind'] == KIND and value.get('kind') == OBSERVATION_KIND,
         'Explicit unchanged-active MTP annex observation manifest required')
    need(plan['identity'] == IDENTITY and 'head_transition' not in plan and 'kernel_transition' not in plan,
         'MTP-only annex cannot change the qualified active engine or head')
    recipe = value['recipe']; before = plan['before']; candidate = recipe['candidate']
    need(recipe['production'] == before and candidate['source_commit'] == before['source_commit'] == IDENTITY['source_commit'] and
         candidate['binary'] == before['binary'] and before['binary']['sha256'] == IDENTITY['elf_sha256'] and
         candidate['config']['sha256'] == before['config']['sha256'] == IDENTITY['config_sha256'] and
         candidate['environment_delta'] == {} and set(candidate) == {'source_commit', 'binary', 'config', 'environment_delta', 'speculative_policy'},
         'MTP annex observation changes the active configuration or environment')
    for item in (before['config'], before['binary'], before['compose'], before['controller'], candidate['config']): pin(item)
    need(Path(candidate['config']['path']).resolve() == root / 'candidate.json' and
         Path(before['config']['path']).read_bytes() == (root / 'candidate.json').read_bytes(),
         'Active configuration must remain byte-identical')
    need(set(recipe['helpers']) == {'render.py', 'common.py'} and
         Path(plan['http_packet']).resolve() == root and set(value['files']) == {'render.py', 'common.py'},
         'Pinned renderer helper observation closure required')
    for name in value['files']:
        need(sha(root / name) == value['files'][name] == recipe['helpers'][name]['sha256'],
             'Observation renderer helper changed')
    selected = load(root / 'selected-qualification.private.json')
    need(sha(root / 'selected-qualification.private.json') == SELECTED_SHA and
         selected['status'] == 'PASS' and selected['detail_status'] == 'QUALIFIED_PRODUCTION_PASS' and
         selected['identity'] == IDENTITY and selected['compose_sha256'] == before['compose']['sha256'] and
         selected['image'] == before['image'] and selected['max_context'] == 350000 and
         selected['expert_residency'] == 10240 and selected['kv'] == 'int8',
         'Exact installed selected64 qualification required')
    expected = {x['container_alias']: x['sha256'] for x in selected['artifact_closure']}
    closure = {x['container_alias']: x['sha256'] for x in plan['artifacts']}
    need(len(plan['artifacts']) == len(expected) == 4 and closure == expected and
         closure == {'/qualified-strata': IDENTITY['elf_sha256'],
                     **{x['path']: x['sha256'] for x in S.artifact_closure(candidate['speculative_policy'])}},
         'Active ELF and all three DFlash packs must remain byte-identical')
    for item in plan['artifacts']: pin(item)
    return selected


def live_metadata(run, implementation, tasks):
    import agentops_http_window as W
    need(isinstance(tasks, dict) and set(tasks) == set(W.TASKS) and run['tasks'] == tasks and
         run['status'] == 'PASS' and run['identity'] == IDENTITY and
         run['sampling'] == W.SAMPLING and run['limits'] == W.LIMITS and
         run['implementation_sha256'] == implementation and len(run['results']) == 4 and
         all(x['status'] == 'success' for x in run['results']),
         'Unchanged active live qualification differs')


def admit(plan, root, harness, selected):
    import agentops_http_window as W
    from protocol import canonical_message
    before = plan['before']; out = root / 'http'
    need(set(plan['native_receipts']) == set(NATIVE) and
         all(sha(root / plan['native_receipts'][key]) == digest for key, digest in NATIVE.items()) and
         plan['alternate_mtp1207']['state_receipt']['sha256'] == NATIVE['state'],
         'Exact original-head R5 state, capacity and clean MTP receipts required')
    receipt = load(out / 'receipt.private.json')
    need(receipt['status'] == 'COMPLETE' and receipt['qualification'] == 'PASS' and receipt['lease_exit'] == 0 and
         not receipt.get('errors') and receipt['candidate_identity'] == IDENTITY and
         receipt['comparison']['all_tasks_successful_both_arms'] is True and
         receipt['comparison']['exact_frozen_replay'] is True and
         receipt['implementation_sha256'] == plan['harness_implementation_sha256'] == harness.implementation_identity(),
         'Existing selected64 eight-task qualification required; no new success may be invented')
    runs = [load(out / name / 'run.json') for name in ('live-r0', 'live-r1')]
    package = load(root / 'replay-package.json')
    for run in runs:
        W.admit_live_result(run, 0)
        live_metadata(run, plan['harness_implementation_sha256'], package['tasks'])
    replay = load(out / 'replay-r0/run.json')
    need(replay['identity'] == IDENTITY and len(replay['rows']) == 28 and replay['totals']['engine_generated'] == 12993,
         'Original-head frozen target work required')
    proof = S.replay_compare(load(root / 'baseline/replay-r0/run.json'), replay, package,
                             out / 'replay-r0/private', canonical_message, harness.aggregate)
    need(proof == receipt['comparison']['replay'], 'Existing selected64 canonical proof differs')
    prior = selected['admission']['http']
    ttcr = sum(x['ttcr_s'] for run in runs for x in run['results'])
    pooled = harness.aggregate([t for run in runs for x in run['results'] for t in x['turns']])
    need(prior['frozen_replay'] == replay['totals'] == harness.aggregate(replay['rows']) and
         prior['live_ttcr_total_s'] == ttcr and prior['live_pooled'] == pooled and
         prior['raw_replay_status'] == replay['status'], 'Installed selected64 qualification does not bind retained measurements')
    alternate = MR.validate_original(plan, root)
    need(alternate['profile_sha256'] == MTP_CONFIG_SHA, 'MTP alternate must use the measured original-head profile')
    clean = load(root / plan['native_receipts']['clean']); ci = clean['identity']; cm = clean['metrics']
    need(clean['status'] == 'PASS_NATIVE_DIAGNOSTIC' and ci['mode'] == 'clean' and ci['screen_cap'] is None and
         ci['source_commit'] == IDENTITY['source_commit'] and ci['elf_sha256'] == IDENTITY['elf_sha256'] and
         ci['runtime_config_sha256'] == MTP_CONFIG_SHA and ci['expected_drafter'] == 'mtp' and
         ci['expected_spec'] == 4 and ci['expected_pipeline_windows'] == 0 and ci['indices'] == list(range(28)) and
         cm['requests'] == 28 and cm['generated'] == 12993 and cm['read_n'] == 90331 and
         0 <= cm['accepted'] <= cm['offered'] and all(math.isfinite(cm[k]) and cm[k] > 0 for k in ('tg_ms','pp_ms','pooled_tg_tps')),
         'Complete original-head MTP1207 clean native diagnostic required')
    need(abs(cm['pooled_tg_tps'] - 1000 * cm['generated'] / cm['tg_ms']) < 1e-9, 'MTP native rate is not reproducible')
    native = {'status': 'ORIGINAL_HEAD_MTP1207_ANNEX_ADMITTED', 'active_runtime_changed': False,
              'selected_qualification_sha256': SELECTED_SHA, 'mtp1207_clean_actual28': cm,
              'mtp1207_clean_receipt_sha256': sha(root / plan['native_receipts']['clean']),
              'alternate_state_capacity': alternate, 'alternate_live_agentops_claim': False}
    return native, dict(prior, reuse_scope='unchanged active selected64; existing eight-task measurement, fresh installed replay required'), alternate
