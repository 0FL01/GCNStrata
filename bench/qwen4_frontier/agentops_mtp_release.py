"""Install the supported MTP1207 alternate beside a qualified active DF.

This annex delivers actual loadable runtime files and a measured profile. It
does not select that profile or claim that DFlash loads the MTP drafter.
"""
import copy
import json
import math
from pathlib import Path
import shutil

import agentops_mtp_weight_policy as M
from agentops_http_candidate import load, need, pin, sha

KIND = 'qwen4-mtp1207-release-alternate-v1'
KERNEL_KIND = 'qwen4-mtp1207-kernel-release-alternate-v1'
KERNEL_FIELDS = {'capacity_receipt', 'capacity_info', 'clean_receipt', 'clean_requests', 'canonical_requests'}
# Original-head R5 native067, 28 fixed actual AgentOps inputs, source64. This
# anchors target output IDs only; its ELF state/capacity gates are never reused.
KERNEL_CANONICAL_REQUESTS_SHA = '7ff4847018d60b0ab6ecd557cc823c6b83b922db5ce61fc7b3f5b8e9a0b802e2'
MTP_ENV = {'STRATA_QWEN4_MTP_PREFILL_PIPE': '2', 'STRATA_QWEN4_MTP_PREFILL8': '1',
           'STRATA_MTP_STAGE0': '1', 'STRATA_QWEN4_MTP_HIDDEN_BATCH': '1'}


def profile(df, directory):
    value = copy.deepcopy(df)
    need('--mtp' not in value['args'] and '--mtp-window' not in value['args'], 'Active DF profile already declares MTP')
    need(M.option(value['args'], '--spec') == '8', 'Measured DFlash8 profile required')
    value['args'][value['args'].index('--spec') + 1] = '4'
    value['args'].extend(['--mtp', directory, '--mtp-window', '32768'])
    value['env'] = {k: v for k, v in value['env'].items() if not k.startswith('STRATA_DFLASH2')}
    value['env'].update(MTP_ENV)
    return value


def validate(plan, root):
    need(plan['kind'] == 'qwen4-dflash2-head-production-v1', 'MTP annex requires the explicit head release owner')
    return _validate(plan, root, plan['head_transition']['candidate_target'], 'reference')


def validate_original(plan, root):
    need(plan['kind'] == 'qwen4-mtp1207-original-head-production-v1', 'Original-head MTP annex owner required')
    need('head_transition' not in plan and 'kernel_transition' not in plan, 'MTP-only release cannot revise the active head or kernel')
    target = M.option(load(root / 'candidate.json')['args'], '--native')
    return _validate(plan, root, target, 'candidate')


def kernel_profile(df, directory, declared):
    import agentops_kernel_policy as K
    delta = K.transition(declared)
    need(declared['kind'] in (K.MICRO2_PROFILE, K.MICRO4_PROFILE) and
         set(delta) == {'STRATA_Q4_MICROPIPE'}, 'MTP kernel annex currently admits the explicit PP4 micro transition only')
    value = copy.deepcopy(df)
    need({key: value['env'].get(key) for key in delta} == delta, 'Active micro control differs from the declared transition')
    del value['env']['STRATA_Q4_MICROPIPE']
    return profile(value, directory)


def validate_kernel(plan, root):
    import agentops_kernel_policy as K
    need(plan['kind'] == K.PRODUCTION_KIND and 'head_transition' not in plan,
         'Kernel MTP annex requires the unchanged-head kernel owner')
    df = load(root / 'candidate.json'); target = M.option(df['args'], '--native')
    before = load(pin(plan['before']['config']))
    need(target == M.option(before['args'], '--native'), 'Kernel MTP annex cannot change the selected target head')
    proof = _validate(plan, root, target, 'candidate', kernel=True)
    annex = plan['alternate_mtp1207']; state = load(pin(annex['state_receipt']))
    native_plan = state['identity']['plan']; p = native_plan['candidate']; identity = plan['identity']
    reference = native_plan['reference']
    need(all(reference[key] == p[key] for key in ('binary', 'source_commit', 'elf_sha256')) and
         state['identity']['state_reference'] == {'verifier_capacity': 2, 'actual_window_width': 1, 'drafter': 'none'},
         'Fresh same-ELF actual-T1 MTP oracle required')
    arms = {a['arm']: a for a in state['arms']}; checks = arms['candidate']['checks']
    state_cases = {'actual/base', 'hot/live-append', 'hot/detour', 'hot/remount', 'reset/control',
                   'stop/decode-control', 'stop/decode', 'stop/prefill',
                   'reset/after-decode', 'reset/after-prefill'}
    need(all(set(arm['rows']) == state_cases for arm in arms.values()),
         'Complete fresh MTP actual/live/STOP/reset state work required')
    coverage = checks['real_draft_coverage']
    need(coverage['drafter'] == 'mtp' and 0 < coverage['accepted'] < coverage['offered'] and
         all(x['accept'] == x['offered'] == 0 for x in arms['reference']['rows'].values()),
         'MTP real accept/reject and no-drafter reference coverage missing')
    for phase in ('decode', 'prefill'):
        need(arms['candidate']['rows']['stop/' + phase]['finish'] == 'cancel' and
             checks['own_reset_after_' + phase]['output_ids_equal'] is True and
             checks['own_reset_after_' + phase]['committed_state_equal'] is True,
             'Fresh MTP STOP/reset closure missing: ' + phase)
    cap = load(pin(annex['capacity_receipt']))
    need(cap['identity']['plan'] == native_plan, 'MTP capacity must repeat the same fresh ELF/profile plan')
    info = load(pin(annex['capacity_info']))
    need(int(info['context']) == 350000 and int(info['expert_slots']) == 10240 and
         info['kv'] == 'int8' and int(info['spec']) == 4 and int(info['mtp_max']) == 0,
         'Fresh MTP observed350K/full-residency runtime differs')
    clean = load(pin(annex['clean_receipt'])); ci = clean['identity']; cm = clean['metrics']
    need(clean['status'] == 'PASS_NATIVE_DIAGNOSTIC' and ci['mode'] == 'clean' and ci['screen_cap'] is None and
         ci['source_commit'] == identity['source_commit'] == p['source_commit'] and
         ci['elf_sha256'] == identity['elf_sha256'] == p['elf_sha256'] and
         ci['runtime_config_sha256'] == p['config_sha256'] and ci['expected_drafter'] == 'mtp' and
         ci['expected_spec'] == 4 and ci['expected_pipeline_windows'] == 0 and ci['indices'] == list(range(28)) and
         'STRATA_Q4_MICROPIPE' not in ci['env'] and not any(k.startswith('STRATA_DFLASH2') for k in ci['env']),
         'Fresh MTP clean28 must bind the winning ELF with micro/DF controls absent')
    need(annex['canonical_requests']['sha256'] == KERNEL_CANONICAL_REQUESTS_SHA,
         'Original-head canonical28 anchor differs')
    def rows(item):
        return [json.loads(line) for line in Path(pin(item)).read_text().splitlines() if line]
    golden, actual = rows(annex['canonical_requests']), rows(annex['clean_requests'])
    need(len(golden) == len(actual) == cm['requests'] == 28 and
         [x['corpus_index'] for x in actual] == list(range(28)), 'Complete ordered MTP actual28 required')
    for a, b in zip(golden, actual):
        need(all(a[key] == b[key] for key in ('corpus_index', 'input_sha256', 'request_sha256', 'n',
                                             'read_n', 'reused', 'cap', 'tokens', 'generated', 'finish')) and
             b['tail']['experts_streamed'] == '0', 'Fresh MTP canonical target/work differs')
    need(cm['generated'] == sum(x['generated'] for x in actual) == 12993 and
         cm['read_n'] == sum(x['read_n'] for x in actual) == 90331 and
         cm['accepted'] == sum(x['accept'] for x in actual) and
         cm['offered'] == sum(x['offered'] for x in actual) and 0 <= cm['accepted'] <= cm['offered'] and
         all(math.isfinite(cm[k]) and cm[k] > 0 for k in ('tg_ms', 'pp_ms', 'pooled_tg_tps')) and
         math.isclose(cm['tg_ms'], sum(x['tg_ms'] for x in actual), abs_tol=1e-6) and
         math.isclose(cm['pp_ms'], sum(x['pp_ms'] for x in actual), abs_tol=1e-6) and
         abs(cm['pooled_tg_tps'] - 1000 * cm['generated'] / cm['tg_ms']) < 1e-9,
         'Fresh MTP clean metrics are incomplete or not reproducible')
    return dict(proof, kernel_annex_kind=KERNEL_KIND, source_commit=identity['source_commit'],
                elf_sha256=identity['elf_sha256'], fresh_elf_gates=True, previous_elf_gates_reused=False,
                micro_pipeline_in_alternate=False, clean_actual28=cm,
                clean_receipt_sha256=annex['clean_receipt']['sha256'],
                clean_requests_sha256=annex['clean_requests']['sha256'],
                canonical_requests_sha256=annex['canonical_requests']['sha256'],
                capacity_info_sha256=annex['capacity_info']['sha256'])


def _validate(plan, root, target, capacity_arm, *, kernel=False):
    annex = plan['alternate_mtp1207']
    need(set(annex) == {'kind', 'runtime', 'profile', 'state_receipt'} | (KERNEL_FIELDS if kernel else set()) and
         annex['kind'] == (KERNEL_KIND if kernel else KIND),
         'Explicit complete MTP1207 alternate annex required')
    runtime = annex['runtime']; files = M.runtime(runtime)
    need(all(files[name]['sha256'] == digest for name, digest in M.UPDATED.items()), 'MTP1207 weight revision differs')
    cfg = annex['profile']
    need(set(cfg) == {'path', 'sha256', 'installed_path', 'container_alias'} and
         Path(cfg['path']).resolve() == root / 'mtp1207.json', 'Pinned alternate profile in promotion packet required')
    pin(cfg); actual = load(cfg['path']); df = load(root / 'candidate.json')
    expected = kernel_profile(df, runtime['path'], plan['kernel_transition']) if kernel else profile(df, runtime['path'])
    need(actual == expected, 'MTP alternate differs beyond the measured drafter transition')
    need(M.option(actual['args'], '--native') == target and
         M.option(actual['args'], '--native-dense-gguf') == target and
         M.option(actual['args'], '--max-context') == '350000', 'Alternate target/context differs')
    prod = Path(plan['before']['project_directory']); release = Path(plan['destinations']['release'])
    destination = Path(cfg['installed_path'])
    need(destination.parent == prod / 'configs' and destination.name.endswith('.json') and
         destination != Path(plan['destinations']['config']) and
         cfg['container_alias'] == '/src/configs/' + destination.name, 'Distinct installed alternate config required')
    need(plan['installed_mounts'].get(runtime['path']) == [str(release / 'mtp1207'), False],
         'Selected release must bind the delivered MTP runtime read-only at the qualified alias')
    state = load(pin(annex['state_receipt'])); identity = plan['identity']
    need(state['status'] == 'TARGET_STATE_AND_ROLLBACK_PASS' and state['production_selected'] is False and
         state['forced_reject_tested'] is False and state['identity']['mode'] == 'state' and
         state['identity']['plan']['schema'] == M.NATIVE_SCHEMA and
         state['identity']['plan']['mtp_weight_transition']['candidate'] == runtime,
         'Independent same-head MTP1207 target-state qualification missing')
    p = state['identity']['plan']['candidate']
    need(p['config_sha256'] == cfg['sha256'] and p['elf_sha256'] == identity['elf_sha256'] and
         p['source_commit'] == identity['source_commit'] and p['spec'] == 4 and p['drafter'] == 'mtp',
         'Alternate profile does not bind the measured MTP1207 source/ELF/config')
    arms = {a['arm']: a for a in state['arms']}
    need(set(arms) == {'reference', 'candidate'}, 'MTP qualification must not claim a DFlash forced-replay arm')
    for case in ('actual/base', 'hot/live-append', 'hot/detour', 'hot/remount', 'reset/control',
                 'reset/after-decode', 'reset/after-prefill'):
        check = arms['candidate']['checks'][case]
        need(check['committed_state_equal'] is True and check['output_ids_equal'] is True,
             'MTP alternate target-state/reset control failed: ' + case)
    cap_path = pin(annex['capacity_receipt']) if kernel else root / plan['native_receipts']['capacity']
    cap = load(cap_path)
    need(cap['status'] == 'CLEAN_CAPACITY_PASS' and cap['identity']['plan'][capacity_arm] == p,
         'MTP alternate requires its own observed capacity arm')
    rows = {a['arm']: a for a in cap['arms']}
    row = rows[capacity_arm]['rows']['capacity/349000']
    need(row['n'] == row['read_n'] == 349000 and row['generated'] == 16 and row['reused'] == 0 and
         row['tail']['experts_streamed'] == '0' and rows['candidate']['checks']['capacity/349000']['output_ids_equal'] is True,
         'MTP alternate 350K/full-residency capacity work differs')
    return {'status': 'SUPPORTED_MTP1207_ALTERNATE_ADMITTED', 'active_drafter': 'dflash2',
            'active_dflash_loads_mtp': False, 'alternate_selected': False,
            'profile_sha256': cfg['sha256'], 'runtime_manifest_sha256': runtime['manifest_sha256'],
            'files': files, 'state_receipt_sha256': annex['state_receipt']['sha256'],
            'capacity_receipt_sha256': sha(cap_path),
            'capacity_arm': capacity_arm, 'same_head_state_and_capacity_pass': True, 'alternate_live_agentops_claim': False}


def destinations(plan):
    release = Path(plan['destinations']['release']); annex = plan['alternate_mtp1207']
    return [release / 'mtp1207' / name for name in sorted(M.FILES | {'manifest.json'})] + [
        release / 'profiles/mtp1207.json', Path(annex['profile']['installed_path'])]


def install(plan):
    release = Path(plan['destinations']['release']); annex = plan['alternate_mtp1207']
    need(all(not p.exists() for p in destinations(plan)), 'Fresh MTP runtime/profile destinations required')
    source = Path(annex['runtime']['path']); pairs = [(source / name, release / 'mtp1207' / name) for name in sorted(M.FILES)]
    pairs.append((Path(annex['runtime']['manifest']), release / 'mtp1207/manifest.json'))
    pairs.extend((Path(annex['profile']['path']), p) for p in (release / 'profiles/mtp1207.json',
                                                               Path(annex['profile']['installed_path'])))
    for src, dst in pairs:
        dst.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(src, dst); dst.chmod(0o444)
        need(sha(src) == sha(dst), 'Installed alternate artifact differs: ' + dst.name)


def readback(plan, proof):
    annex = plan['alternate_mtp1207']; alias = Path(annex['runtime']['path'])
    return {**{str(alias / name): row['sha256'] for name, row in proof['files'].items()},
            str(alias / 'manifest.json'): annex['runtime']['manifest_sha256'],
            annex['profile']['container_alias']: annex['profile']['sha256']}


def verify_installed(plan, proof):
    release = Path(plan['destinations']['release']); annex = plan['alternate_mtp1207']
    expected = {release / 'mtp1207' / name: row['sha256'] for name, row in proof['files'].items()}
    expected[release / 'mtp1207/manifest.json'] = annex['runtime']['manifest_sha256']
    expected[release / 'profiles/mtp1207.json'] = annex['profile']['sha256']
    expected[Path(annex['profile']['installed_path'])] = annex['profile']['sha256']
    for path, digest in expected.items():
        need(path.is_file() and not path.is_symlink() and sha(path) == digest, 'Installed MTP alternate changed: ' + path.name)
    return {str(path): digest for path, digest in expected.items()}
