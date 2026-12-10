"""Install the supported MTP1207 alternate beside an active corrected-head DF.

This annex delivers actual loadable runtime files and a measured profile. It
does not select that profile or claim that DFlash loads the MTP drafter.
"""
import copy
from pathlib import Path
import shutil

import agentops_mtp_weight_policy as M
from agentops_http_candidate import load, need, pin, sha

KIND = 'qwen4-mtp1207-release-alternate-v1'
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


def _validate(plan, root, target, capacity_arm):
    annex = plan['alternate_mtp1207']
    need(set(annex) == {'kind', 'runtime', 'profile', 'state_receipt'} and annex['kind'] == KIND,
         'Explicit complete MTP1207 alternate annex required')
    runtime = annex['runtime']; files = M.runtime(runtime)
    need(all(files[name]['sha256'] == digest for name, digest in M.UPDATED.items()), 'MTP1207 weight revision differs')
    cfg = annex['profile']
    need(set(cfg) == {'path', 'sha256', 'installed_path', 'container_alias'} and
         Path(cfg['path']).resolve() == root / 'mtp1207.json', 'Pinned alternate profile in promotion packet required')
    pin(cfg); actual = load(cfg['path']); df = load(root / 'candidate.json')
    need(actual == profile(df, runtime['path']), 'MTP alternate differs beyond the measured drafter transition')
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
    cap = load(root / plan['native_receipts']['capacity'])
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
            'capacity_receipt_sha256': sha(root / plan['native_receipts']['capacity']),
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
