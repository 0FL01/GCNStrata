"""Explicit selected DFlash8 -> DFlash8 kernel qualification contracts.

This is separate from the retained MTP4 -> DFlash8 policy. The frozen f7
HTTP package remains the canonical target-work reference; a qualified
DFlash8 window supplies the live/performance reference without relabelling it.
"""
import copy
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location('kernel_artifact_policy', Path(__file__).with_name('agentops_spec_policy.py'))
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)
need = S.need

PROFILE = 'qwen4-dflash2-q8-kernel-v1'
NATIVE_SCHEMA = 'qwen4.decode.kernel-qualification.v1'
REFERENCE_KIND = 'selected-dflash-kernel-reference-v1'
PRODUCTION_KIND = 'qwen4-dflash2-kernel-production-v1'
DELTA = {'STRATA_Q4_Q8_POLICY': '1'}
HC_PROFILE = 'qwen4-dflash2-hc-direct-kernel-v1'
EP_PROFILE = 'qwen4-dflash2-ep-window-kernel-v1'
EP_HC_PROFILE = 'qwen4-dflash2-ep-window-hc-direct-kernel-v1'
WIDTH_COST_PROFILE = 'qwen4-dflash2-width-cost-v1'
EP2_PROFILE = 'qwen4-dflash2-ep2-window-kernel-v1'
KQUANT_PROFILE = 'qwen4-dflash2-kquant-reuse-kernel-v1'
TP_PROFILE = 'qwen4-dflash2-selective-tp-kernel-v1'
TP_CACHE_PROFILE = 'qwen4-dflash2-selective-tp-cached-kernel-v1'
RANK_OWNED_PROFILE = 'qwen4-dflash2-rank-owned-kernel-v1'
FULL_OWNED_PROFILE = 'qwen4-dflash2-full-owned-kernel-v1'
TRANSITIONS = {PROFILE: DELTA,
               HC_PROFILE: {'STRATA_Q4_HC_DIRECT': '1'},
               EP_PROFILE: {'STRATA_Q4_EP_WINDOW': '1'},
               EP_HC_PROFILE: {'STRATA_Q4_EP_WINDOW': '1', 'STRATA_Q4_HC_DIRECT': '1'},
               WIDTH_COST_PROFILE: {'STRATA_DFLASH2_COST_BY_WIDTH': '1'},
               EP2_PROFILE: {'STRATA_Q4_EP_WINDOW': '1', 'STRATA_Q4_EP_RANKS': '2'},
               KQUANT_PROFILE: {'STRATA_Q4_KQUANT_REUSE': '1'},
               TP_PROFILE: {'STRATA_Q4_TP_SELECTIVE': '1'},
               TP_CACHE_PROFILE: {'STRATA_Q4_TP_SELECTIVE': '1', 'STRATA_Q4_TP_LOCAL_CACHE': '1'},
               RANK_OWNED_PROFILE: {'STRATA_Q4_RANK_OWNED': '1'},
               FULL_OWNED_PROFILE: {'STRATA_Q4_RANK_OWNED': '1', 'STRATA_Q4_FULL_OWNED': '1'}}
DFLASH_ENV = frozenset(('STRATA_DFLASH2', 'STRATA_DFLASH2_TARGET', 'STRATA_DFLASH2_QWEN_HEAD',
                        'STRATA_DFLASH2_QWEN_PROFILE', 'STRATA_DFLASH2_QWEN_FAST', 'STRATA_DFLASH2_T',
                        'STRATA_DFLASH2_COST_BY_WIDTH'))


def transition(value):
    need(isinstance(value, dict) and isinstance(value.get('kind'), str) and
         value['kind'] in TRANSITIONS, 'Explicit supported DFlash8 kernel transition required')
    delta = TRANSITIONS[value['kind']]
    need(value == {'kind': value['kind'], 'environment_delta': delta},
         'Declared kernel controls differ from the named transition')
    return dict(delta)


def config_transition(base, candidate, policy, declared):
    delta = transition(declared)
    artifact = S.artifact_closure(policy)[0]
    need(base.get('exe') == '/qualified-strata' and base.get('log') == '/dev/stderr',
         'Selected executable/log differs')
    args, env = base['args'], base['env']
    need(S.option(args, '--spec') == '8' and S.option(args, '--pipeline-windows') == '0' and
         S.option(args, '--prompt-cache') == '0' and not {'--mtp', '--mtp-window'} & set(args),
         'Kernel transition requires selected DFlash8 PW0 cache0 without MTP')
    required = {'STRATA_DFLASH2': artifact['path'], 'STRATA_DFLASH2_TARGET': S.option(args, '--native'),
                'STRATA_DFLASH2_QWEN_HEAD': 'q8', 'STRATA_DFLASH2_QWEN_PROFILE': 'mixed',
                'STRATA_DFLASH2_QWEN_FAST': '1', 'STRATA_DFLASH2_T': '0'}
    if 'STRATA_DFLASH2_COST_BY_WIDTH' in env:
        need(env['STRATA_DFLASH2_COST_BY_WIDTH'] == '1' and env.get('STRATA_Q4_Q8_POLICY') == '1',
             'Selected width-cost policy or its Q8 baseline differs')
        required['STRATA_DFLASH2_COST_BY_WIDTH'] = '1'
    need({key: value for key, value in env.items() if key.startswith('STRATA_DFLASH2')} == required and
         not set(S.MTP_ENV) & set(env), 'Selected adaptive DFlash2 controls differ')
    if declared['kind'] != PROFILE:
        need(env.get('STRATA_Q4_Q8_POLICY') == '1', 'Candidate transition requires the selected Q8 policy')
    need(not set(delta) & set(env), 'Selected profile already contains a candidate kernel override')
    if declared['kind'] in (RANK_OWNED_PROFILE, FULL_OWNED_PROFILE):
        incompatible = ('STRATA_Q4_EP_WINDOW', 'STRATA_Q4_EP_HELPER', 'STRATA_Q4_DENSE_PEERS',
                        'STRATA_Q4_TP_SELECTIVE', 'STRATA_Q4_TP_LOCAL_CACHE', 'STRATA_Q4_MOE_TP',
                        'STRATA_Q4_MOE_WORLDGRAPH', 'STRATA_QWEN4_TREE', 'STRATA_SPLIT_OVERLAP',
                        'STRATA_DF_BRANCH', 'STRATA_SIDE_MIXER', 'STRATA_ONE_TOKEN_COMMIT',
                        'STRATA_Q4_MICROPIPE', 'STRATA_Q4_KQUANT_REUSE')
        need(all(env.get(key, '0') == '0' for key in incompatible),
             'Persistent rank ownership requires its own single-stream full-window schedule')
        need(env.get('STRATA_Q4_FULL_OWNED', '0') == '0', 'Selected profile already contains full ownership')
    if declared['kind'] == FULL_OWNED_PROFILE:
        need(env.get('STRATA_QFUSE', '0') == '0' and env.get('STRATA_HC_Q8', '0') == '0' and
             'STRATA_ROUTE_PER_TOKEN' not in env and 'STRATA_ROUTE_PROJ_PER_TOKEN' not in env,
             'Full ownership requires original BF16 HC, selected routing and QFUSE0')
    if declared['kind'] in (TP_PROFILE, TP_CACHE_PROFILE):
        incompatible = ('STRATA_Q4_EP_WINDOW', 'STRATA_Q4_EP_HELPER', 'STRATA_Q4_DENSE_PEERS',
                        'STRATA_SPLIT_OVERLAP', 'STRATA_DF_BRANCH', 'STRATA_SIDE_MIXER',
                        'STRATA_Q4_MOE_TP', 'STRATA_Q4_MOE_WORLDGRAPH', 'STRATA_QWEN4_TREE')
        need('STRATA_Q4_EP_RANKS' not in env and
             all(env.get(key, '0') == '0' for key in incompatible),
             'Selective TP requires the supported serial PP4 peer-graph schedule')
    expected = copy.deepcopy(base)
    expected['env'].update(delta)
    need(candidate == expected, 'Candidate differs beyond the explicit kernel overrides')
    return delta


def runtime_transition(before, after):
    need(before['runtime_policy'].get('spec') == 8 and after['runtime_policy'] == before['runtime_policy'],
         'Kernel transition must preserve observed DFlash8 runtime policy')
    need(after['argv_sha256'] == before['argv_sha256'] == after['base_argv_sha256'] and
         after['base_environment_sha256'] == before['environment_sha256'],
         'Resolved argv/environment differ beyond the admitted kernel controls')


def state_reference_environment(env):
    """Only the state oracle executes no-drafter actual T1 at capacity two."""
    return {key: value for key, value in env.items() if key not in DFLASH_ENV and key not in S.MTP_ENV}


def forced_reject_environment(env):
    """Fixed-width replay diagnoses target rollback, not adaptive cost choices."""
    result = dict(env)
    result.pop('STRATA_DFLASH2_COST_BY_WIDTH', None)
    return result


def native_transition(plan, profiles, configs):
    need(plan.get('schema') == NATIVE_SCHEMA, 'Explicit kernel qualification schema required')
    need(all(profiles[key]['drafter'] == 'dflash2' and profiles[key]['spec'] == 8
             for key in ('reference', 'candidate')), 'Kernel profiles must both be DFlash8')
    return config_transition(configs['reference'], configs['candidate'], plan['policy'], plan['kernel_transition'])
