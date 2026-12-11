"""Declared native arithmetic: own-target state and separate task quality.

Historical exact kernel/weight transitions retain their meaning. This schema
admits the affine W4A8 GU or complete W4A4 expert with unchanged model files,
sampling, context, placement and DFlash policy. Numerical quality is a later
live task gate; neither a token mismatch nor this module grants that gate.
"""
import copy
import importlib.util
import json
import math
from pathlib import Path
import re

_spec = importlib.util.spec_from_file_location('numerical_spec_artifacts', Path(__file__).with_name('agentops_spec_policy.py'))
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)
need = S.need
_hc_spec = importlib.util.spec_from_file_location('numerical_hc_banks', Path(__file__).with_name('agentops_hc_bank_witness.py'))
HC = importlib.util.module_from_spec(_hc_spec)
_hc_spec.loader.exec_module(HC)

NATIVE_SCHEMA = 'qwen4.decode.numerical-qualification.v1'
PROFILE = 'qwen4-q4k-affine-w4a8-v1'
CONTROL = 'STRATA_Q4_AFFINE_GU'
W4A4_PROFILE = 'qwen4-expert-affine-w4a4-midpoint-v1'
W4A4_G16_PROFILE = 'qwen4-expert-affine-w4a4-g16-midpoint-v2'
W4A4_PHASE_PROFILE = 'qwen4-expert-affine-w4a4-g16-decode-g32-prefill-v3'
W4A4_COEFF16_PROFILE = 'qwen4-expert-affine-w4a4-phase-coeff16-rne-v1'
W4A4_FRONT32_PROFILE = 'qwen4-expert-phase-front32-iq4xs-affine16-v1'
W4A4_FRONT32_COEFF16_PROFILE = 'qwen4-expert-phase-front32-coeff16-rne-v1'
W4A4_CONTROLS = {W4A4_PROFILE: '1', W4A4_G16_PROFILE: 'g16', W4A4_PHASE_PROFILE: 'g16-g32pp',
                 W4A4_COEFF16_PROFILE: 'g16-g32pp-coeff16', W4A4_FRONT32_PROFILE: 'g16-g32pp-front32',
                 W4A4_FRONT32_COEFF16_PROFILE: 'g16-g32pp-front32-coeff16'}
W4A4_IMPLEMENTATIONS = {'1': 'w4a4', 'g16': 'w4a4-g16', 'g16-g32pp': 'w4a4-phase',
                        'g16-g32pp-coeff16': 'w4a4-phase-coeff16', 'g16-g32pp-front32': 'w4a4-phase-front32',
                        'g16-g32pp-front32-coeff16': 'w4a4-phase-front32-coeff16'}
W4A4_PROFILES = tuple(W4A4_CONTROLS)
# Full-target inventories differ. Only an explicit control admits a combined
# target; a common ELF never grants another target's task/state evidence.
W4A4_BANK_INVENTORIES = {profile: (6144, 2818572288) for profile in W4A4_PROFILES}
W4A4_BANK_INVENTORIES[W4A4_COEFF16_PROFILE] = (6144, 402653184)
W4A4_BANK_INVENTORIES[W4A4_FRONT32_PROFILE] = (8192, 3892314112)
W4A4_BANK_INVENTORIES[W4A4_FRONT32_COEFF16_PROFILE] = (8192, 671088640)
W4A4_CONTROL = 'STRATA_Q4_W4A4'
DENSE_PROFILE = 'qwen4-dense-w4a8-decode-w4f16-prefill-v1'
DENSE_CONTROL = 'STRATA_Q4_DENSE_W4'
DENSE_LAYOUT = 'qwen4-dense-sym-w4-per32-f32scale-s16sum-v1'
QSA_OUTPUT_PROFILE = 'qwen4-phase-dense-qsa-output-w4a8-w4f16-v1'
QSA_OUTPUT_IMPL = 'phase-dense-qsa-output'
QSA_OUTPUT_DELTA = {DENSE_CONTROL: 'qsa-output'}
QSA_OUTPUT_LAYERS = tuple(range(3, 40, 4))
GDN_QKV_PROFILE = 'qwen4-phase-dense-gdn-qkv-w4a8-w4f16-v1'
GDN_QKV_IMPL = 'phase-dense-gdn-qkv'
GDN_QKV_LAYERS = tuple(layer for layer in range(40) if layer % 4 != 3)
ROUTER_PROFILE = 'qwen4-router-f32-softmax-top8-v1'
ROUTER_CONTROL = 'STRATA_Q4_ROUTER_F32'
PHASE_ROUTER_PROFILE = 'qwen4-phase-router-f32-ablation-v1'
PHASE_ROUTER_IMPL = 'w4a4-phase-router-f32'
PHASE_ROUTER_DELTA = {ROUTER_CONTROL: '1'}
QUALIFIED_PHASE_ANCHOR = {
    'source_commit': '96d59d2632657e5e281116c37a8bf837dcfd568c',
    'elf_sha256': '53630831c0956da2bd10ab4e78a7d90582b2782001199be71ccb6a9f3e7b7707',
    'config_sha256': 'cb80b0b3c7beccfcd83fbe02f096ea2abdab24afe7e7bc4738d718f59ea54dfc',
}
COMPOSITION_PROFILE = 'qwen4-native-body-composition-v1'
COMPOSITION_CONTROL = 'STRATA_Q4_NATIVE_COMPOSITION'
COMPOSITION_LAYOUT = 'qwen4-native-body-pp4-resident-v1'
COMPOSITION_DELTA = {COMPOSITION_CONTROL: '1', W4A4_CONTROL: 'g16-g32pp',
                     'STRATA_Q4_HC_DOT2': '2', DENSE_CONTROL: '1', ROUTER_CONTROL: '1'}
COMPOSITION_OWNER_EXTRA = (625999872, 1561198592, 1565523968, 621674496)
ORIGINAL_DENSE_PROFILE = 'qwen4-native-body-original-dense-v1'
ORIGINAL_DENSE_LAYOUT = 'qwen4-native-body-original-dense-pp4-resident-v1'
ORIGINAL_DENSE_CONTROLS = {COMPOSITION_CONTROL: 'dense-q8', W4A4_CONTROL: 'g16-g32pp',
                           'STRATA_Q4_HC_DOT2': '2', DENSE_CONTROL: '0', ROUTER_CONTROL: '1'}
# The historical phase-reference contract retains its W4A4 control in both
# environments. Restored e12 is a separate, explicitly declared reference.
ORIGINAL_DENSE_DELTA = {k: v for k, v in ORIGINAL_DENSE_CONTROLS.items() if k != W4A4_CONTROL}
ORIGINAL_DENSE_E12_DELTA = dict(ORIGINAL_DENSE_CONTROLS)
ORIGINAL_DENSE_E12_REFERENCE = {
    'kind': 'qwen4-restored-e12-reference-v1',
    'identity': {
        'source_commit': 'e12e899feb9d40353267c149f2876946aa184e56',
        'elf_sha256': 'ae46a9d6372bee221386f938dc46f307a98de05d9615572ee2b55b408291d0b2',
        'config_sha256': '860168c06d5ca213d7853bf7291dfe827617c5cd00117364eead536f5f75b37a',
    },
}
ORIGINAL_DENSE_OWNER_EXTRA = (403963904, 1343488000, 1343488000, 403963904)
ORIGINAL_DENSE_OWNER_BYTES = (343146496, 336461824, 343146496, 336461824)
BODY_PROFILES = (COMPOSITION_PROFILE, ORIGINAL_DENSE_PROFILE)
BODY_IMPLEMENTATIONS = {COMPOSITION_PROFILE: 'native-composition', ORIGINAL_DENSE_PROFILE: 'native-original-dense'}
# The prospective Phase/router native path does not admit HTTP/startup recipes.
SUPPORTED_PROFILES = (PROFILE, *W4A4_PROFILES, DENSE_PROFILE, ROUTER_PROFILE, *BODY_PROFILES)
NATIVE_PROFILES = (*SUPPORTED_PROFILES, PHASE_ROUTER_PROFILE)
ADAPTIVE_REPLAY_CONTRACT = {
    'kind': 'numerical-own-replay-adaptive-dflash2-v1',
    'scheduler_policy': 'qwen4-dflash2-adaptive-v1',
    'exact': ['canonical_message', 'usage', 'finish_reason', 'fresh_tokens',
              'reused_tokens', 'output_tokens', 'engine_generated'],
    'draft_work': 'raw-valid-measured-without-cross-run-equality',
}


def resolved_implementation(env):
    if COMPOSITION_CONTROL in env:
        original = env[COMPOSITION_CONTROL] == 'dense-q8'
        controls = ORIGINAL_DENSE_CONTROLS if original else COMPOSITION_DELTA
        need(all(env.get(k) == v for k, v in controls.items()) and CONTROL not in env and
             env.get('STRATA_Q4_HC_HPA_WEIGHTS', None if original else '1') == '1',
             'Composition requires its exact immutable controls and retained BF16 primary')
        return 'native-original-dense' if original else 'native-composition'
    if ROUTER_CONTROL in env:
        if W4A4_CONTROL in env:
            need(env[ROUTER_CONTROL] == '1' and env[W4A4_CONTROL] == W4A4_CONTROLS[W4A4_PHASE_PROFILE] and
                 env.get('STRATA_Q4_HC_HPA_WEIGHTS') == '1' and
                 not {CONTROL, DENSE_CONTROL, 'STRATA_Q4_HC_DOT2'} & set(env),
                 'FP32 router ablation requires plain Phase and original HPA/dense')
            return PHASE_ROUTER_IMPL
        need(env[ROUTER_CONTROL] == '1' and not {CONTROL, W4A4_CONTROL, DENSE_CONTROL, 'STRATA_Q4_HC_DOT2'} & set(env),
             'Standalone FP32 router implementation required')
        return 'router-f32'
    if env.get(DENSE_CONTROL) == 'gdn-qkv':
        need(env.get(W4A4_CONTROL) == 'g16-g32pp' and env.get('STRATA_Q4_HC_HPA_WEIGHTS') == '1' and
             not {CONTROL, ROUTER_CONTROL, 'STRATA_Q4_HC_DOT2'} & set(env),
             'GDN QKV-only needs exact ordinary Phase and original HC/router; expert successors are separate profiles')
        return GDN_QKV_IMPL
    if env.get(DENSE_CONTROL) == QSA_OUTPUT_DELTA[DENSE_CONTROL]:
        need(env.get(W4A4_CONTROL) == 'g16-g32pp' and
             not {CONTROL, ROUTER_CONTROL, 'STRATA_Q4_HC_DOT2'} & set(env),
             'QSA output-only needs exact Phase and original HC/router')
        return QSA_OUTPUT_IMPL
    if DENSE_CONTROL in env:
        need(env[DENSE_CONTROL] == '1' and not {CONTROL, W4A4_CONTROL, 'STRATA_Q4_HC_DOT2'} & set(env),
             'Standalone dense W4 implementation required')
        return 'dense-w4a8-f16'
    if W4A4_CONTROL in env:
        need(env[W4A4_CONTROL] in W4A4_IMPLEMENTATIONS and CONTROL not in env,
             'Standalone W4A4 numerical implementation required')
        return W4A4_IMPLEMENTATIONS[env[W4A4_CONTROL]]
    need(env.get(CONTROL) in ('dot4', 'dot8'), 'Declared affine dot implementation required')
    return env[CONTROL]
HTTP_KIND = 'agentops-owned-numerical-window'
HTTP_PLAN_KIND = 'agentops-numerical-window-plan'


def reference_context(declared):
    """Reference admission is distinct from the candidate's runtime arithmetic."""
    need(isinstance(declared, dict) and declared.get('kind') in NATIVE_PROFILES,
         'Explicit supported numerical target required')
    if 'reference_context' in declared:
        need(set(declared) == {'kind', 'environment_delta', 'reference_context'} and
             declared['kind'] == ORIGINAL_DENSE_PROFILE and
             declared['reference_context'] == ORIGINAL_DENSE_E12_REFERENCE,
             'Only the exact restored-e12 original-dense reference context is supported')
        return copy.deepcopy(declared['reference_context'])
    need(set(declared) == {'kind', 'environment_delta'}, 'Exact historical numerical declaration required')
    return None


def require_reference_identity(identity, context):
    need(context == ORIGINAL_DENSE_E12_REFERENCE and
         {k: identity.get(k) for k in ORIGINAL_DENSE_E12_REFERENCE['identity']} ==
         ORIGINAL_DENSE_E12_REFERENCE['identity'], 'Actual restored e12 reference identity differs')


def config_transition(base, candidate, policy, declared):
    context = reference_context(declared)
    delta = declared['environment_delta']
    original_dense = declared['kind'] == ORIGINAL_DENSE_PROFILE
    if context is not None:
        need(delta == ORIGINAL_DENSE_E12_DELTA and
             base['env'].get('STRATA_Q4_HC_HPA_WEIGHTS') == '1' and
             not (set(ORIGINAL_DENSE_CONTROLS) | {CONTROL}) & set(base['env']),
             'Restored e12 reference requires original arithmetic and all five explicit body controls')
    elif original_dense:
        need(delta == ORIGINAL_DENSE_DELTA and base['env'].get(W4A4_CONTROL) == 'g16-g32pp' and
             base['env'].get('STRATA_Q4_HC_HPA_WEIGHTS') == '1' and
             not {'STRATA_Q4_HC_DOT2', COMPOSITION_CONTROL, DENSE_CONTROL, ROUTER_CONTROL, CONTROL} & set(base['env']),
             'Original dense target requires the exact selected phase reference and four new controls')
    elif declared['kind'] == COMPOSITION_PROFILE:
        need(delta == COMPOSITION_DELTA, 'Composition target must name every exact leaf implementation')
        need(base['env'].get('STRATA_Q4_HC_HPA_WEIGHTS') == '1' and
             not {'STRATA_Q4_HC_DOT2', COMPOSITION_CONTROL} & set(base['env']),
             'Composition reference must retain selected BF16 primary and original arithmetic')
    elif declared['kind'] == PHASE_ROUTER_PROFILE:
        need(delta == PHASE_ROUTER_DELTA and resolved_implementation(base['env']) == 'w4a4-phase' and
             resolved_implementation(candidate['env']) == PHASE_ROUTER_IMPL,
             'Change only FP32 routing off the plain Phase expert profile')
    elif declared['kind'] == ROUTER_PROFILE:
        need(delta == {ROUTER_CONTROL: '1'}, 'Router target must name its standalone FP32 implementation')
    elif declared['kind'] == DENSE_PROFILE:
        need(delta == {DENSE_CONTROL: '1'}, 'Dense profile must name its standalone W4A8/W4F16 implementation')
    elif declared['kind'] in W4A4_PROFILES:
        control = W4A4_CONTROLS[declared['kind']]
        need(delta == {W4A4_CONTROL: control}, 'W4A4 target must name its standalone complete implementation')
    else:
        need(isinstance(delta, dict) and set(delta) == {CONTROL} and
             delta[CONTROL] in ('dot4', 'dot8'), 'Numerical target must name its native dot implementation')
    artifact = S.artifact_closure(policy)[0]
    need(base.get('exe') == '/qualified-strata' and base.get('log') == '/dev/stderr',
         'Selected executable/log differs')
    args, env = base['args'], base['env']
    for key, value in {'--spec': '8', '--pipeline-windows': '0', '--prompt-cache': '0',
                       '--adapt-every': '0', '--max-context': '350000', '--kv': 'int8'}.items():
        need(S.option(args, key) == value, 'Numerical baseline option differs: ' + key)
    need('--no-prefill-borrow' in args and '--mtp' not in args and '--mtp-window' not in args,
         'Numerical profile requires owned resident prefill without MTP')
    required = {'STRATA_DFLASH2': artifact['path'], 'STRATA_DFLASH2_TARGET': S.option(args, '--native'),
                'STRATA_DFLASH2_QWEN_HEAD': 'q8', 'STRATA_DFLASH2_QWEN_PROFILE': 'mixed',
                'STRATA_DFLASH2_QWEN_FAST': '1', 'STRATA_DFLASH2_T': '0'}
    need({k: v for k, v in env.items() if k.startswith('STRATA_DFLASH2')} == required and
         not set(S.MTP_ENV) & set(env), 'Numerical v1 requires the selected adaptive DFlash2 policy')
    phase_reference = (original_dense and context is None) or declared['kind'] == PHASE_ROUTER_PROFILE
    forbidden = {CONTROL,DENSE_CONTROL,ROUTER_CONTROL,COMPOSITION_CONTROL} | (set() if phase_reference else {W4A4_CONTROL})
    need(env.get('STRATA_Q4_MICROPIPE') == '4' and env.get('STRATA_Q4_Q8_POLICY') == '1' and
         env.get('STRATA_VERIFY_ALL_RESIDENT') == '1' and not forbidden & set(env),
         'Numerical target requires its exact selected resident comparison profile')
    expected = copy.deepcopy(base)
    expected['env'].update(delta)
    need(candidate == expected, 'Candidate differs beyond the declared native arithmetic')
    return dict(delta)


def qsa_output_config_transition(base, candidate, policy, declared):
    # Native qualification only; do not make a new HTTP/promotion profile by
    # adding the selective identity to SUPPORTED_PROFILES.
    need(declared == {'kind': QSA_OUTPUT_PROFILE, 'environment_delta': QSA_OUTPUT_DELTA} and
         base['env'].get(W4A4_CONTROL) == 'g16-g32pp' and
         not {DENSE_CONTROL, ROUTER_CONTROL, COMPOSITION_CONTROL, CONTROL, 'STRATA_Q4_HC_DOT2',
              'STRATA_HC_Q8', 'STRATA_HC_REQ8', 'STRATA_Q8_PACKED'} & set(base['env']),
         'Selective dense reference must be the exact original-HC/router Phase profile')
    original = copy.deepcopy(base)
    del original['env'][W4A4_CONTROL]
    config_transition(original, base, policy, {'kind': W4A4_PHASE_PROFILE,
                                               'environment_delta': {W4A4_CONTROL: 'g16-g32pp'}})
    expected = copy.deepcopy(base)
    expected['env'].update(QSA_OUTPUT_DELTA)
    need(candidate == expected, 'QSA output-only is the sole allowed runtime change')
    return dict(QSA_OUTPUT_DELTA)


def native_transition(plan, profiles, configs):
    need(plan.get('schema') == NATIVE_SCHEMA and 'kernel_transition' not in plan,
         'Numerical and historical kernel schemas are distinct')
    need(all(profiles[key]['drafter'] == 'dflash2' and profiles[key]['spec'] == 8
             for key in ('reference', 'candidate')), 'Numerical v1 profiles must both be DFlash8')
    if plan['numerical_transition']['kind'] == PHASE_ROUTER_PROFILE:
        base, cand = profiles['reference'], profiles['candidate']
        need(plan.get('phase_anchor') == QUALIFIED_PHASE_ANCHOR and
             base['config_sha256'] == QUALIFIED_PHASE_ANCHOR['config_sha256'] and
             base['source_commit'] == cand['source_commit'] != QUALIFIED_PHASE_ANCHOR['source_commit'] and
             base['elf_sha256'] == cand['elf_sha256'] != QUALIFIED_PHASE_ANCHOR['elf_sha256'] and
             base['binary'] == cand['binary'],
             'Ablation needs the exact qualified Phase config and both arms on one new ELF')
    else:
        need('phase_anchor' not in plan, 'Phase anchor is specific to the router ablation')
    if plan['numerical_transition'].get('kind') == QSA_OUTPUT_PROFILE:
        left, right = profiles['reference'], profiles['candidate']
        need(all(left[k] == right[k] for k in ('binary', 'elf_sha256', 'source_commit')),
             'Selective dense must compare the exact same source/ELF')
        return qsa_output_config_transition(configs['reference'], configs['candidate'], plan['policy'],
                                            plan['numerical_transition'])
    context = reference_context(plan['numerical_transition'])
    if context is not None:
        require_reference_identity(profiles['reference'], context)
    return config_transition(configs['reference'], configs['candidate'], plan['policy'], plan['numerical_transition'])


def execution_profile_key(arm, mode):
    need(arm in ('reference', 'candidate', 'forced-reject') and mode in ('state', 'decode', 'performance', 'capacity'),
         'Unknown numerical execution arm/mode')
    # All state arms, including the actual-T1 oracle, execute the new target.
    # Clean prefill/capacity comparison keeps the real old baseline identity.
    return 'candidate' if mode == 'state' or arm != 'reference' else 'reference'


def dense_shapes():
    result = {}
    for layer in range(40):
        shapes = ([('attn_q.weight', 2048, 8192), ('attn_k.weight', 2048, 512),
                   ('attn_v.weight', 2048, 512), ('attn_output.weight', 4096, 2048)] if layer % 4 == 3 else
                  [('attn_qkv.weight', 2048, 8192), ('attn_gate.weight', 2048, 4096), ('ssm_out.weight', 4096, 2048)])
        for suffix, k, m in shapes:
            result[f'blk.{layer}.{suffix}'] = (layer, k, m)
    return result


def bank_log_ready(log, implementation):
    if implementation == PHASE_ROUTER_IMPL:
        return (bool(re.search(r'^QWEN4_PHASE_ROUTER_PROFILE ', log, re.M)) and
                bank_log_ready(log, 'w4a4-phase') and bank_log_ready(log, 'router-f32'))
    if implementation in (QSA_OUTPUT_IMPL, GDN_QKV_IMPL):
        return bank_log_ready(log, 'w4a4-phase') and bank_log_ready(log, 'dense-w4a8-f16')
    if implementation == 'native-original-dense':
        return (bool(re.search(r'^NATIVE_COMPOSITION_PROFILE ', log, re.M)) and
                bank_log_ready(log, 'w4a4-phase') and
                len(re.findall(r'^DENSE_Q8_ORIGINAL_OWNER_COMPLETE ', log, re.M)) >= 4 and
                HC.bank_startup_complete(log) and bank_log_ready(log, 'router-f32'))
    if implementation == 'native-composition':
        return (bool(re.search(r'^NATIVE_COMPOSITION_PROFILE ', log, re.M)) and
                bank_log_ready(log, 'w4a4-phase') and bank_log_ready(log, 'dense-w4a8-f16') and
                HC.bank_startup_complete(log) and bank_log_ready(log, 'router-f32'))
    if implementation == 'router-f32':
        return bool(re.search(r'^QWEN4_ROUTER_PROFILE ', log, re.M))
    if implementation == 'dense-w4a8-f16':
        return len(re.findall(r'^DENSE_W4_OWNER_COMPLETE ', log, re.M)) >= 4
    return bool(re.search(r'^AFFINE_GU_BANKS_COMPLETE ', log, re.M))


def router_startup_witness(log):
    declaration = (f'QWEN4_ROUTER_PROFILE math={ROUTER_PROFILE} experts=256 topk=8 '
                   'prompt=fp32 decode=fp32 extra_bytes=0')
    need(log.splitlines().count(declaration) == len(re.findall(r'^QWEN4_ROUTER_PROFILE ', log, re.M)) == 1,
         'One exact FP32 router startup declaration required')
    return {'math_identity': ROUTER_PROFILE, 'experts': 256, 'topk': 8,
            'prompt': 'fp32', 'decode': 'fp32', 'extra_bytes': 0,
            'replacement_bank': False, 'original_router_weights': True,
            'witness_scope': 'Runtime arithmetic declaration; no replacement weight payload or readback claimed'}


def phase_router_startup_witness(log):
    declaration = (f'QWEN4_PHASE_ROUTER_PROFILE math={PHASE_ROUTER_PROFILE} experts={W4A4_PHASE_PROFILE} '
                   f'router={ROUTER_PROFILE} router_extra_bytes=0')
    need(log.splitlines().count(declaration) == len(re.findall(r'^QWEN4_PHASE_ROUTER_PROFILE ', log, re.M)) == 1,
         'One exact Phase/FP32 router startup declaration required')


def runtime_witness(log, implementation):
    if implementation == PHASE_ROUTER_IMPL:
        phase_router_startup_witness(log)
        return {'math_identity': PHASE_ROUTER_PROFILE, 'router': runtime_witness(log, 'router-f32')}
    if implementation in (QSA_OUTPUT_IMPL, GDN_QKV_IMPL):
        gdn = implementation == GDN_QKV_IMPL
        prefix = 'DENSE_W4_GDN_QKV ' if gdn else 'DENSE_W4_QSA_OUTPUT '
        layers = GDN_QKV_LAYERS if gdn else QSA_OUTPUT_LAYERS
        rows = [line for line in log.splitlines() if line.startswith(prefix)]
        required = {f'{prefix}path={path} layer={layer}' for path in ('prefill','verifier-record')
                    for layer in layers}
        allowed = required | {f'{prefix}path=scalar layer={layer}' for layer in layers}
        need(len(rows) == len(set(rows)) and required <= set(rows) <= allowed,
             'Each selected dense projection needs a W4F16 launch and W4A8 verifier graph record')
        other = 'DENSE_W4_QSA_OUTPUT ' if gdn else 'DENSE_W4_GDN_QKV '
        need(not any(line.startswith(other) for line in log.splitlines()), 'Undeclared selective dense consumer')
        return {'math_identity': GDN_QKV_PROFILE if gdn else QSA_OUTPUT_PROFILE, 'required_layers': list(layers),
                'prefill_launch_and_verifier_record': True, 'graph_records_are_not_execution_counts': True}
    if implementation in BODY_IMPLEMENTATIONS.values():
        profile = next(p for p, i in BODY_IMPLEMENTATIONS.items() if i == implementation)
        composition_startup_witness(log, profile)
        return {'math_identity': profile, 'router': runtime_witness(log, 'router-f32')}
    need(implementation == 'router-f32', 'Explicit FP32 router consumer witness required')
    router_startup_witness(log)
    expected = {f'QWEN4_ROUTER_ACTIVE path={path} math={ROUTER_PROFILE} experts=256 topk=8'
                for path in ('prefill', 'decode')}
    observed = [row for row in log.splitlines() if row.startswith('QWEN4_ROUTER_ACTIVE ')]
    need(len(observed) == 2 and set(observed) == expected,
         'Both exact FP32 prompt and decode consumers must execute under one immutable profile')
    return {'math_identity': ROUTER_PROFILE, 'executed_paths': ['prefill', 'decode'],
            'experts': 256, 'topk': 8, 'unchanged_original_weights': True}


def dense_bank_witness(log, qsa_output=False, gdn_qkv=False):
    need(not (qsa_output and gdn_qkv), 'Only one selective dense family is declared')
    expected = dense_shapes()
    if qsa_output:
        expected = {f'blk.{layer}.attn_output.weight': (layer, 4096, 2048) for layer in QSA_OUTPUT_LAYERS}
    if gdn_qkv:
        expected = {f'blk.{layer}.attn_qkv.weight': (layer, 2048, 8192) for layer in GDN_QKV_LAYERS}
    expected_layers = {v[0] for v in expected.values()}
    math_identity = QSA_OUTPUT_PROFILE if qsa_output else GDN_QKV_PROFILE if gdn_qkv else DENSE_PROFILE
    total = sum(k*m//32*22 for _, k, m in expected.values())
    profile = (f'DENSE_W4_PROFILE math={math_identity} layout={DENSE_LAYOUT} layers={len(expected_layers)} banks={len(expected)} '
               f'payload_bytes={total} originals_retained=1 prefill=fp16-expansion-each-call decode=w4a8-direct-f32')
    need(log.splitlines().count(profile) == len(re.findall(r'^DENSE_W4_PROFILE ', log, re.M)) == 1,
         'One exact dense arithmetic/layout startup declaration required')
    pattern = (r'^DENSE_W4_BANK dev=(\d+) layer=(\d+) name=(\S+) K=(\d+) M=(\d+) source_bytes=(\d+) '
               r'packed_bytes=(\d+) verified_bytes=(\d+) full_payload_fnv=([0-9a-f]{16})$')
    matches = re.findall(pattern, log, re.M)
    need(len(matches) == len(re.findall(r'^DENSE_W4_BANK ', log, re.M)) == len(expected),
         'Exactly the declared complete dense sidecar witnesses required')
    banks, layers = {}, {}
    for dev, layer, name, k, m, source, packed, verified, payload_hash in matches:
        dev, layer, k, m, source, packed, verified = map(int, (dev, layer, k, m, source, packed, verified))
        need(name in expected and name not in banks and (layer, k, m) == expected[name] and dev == layer // 10,
             'Dense bank name, shape or owner differs')
        need(source == k * m // 32 * 34 and packed == verified == k * m // 32 * 22,
             'Dense source, sidecar or full readback extent differs')
        banks[name] = {'owner': dev, 'layer': layer, 'K': k, 'M': m, 'source_bytes': source,
                       'runtime_bytes': packed, 'verified_bytes': verified, 'full_payload_fnv': payload_hash}
        layers.setdefault(layer, {'owner': dev, 'banks': []})['banks'].append(name)
    need(set(banks) == set(expected) and set(layers) == expected_layers, 'Dense bank coverage differs')
    pattern = (r'^DENSE_W4_OWNER_COMPLETE math=(\S+) layout=(\S+) dev=(\d+) first=(\d+) last=(\d+) '
               r'banks=(\d+) payload_bytes=(\d+) verified_bytes=(\d+) full_byte_readback=1 fp16_finite=1 originals_retained=1$')
    matches = re.findall(pattern, log, re.M)
    need(len(matches) == len(re.findall(r'^DENSE_W4_OWNER_COMPLETE ', log, re.M)) == 4,
         'Four complete dense owner summaries required')
    owners = {}
    for math_id, layout, dev, first, last, count, payload, verified in matches:
        dev, first, last, count, payload, verified = map(int, (dev, first, last, count, payload, verified))
        owned = [v for v in banks.values() if v['owner'] == dev]
        need(math_id == math_identity and layout == DENSE_LAYOUT and dev in range(4) and dev not in owners and
             (first, last) == (10 * dev, 10 * dev + 10) and count == len(owned) == sum(layer//10 == dev for layer, _, _ in expected.values()) and
             payload == verified == sum(v['runtime_bytes'] for v in owned), 'Dense owner summary differs')
        owners[dev] = {'first': first, 'last': last, 'banks': count, 'payload_bytes': payload, 'verified_bytes': verified}
    payload = sum(v['runtime_bytes'] for v in banks.values())
    need(payload == total and set(owners) == set(range(4)), 'Dense total payload/owner coverage differs')
    return {'banks': banks, 'layers': layers, 'owners': owners, 'resident_dense_banks': len(expected),
            'extra_bytes': payload, 'verified_bytes': payload, 'full_byte_readback': True,
            'finite_prompt_weights': True, 'original_dense_weights_retained': True,
            'math_identity': math_identity, 'layout_identity': DENSE_LAYOUT,
            'hash_scope': 'Full derived dense W4 payload; original expert banks are outside this witness'}


def require_bank_summary(banks, profile):
    if profile == PHASE_ROUTER_PROFILE:
        need(set(banks) == {'math_identity', 'experts', 'router'} and banks['math_identity'] == profile,
             'Exact Phase/router bank summary required')
        require_bank_summary(banks['experts'], W4A4_PHASE_PROFILE)
        require_bank_summary(banks['router'], ROUTER_PROFILE)
    elif profile in BODY_PROFILES:
        need(banks == composition_summary(banks.get('components', {}), profile),
             'Complete composition summary must match all actual component owner payloads')
    elif profile == ROUTER_PROFILE:
        expected = router_startup_witness(f'QWEN4_ROUTER_PROFILE math={ROUTER_PROFILE} experts=256 topk=8 prompt=fp32 decode=fp32 extra_bytes=0')
        need(banks == expected, 'Explicit unchanged-weight FP32 router witness required')
    elif profile == DENSE_PROFILE:
        need(banks.get('resident_dense_banks') == 130 and len(banks.get('banks', {})) == 130 and
             len(banks.get('layers', {})) == 40 and len(banks.get('owners', {})) == 4 and
             banks.get('extra_bytes') == banks.get('verified_bytes') == 879493120 and
             banks.get('math_identity') == DENSE_PROFILE and banks.get('layout_identity') == DENSE_LAYOUT and
             banks.get('full_byte_readback') is True and banks.get('finite_prompt_weights') is True and
             banks.get('original_dense_weights_retained') is True,
             'Complete explicit dense W4 owner payload required')
    else:
        need(profile in (PROFILE, *W4A4_PROFILES), 'Unknown bank summary profile')
        packed_experts, extra_bytes = W4A4_BANK_INVENTORIES.get(profile, (6144, 3221225472))
        need(banks.get('resident_experts') == 10240 and banks.get('packed_experts') == packed_experts and
             banks.get('extra_bytes') == extra_bytes and
             (profile not in W4A4_PROFILES or banks.get('math_identity') == profile) and banks.get('full_byte_readback') is True and
             len(banks.get('layers', {})) == 40,
             'Every numerical state arm must execute the complete new resident target')


def bank_witness(log, dot):
    """Require the loader's full replacement-bank readback, not just its env."""
    if dot == PHASE_ROUTER_IMPL:
        phase_router_startup_witness(log)
        result = {'math_identity': PHASE_ROUTER_PROFILE, 'experts': bank_witness(log, 'w4a4-phase'),
                  'router': router_startup_witness(log)}
        require_bank_summary(result, PHASE_ROUTER_PROFILE)
        return result
    if dot in (QSA_OUTPUT_IMPL, GDN_QKV_IMPL):
        need(not any(line.startswith(('NATIVE_COMPOSITION_PROFILE ', 'QWEN4_ROUTER_PROFILE ', 'QWEN4_MODALITY_PROFILE ',
                                    'QWEN4_HC_DOT2_', 'QWEN4_HC_MIXED_BF16_'))
                     for line in log.splitlines()), 'Unexpected altered HC/router or modality profile')
        gdn = dot == GDN_QKV_IMPL
        return {'math_identity': GDN_QKV_PROFILE if gdn else QSA_OUTPUT_PROFILE, 'experts': bank_witness(log, 'w4a4-phase'),
                'dense': dense_bank_witness(log, qsa_output=not gdn, gdn_qkv=gdn)}
    if dot in BODY_IMPLEMENTATIONS.values():
        profile = next(p for p, i in BODY_IMPLEMENTATIONS.items() if i == dot)
        composition_startup_witness(log, profile)
        return composition_summary({'experts': bank_witness(log, 'w4a4-phase'),
            'dense': original_dense_bank_witness(log) if profile == ORIGINAL_DENSE_PROFILE else dense_bank_witness(log),
            'hc': HC.bank_witness(log, '2'), 'router': router_startup_witness(log)}, profile)
    if dot == 'router-f32':
        return router_startup_witness(log)
    if dot == 'dense-w4a8-f16':
        return dense_bank_witness(log)
    profiles = {W4A4_IMPLEMENTATIONS[control]: profile for profile, control in W4A4_CONTROLS.items()}
    need(dot in ('dot4', 'dot8', *profiles), 'Unknown numerical bank implementation')
    w4a4 = dot in profiles
    profile = profiles[dot] if w4a4 else PROFILE
    front32 = profile in (W4A4_FRONT32_PROFILE, W4A4_FRONT32_COEFF16_PROFILE)
    coeff16 = profile in (W4A4_COEFF16_PROFILE, W4A4_FRONT32_COEFF16_PROFILE)
    packed_experts, expected_extra = W4A4_BANK_INVENTORIES.get(profile, (6144, 3221225472))
    pattern = (r'^AFFINE_GU_BANK dev=(\d+) layer=(\d+) experts=(\d+) gu_type=(\d+) down_type=(\d+) '
               r'source_bytes=(\d+) runtime_bytes=(\d+) packed_gu_bytes=(\d+) down_offset=(\d+) '
               r'verified_bytes=(\d+) full_payload_fnv=([0-9a-f]{16})$')
    matches = re.findall(pattern, log, re.M)
    need(len(matches) == len(re.findall(r'^AFFINE_GU_BANK ', log, re.M)) == 40,
         'Exactly 40 complete native bank witnesses required')
    rows = {}
    for fields in matches:
        dev, layer, experts, gu, down, source, runtime, packed, offset, verified = map(int, fields[:-1])
        need(0 <= layer < 40 and layer not in rows and dev == layer // 10 and experts == 256,
             'Native bank owner/layer/expert identity differs')
        need(0 < offset < runtime and source > 0 and verified == 256 * runtime,
             'Native bank byte extents/readback differ')
        if front32 and layer < 8:
            expected = ((23, 13, 1835008, 1966080, 1310720, 1310720) if coeff16 else
                        (23, 13, 1835008, 2359296, 1572864, 1572864))
            need((gu, down, source, runtime, packed, offset) == expected,
                 'Declared IQ4_XS GU/Q5_K down Front32 replacement layout differs')
        elif 8 <= layer < 32:
            expected = ((12, 13, 1900544, 1966080, 1310720, 1310720) if coeff16 else
                        (12, 13, 1900544, 2359296, 1572864, 1572864) if w4a4 else
                        (12, 13, 1900544, 2424832, 1703936, 1703936))
            need((gu, down, source, runtime, packed, offset) == expected,
                 'Declared Q4_K GU/Q5_K down replacement layout differs')
        else:
            need(packed == 0 and runtime == source, 'Unselected native bank was transformed')
            if coeff16 or front32:
                expected_original = (23, 13, 1835008, 1114112) if layer < 8 else (13, 14, 2301952, 1441792)
                need((gu, down, source, offset) == expected_original, 'Original outer-layer format or offset differs')
        rows[layer] = {'owner': dev, 'source_bytes': source, 'runtime_bytes': runtime,
                       'gu_type': gu, 'down_type': down, 'verified_bytes': verified,
                       'full_payload_fnv': fields[-1]}
    final = re.findall(r'^AFFINE_GU_BANKS_COMPLETE math=(\S+) dot=(\d+) owners=(\d+) layers=(\d+) '
                       r'experts=(\d+) packed_experts=(\d+) extra_bytes=(\d+) verified_bytes=(\d+) '
                       r'full_byte_readback=(\d+)$', log, re.M)
    need(len(final) == len(re.findall(r'^AFFINE_GU_BANKS_COMPLETE ', log, re.M)) == 1,
         'One complete numerical bank summary required')
    summary = final[0]
    verified = sum(r['verified_bytes'] for r in rows.values())
    extra = sum(256 * (r['runtime_bytes'] - r['source_bytes']) for r in rows.values())
    need(summary[0] == profile and tuple(map(int, summary[1:])) ==
         (8 if w4a4 else int(dot[-1]), 4, 40, 10240, packed_experts, expected_extra, verified, 1) and extra == expected_extra,
         'Numerical bank summary does not match all owner payloads')
    return {'layers': rows, 'resident_experts': 10240, 'packed_experts': packed_experts,
            'extra_bytes': extra, 'verified_bytes': verified, 'full_byte_readback': True, 'math_identity': profile,
            'hash_scope': 'Loader identity and full runtime payload; not an original GGUF prefix hash'}


def composition_startup_witness(log, profile=COMPOSITION_PROFILE):
    need(profile in BODY_PROFILES, 'Explicit body arithmetic required')
    original = profile == ORIGINAL_DENSE_PROFILE
    layout = ORIGINAL_DENSE_LAYOUT if original else COMPOSITION_LAYOUT
    dense = 'original-q8' if original else 'w4a8-w4f16'
    extra = 3494903808 if original else 4374396928
    declaration = (f'NATIVE_COMPOSITION_PROFILE math={profile} layout={layout} '
                   f'experts=phase-g16-g32 hc=bf16-dot2 dense={dense} router=fp32 '
                   f'extra_bytes={extra} original_head=1')
    need(log.splitlines().count(declaration) == len(re.findall(r'^NATIVE_COMPOSITION_PROFILE ', log, re.M)) == 1,
         'One exact joint arithmetic/layout declaration required')
    if original:
        need(not re.search(r'^DENSE_W4_', log, re.M), 'Original dense target cannot claim a W4 dense payload')
    return {'math_identity': profile, 'layout_identity': layout,
            'original_head': True, 'extra_bytes': extra}


def original_dense_bank_witness(log):
    """Typed full original Q8 byte comparison; no derived dense allocation."""
    need(not re.search(r'^DENSE_W4_', log, re.M), 'Original dense target observed W4 sidecars')
    expected = dense_shapes()
    pattern = (r'^DENSE_Q8_ORIGINAL_BANK dev=(\d+) layer=(\d+) name=(\S+) K=(\d+) M=(\d+) type=8 '
               r'source_bytes=(\d+) verified_bytes=(\d+) full_payload_fnv=([0-9a-f]{16})$')
    matches = re.findall(pattern, log, re.M)
    need(len(matches) == len(re.findall(r'^DENSE_Q8_ORIGINAL_BANK ', log, re.M)) == 130,
         'Exactly130 original Q8 byte readbacks required')
    banks, layers = {}, {}
    for dev, layer, name, k, m, source, verified, payload_hash in matches:
        dev, layer, k, m, source, verified = map(int, (dev, layer, k, m, source, verified))
        need(name in expected and name not in banks and (layer,k,m)==expected[name] and dev==layer//10 and
             source==verified==k*m//32*34, 'Original dense shape/type/owner/extent differs')
        banks[name] = {'owner':dev,'layer':layer,'K':k,'M':m,'type':8,'source_bytes':source,
                       'runtime_bytes':source,'verified_bytes':verified,'full_payload_fnv':payload_hash}
        layers.setdefault(layer,{'owner':dev,'banks':[]})['banks'].append(name)
    need(set(banks)==set(expected) and set(layers)==set(range(40)), 'Original dense coverage differs')
    pattern = (r'^DENSE_Q8_ORIGINAL_OWNER_COMPLETE math=(\S+) dev=(\d+) first=(\d+) last=(\d+) '
               r'banks=(\d+) source_bytes=(\d+) verified_bytes=(\d+) full_byte_readback=1 source_equal=1 extra_bytes=0$')
    matches = re.findall(pattern, log, re.M)
    need(len(matches)==len(re.findall(r'^DENSE_Q8_ORIGINAL_OWNER_COMPLETE ',log,re.M))==4,
         'Four complete original dense owners required')
    owners={}
    for math_id,dev,first,last,count,source,verified in matches:
        dev,first,last,count,source,verified=map(int,(dev,first,last,count,source,verified))
        owned=[r for r in banks.values() if r['owner']==dev]
        need(math_id==ORIGINAL_DENSE_PROFILE and dev in range(4) and dev not in owners and
             (first,last)==(dev*10,dev*10+10) and count==len(owned)==(32 if dev%2==0 else 33) and
             source==verified==sum(r['source_bytes'] for r in owned)==ORIGINAL_DENSE_OWNER_BYTES[dev],
             'Original dense owner summary differs')
        owners[dev]={'first':first,'last':last,'banks':count,'payload_bytes':source,'verified_bytes':verified}
    need(set(owners)==set(range(4)), 'Original dense owner coverage differs')
    return {'banks':banks,'layers':layers,'owners':owners,'resident_dense_banks':130,'extra_bytes':0,
            'source_bytes':1359216640,'verified_bytes':1359216640,'full_byte_readback':True,'source_equal':True,
            'original_dense_weights_retained':True,'math_identity':ORIGINAL_DENSE_PROFILE,
            'weight_format':'original-q8_0','replacement_bank':False,
            'hash_scope':'All original130 Q8 dense payloads read back and compared byte-for-byte with exact GGUF source'}


def owner_rows(value, count, label):
    need(isinstance(value, dict) and len(value) == count and
         {str(i) for i in value} == {str(i) for i in range(count)}, label + ' owner/layer coverage differs')
    return {int(i): row for i, row in value.items()}


def composition_summary(components, profile=COMPOSITION_PROFILE):
    """Recompute joint memory from leaf row extents; primary HC is not extra VRAM."""
    need(profile in BODY_PROFILES, 'Explicit joint numerical target required')
    original = profile == ORIGINAL_DENSE_PROFILE
    need(isinstance(components, dict) and set(components) == {'experts', 'dense', 'hc', 'router'},
         'Every explicit composition component is required')
    experts, dense, hc, router = [components[k] for k in ('experts', 'dense', 'hc', 'router')]
    require_bank_summary(experts, W4A4_PHASE_PROFILE)
    if original:
        need(dense.get('math_identity')==ORIGINAL_DENSE_PROFILE and dense.get('weight_format')=='original-q8_0' and
             dense.get('replacement_bank') is False and dense.get('source_equal') is True and
             dense.get('full_byte_readback') is True and dense.get('original_dense_weights_retained') is True and
             dense.get('resident_dense_banks')==130 and dense.get('extra_bytes')==0 and
             dense.get('source_bytes')==dense.get('verified_bytes')==1359216640,
             'Complete original dense byte witness required; no replacement allocation')
    else: require_bank_summary(dense, DENSE_PROFILE)
    require_bank_summary(router, ROUTER_PROFILE)
    erows = owner_rows(experts.get('layers'), 40, 'Expert')
    drows = dense.get('banks', {})
    need(set(drows) == set(dense_shapes()), 'All130 dense component matrices required')
    for layer, row in erows.items():
        need(row.get('owner') == layer // 10 and type(row.get('runtime_bytes')) is int and
             type(row.get('source_bytes')) is int and 0 < row['source_bytes'] <= row['runtime_bytes'] and
             row.get('verified_bytes') == 256 * row['runtime_bytes'] and
             re.fullmatch('[0-9a-f]{16}', row.get('full_payload_fnv', '')),
             'Composition expert readback or ownership differs')
        if 8 <= layer < 32:
            need((row.get('gu_type'), row.get('down_type'), row['source_bytes'], row['runtime_bytes']) ==
                 (12, 13, 1900544, 2359296), 'Composition W4 expert layout differs')
        else: need(row['runtime_bytes'] == row['source_bytes'], 'Unselected expert payload changed')
    for name, (layer, k, m) in dense_shapes().items():
        row = drows[name]
        need((row.get('owner'), row.get('layer'), row.get('K'), row.get('M'), row.get('source_bytes'),
              row.get('runtime_bytes'), row.get('verified_bytes')) ==
             (layer // 10, layer, k, m, k*m//32*34, k*m//32*(34 if original else 22), k*m//32*(34 if original else 22)) and
             (not original or row.get('type') == 8) and
             re.fullmatch('[0-9a-f]{16}', row.get('full_payload_fnv', '')), 'Composition dense extent differs')
    dense_owners = owner_rows(dense.get('owners'), 4, 'Dense')
    dense_layers = owner_rows(dense.get('layers'), 40, 'Dense layer')
    for dev, row in dense_owners.items():
        owned = [r for r in drows.values() if r['owner'] == dev]
        payload = sum(r['runtime_bytes'] for r in owned)
        need(row == {'first': dev*10, 'last': dev*10+10, 'banks': len(owned),
                     'payload_bytes': payload, 'verified_bytes': payload}, 'Dense component owner summary differs')
    for layer, row in dense_layers.items():
        expected_names = {name for name, r in drows.items() if r['layer'] == layer}
        need(row.get('owner') == layer // 10 and isinstance(row.get('banks'), list) and
             len(row['banks']) == len(expected_names) and set(row['banks']) == expected_names,
             'Dense component layer summary differs')
    expected_hc = {f'{l}/{h}/{r}': (l // 10, e) for l in range(40)
                   for h in ('attn', 'ffn') for r, e in HC.ELEMENTS.items()}
    primary = hc.get('primary_bf16', {})
    need(hc.get('math_identity') == HC.PROFILE and hc.get('runtime_weight_kind') == 1 and
         hc.get('decode_sidecar_kind') == 6 and hc.get('matrix_count') == 240 and hc.get('hc_halves') == 80 and
         hc.get('full_byte_readback') is True and hc.get('verified_bytes') == hc.get('extra_vram_bytes') == 676331520 and
         primary.get('matrix_count') == 240 and primary.get('verified_bytes') == 676331520 and
         primary.get('full_byte_readback') is True, 'Both complete HC primary and decode sidecar witnesses required')
    for part in (hc, primary):
        need(set(part.get('matrices', {})) == set(expected_hc), 'HC component matrix inventory differs')
        owners = owner_rows(part.get('owners'), 4, 'HC')
        for name, (dev, elements) in expected_hc.items():
            row = part['matrices'][name]
            need((row.get('owner'), row.get('elements'), row.get('bytes'), row.get('verified_bytes')) ==
                 (dev, elements, 2*elements, 2*elements) and re.fullmatch('[0-9a-f]{16}', row.get('payload_fnv', '')),
                 'Composition HC typed readback differs')
            if part is hc:
                need(type(row.get('rounded_words')) is int and 0 <= row['rounded_words'] <= elements,
                     'Invalid HC converted-word count')
        for dev, row in owners.items():
            owned = [r for r in part['matrices'].values() if r['owner'] == dev]
            need(row.get('matrices') == len(owned) == 60 and row.get('verified_bytes') ==
                 sum(r['verified_bytes'] for r in owned) == 169082880, 'Composition HC owner extent differs')
            if part is hc:
                need(row.get('words') == sum(r['elements'] for r in owned) and
                     row.get('rounded_words') == sum(r['rounded_words'] for r in owned), 'HC owner conversion count differs')
    owners = {}
    for dev in range(4):
        ex = [r for r in erows.values() if r['owner'] == dev]
        de = [r for r in drows.values() if r['owner'] == dev]
        hr = [r for r in hc['matrices'].values() if r['owner'] == dev]
        pr = [r for r in primary['matrices'].values() if r['owner'] == dev]
        row = {'expert_extra_bytes': sum(256*(r['runtime_bytes']-r['source_bytes']) for r in ex),
               'expert_verified_bytes': sum(r['verified_bytes'] for r in ex),
               'dense_extra_bytes': 0 if original else sum(r['runtime_bytes'] for r in de),
               'dense_verified_bytes': sum(r['verified_bytes'] for r in de),
               'hc_sidecar_extra_bytes': sum(r['bytes'] for r in hr),
               'hc_sidecar_verified_bytes': sum(r['verified_bytes'] for r in hr),
               'hc_primary_verified_bytes': sum(r['verified_bytes'] for r in pr)}
        row['extra_bytes'] = sum(row[k] for k in ('expert_extra_bytes','dense_extra_bytes','hc_sidecar_extra_bytes'))
        row['verified_bytes'] = sum(row[k] for k in ('expert_verified_bytes','dense_verified_bytes',
                                                   'hc_sidecar_verified_bytes','hc_primary_verified_bytes'))
        need(row['extra_bytes'] == (ORIGINAL_DENSE_OWNER_EXTRA if original else COMPOSITION_OWNER_EXTRA)[dev],
             'Joint per-owner extra payload differs')
        owners[dev] = row
    need(sum(r['expert_extra_bytes'] for r in owners.values()) == experts['extra_bytes'] and
         sum(r['expert_verified_bytes'] for r in owners.values()) == experts['verified_bytes'] and
         sum(r['dense_extra_bytes'] for r in owners.values()) == dense['extra_bytes'], 'Joint component totals differ')
    return {'math_identity': profile, 'layout_identity': ORIGINAL_DENSE_LAYOUT if original else COMPOSITION_LAYOUT,
            'components': components, 'owners': {str(d): r for d, r in owners.items()},
            'extra_bytes': 3494903808 if original else 4374396928,
            'verified_bytes': sum(r['verified_bytes'] for r in owners.values()),
            'hc_primary_verified_bytes': 676331520, 'primary_hc_counted_as_extra': False,
            'full_byte_readback': True, 'original_head': True,
            'scope': ('All expert banks, original Q8 dense payloads, HC sidecars and separate primary BF16 readbacks; router retains original weights'
                      if original else 'All expert banks, dense sidecars, HC sidecars and separate primary BF16 readbacks; router retains original weights')}


def phase_router_decode_screen(arms):
    """Report pooled actual work, and isolate the equal-generated-count subset."""
    need([arm['arm'] for arm in arms] == ['reference', 'candidate'], 'Paired Phase decode arms required')
    keys = [f'agentops/{i}' for i in range(28)]
    need(all(set(arm['rows']) == set(keys) for arm in arms), 'Full28 decode input inventory differs')
    left, right = [arm['rows'] for arm in arms]
    equal_work = [key for key in keys if left[key]['generated'] == right[key]['generated']]

    def pooled(rows, cohort):
        generated = sum(rows[key]['generated'] for key in cohort)
        tg_ms = sum(rows[key]['tg_ms'] for key in cohort)
        return {'generated': generated, 'tg_ms': tg_ms,
                'pooled_tg_tps': 1000 * generated / tg_ms if tg_ms else None}

    return {'requests': len(keys), 'equal_generated_count_requests': len(equal_work),
            'equal_output_ids_requests': sum(left[key]['tokens'] == right[key]['tokens'] for key in keys),
            'all': {'phase': pooled(left, keys), 'phase_router': pooled(right, keys)},
            'equal_generated_count': {'phase': pooled(left, equal_work), 'phase_router': pooled(right, equal_work)},
            'live_task_quality_qualified': False}


def phase_router_prefill_screen(arms):
    """A prefill guardrail, not an end-to-end decode or quality verdict."""
    need([arm['arm'] for arm in arms] == ['reference', 'candidate'], 'Paired Phase prefill arms required')
    totals = []
    for arm in arms:
        rows = [arm['rows'][f'pp64k/{i}'] for i in range(2)]
        need(all(row['prompt'] == row['read_n'] == 65536 and row['reused'] == 0 and
                 math.isfinite(row['pp_ms']) and row['pp_ms'] > 0 for row in rows),
             'Expected two complete fresh 65536-token prefill samples per arm')
        totals.append(sum(row['pp_ms'] for row in rows))
    ratio = totals[1] / totals[0]
    return {'phase_pp_ms': totals[0], 'phase_router_pp_ms': totals[1], 'candidate_over_phase': ratio,
            'maximum_ratio': 1.05, 'within_bound': ratio <= 1.05}


def compare_work(a, b, cap):
    """Fixed-input clean execution only; no old-target equality/quality claim."""
    need(type(cap) is int and cap > 0, 'Positive request budget required')
    for key in ('case', 'input_sha256', 'prompt', 'reused', 'read_n'):
        need(a[key] == b[key], 'Numerical comparison input/prefill work differs: ' + key)
    need(a['reused'] == 0 and a['read_n'] == a['prompt'], 'Clean numerical comparison must execute all input tokens')
    for row in (a, b):
        need(type(row['generated']) is int and 0 < row['generated'] <= cap and
             row['generated'] == len(row['tokens']), 'Invalid numerical output accounting')
        need(all(type(x) is int and 0 <= x < 248320 for x in row['tokens']) and
             row['finish'] in ('length', 'stop'), 'Invalid numerical tokens or finish')
        need(row['finish'] != 'length' or row['generated'] == cap, 'Length finish did not consume the fixed budget')
        for key in ('pp_ms', 'tg_ms'):
            need(type(row[key]) in (int, float) and math.isfinite(row[key]) and row[key] > 0,
                 'Invalid clean numerical timing: ' + key)
    return {'case': a['case'], 'input_and_prefill_work_equal': True,
            'output_ids_equal_diagnostic': a['tokens'] == b['tokens'],
            'finish_equal_diagnostic': a['finish'] == b['finish'],
            'generated_work_equal_diagnostic': a['generated'] == b['generated'],
            'generated': {'reference': a['generated'], 'candidate': b['generated']},
            'request_cap': cap, 'old_target_state_equality_claim': False,
            'task_quality_claim': False, 'ttcr_measured': False}


def http_state_gate(gate, production, candidate, policy):
    identity = gate.get('identity', {})
    plan = identity.get('plan', {})
    target = candidate['numerical_transition']['kind']
    context = reference_context(candidate['numerical_transition'])
    if context is not None:
        require_reference_identity({'source_commit': production['source_commit'],
            'elf_sha256': production['binary']['sha256'],
            'config_sha256': production['config']['sha256']}, context)
    need(target in SUPPORTED_PROFILES, 'Supported HTTP numerical target required')
    need(gate.get('status') == 'NUMERICAL_OWN_TARGET_STATE_AND_ROLLBACK_PASS' and
         identity.get('mode') == 'state' and plan.get('schema') == NATIVE_SCHEMA and
         plan.get('numerical_transition') == candidate['numerical_transition'] and
         gate.get('production_selected') is False and gate.get('promotion_qualified') is False,
         'Numerical HTTP needs a completed, distinct own-target state gate')
    need('kernel_transition' not in plan and 'head_transition' not in candidate and
         'kernel_transition' not in candidate, 'Numerical and historical exact transitions are distinct')
    for role, expected in (('reference', production), ('candidate', candidate)):
        profile = plan.get(role, {})
        need(profile.get('source_commit') == expected['source_commit'] and
             profile.get('elf_sha256') == expected['binary']['sha256'] and
             profile.get('config_sha256') == expected['config']['sha256'] and
             profile.get('drafter') == 'dflash2' and profile.get('spec') == 8,
             'Numerical native/HTTP identity differs: ' + role)
    need(S.state_policy_matches(plan.get('policy'), policy, plan.get('mounts')),
         'Numerical native/HTTP drafter artifact differs')
    need([arm['arm'] for arm in gate['arms']] == ['reference', 'candidate', 'forced-reject'],
         'Numerical state arms incomplete')
    for arm in gate['arms']:
        banks = arm.get('checks', {}).get('numerical_resident_banks', {})
        require_bank_summary(banks, target)
        if target in (ROUTER_PROFILE, *BODY_PROFILES):
            router = {'math_identity': ROUTER_PROFILE, 'executed_paths': ['prefill', 'decode'],
                      'experts': 256, 'topk': 8, 'unchanged_original_weights': True}
            expected = router if target == ROUTER_PROFILE else {'math_identity': target, 'router': router}
            need(arm['checks'].get('numerical_runtime_witness') == expected,
                 'Every own numerical state arm must execute both router consumers')


def require_http_closed(closed, profile):
    need(profile in SUPPORTED_PROFILES, 'Explicit completed numerical profile required')
    expected = {'status': 'COMPLETE', 'owned_cleanup': True, 'production_selected': False}
    if profile in BODY_PROFILES:
        digest = closed.get('numerical_runtime_log_sha256', '')
        need(re.fullmatch('[0-9a-f]{64}', digest), 'Bound raw composition consumer log required')
        expected.update(numerical_runtime_witness={'math_identity': profile,
            'router': {'math_identity': ROUTER_PROFILE, 'executed_paths': ['prefill', 'decode'],
                       'experts': 256, 'topk': 8, 'unchanged_original_weights': True}},
            numerical_runtime_log_sha256=digest)
    need(closed == expected, 'Numerical candidate cleanup or executed consumer witness differs')


def http_runtime_transition(before, after, profile=PROFILE, context=None):
    need(context is None or (profile == ORIGINAL_DENSE_PROFILE and context == ORIGINAL_DENSE_E12_REFERENCE),
         'Unsupported numerical runtime reference context')
    need(after.get('numerical_reference_context') == context,
         'Observed numerical reference context differs from the explicit declaration')
    if context is not None:
        need(before.get('elf_sha256') == context['identity']['elf_sha256'] and
             before.get('config_sha256') == context['identity']['config_sha256'] and
             before.get('numerical_reference_context') in (None, context),
             'Numerical HTTP baseline is not the exact restored e12 process')
    need(profile in SUPPORTED_PROFILES and after.get('architecture_profile') == profile and
         before['runtime_policy'] == after['runtime_policy'] and
         before['argv_sha256'] == after['argv_sha256'] and
         before['environment_sha256'] == after['base_environment_sha256'],
         'Numerical HTTP changed resolved policy, argv or undeclared environment')


def http_raw_accounting(row, response, request):
    """Recheck API output separately from native work, matching serve/server.py.

    request_stats sums native DONE segments. request_timings.predicted_n and
    usage.completion_tokens count frontend output, including inserted reasoning
    wrap-up/tool tokens; rates use the separate native generated count. A length
    finish can also denote a frontend early stop, not an exhausted token cap.
    """
    usage, timing, history = response['usage'], response['timings'], row['history']
    counters = {'fresh_tokens': ('prompt_read', 'prompt_n'), 'reused_tokens': ('reused', 'cache_n'),
                'output_tokens': ('output_tokens', 'predicted_n'),
                'draft_offered': ('drafts_offered', 'draft_n'),
                'draft_accepted': ('drafts_accepted', 'draft_n_accepted')}
    for key, (hkey, tkey) in counters.items():
        need(type(row[key]) is int and row[key] >= 0 and
             row[key] == history[hkey] == timing[tkey], 'Numerical raw counter differs: ' + key)
    generated = row['engine_generated']
    need(type(generated) is int and generated > 0 and generated == history['engine_generated'],
         'Numerical native generated/history counter differs')
    need(row['output_tokens'] == usage['completion_tokens'] and
         usage['prompt_tokens'] == history['prompt_total'] == row['fresh_tokens'] + row['reused_tokens'] and
         usage['total_tokens'] == usage['prompt_tokens'] + usage['completion_tokens'] and
         usage.get('prompt_tokens_details', {}).get('cached_tokens', 0) == row['reused_tokens'],
         'Numerical HTTP usage/history differs')
    cap = request['max_tokens']
    need(type(cap) is int and cap > 0 and generated <= cap and row['output_tokens'] <= cap and
         0 <= row['draft_accepted'] <= row['draft_offered'], 'Numerical output/draft budget invalid')
    for key in ('decode_ms', 'prefill_ms', 'http_s', 'ttft_s'):
        need(type(row[key]) in (int, float) and math.isfinite(row[key]) and row[key] > 0,
             'Invalid numerical measured timing: ' + key)
    need(row['decode_ms'] == timing['predicted_ms'] and row['prefill_ms'] == timing['prompt_ms'] and
         row['http_s'] == response['http_s'] and row['ttft_s'] == response['ttft_s'],
         'Numerical raw timings differ')
    # The frontend rounds total ms to one decimal, native tokens/s to one
    # decimal, and ms/token to three. Check their rounding intervals rather
    # than treating the visible output count as native work in either rate.
    low_ms = max(0.0, row['decode_ms'] - 0.05)
    high_ms = row['decode_ms'] + 0.05
    bounds = {
        'predicted_per_second': (1000.0 * generated / high_ms - 0.05,
                                 1000.0 * generated / low_ms + 0.05 if low_ms else math.inf),
        'predicted_per_token_ms': (low_ms / generated - 0.0005, high_ms / generated + 0.0005),
    }
    for key, (low, high) in bounds.items():
        if key in timing:
            value = timing[key]
            need(type(value) in (int, float) and math.isfinite(value) and
                 low - 1e-9 <= value <= high + 1e-9, 'Numerical native rate differs: ' + key)


def http_replay_compare(a, b, package, response_root, canonical_message, aggregate, profile=PROFILE):
    """Fixed requests and actual accounting; changed answers are diagnostics.

    Semantic success and TTCR belong to the independently accepted live tasks.
    This receipt never upgrades a raw exact replay or qualifies a speed gain.
    """
    need(profile in (*SUPPORTED_PROFILES, PHASE_ROUTER_PROFILE), 'Supported replay numerical target required')
    for key in ('kind', 'implementation_sha256', 'tasks', 'sampling', 'limits', 'package_sha256', 'runtime_policy'):
        need(a[key] == b[key], 'Unmatched numerical replay field: ' + key)
    need(a['kind'] == 'agentops-replay' and all(x['status'] in ('PASS', 'MISMATCH') for x in (a, b)),
         'Completed numerical replay records required')
    need(a['package_sha256'] == S.digest(package) and
         len(a['rows']) == len(b['rows']) == len(package['rows']) > 0,
         'Incomplete or different numerical replay package')
    need(a.get('input_witness_sha256') and b.get('input_witness_sha256'),
         'Both numerical rendered-input witnesses required')
    rows = []
    for number, (old, new, frozen) in enumerate(zip(a['rows'], b['rows'], package['rows']), 1):
        need(all(old[key] == new[key] == frozen[key] for key in ('task_id', 'index', 'request_sha256')),
             'Numerical replay request/order differs')
        need(S.digest(S.encoded(frozen['request'])) == frozen['request_sha256'], 'Numerical HTTP bytes differ')
        need(re.fullmatch('[0-9a-f]{64}', old.get('input_ids_sha256') or '') and
             old['input_ids_sha256'] == new.get('input_ids_sha256'), 'Numerical rendered input IDs differ')
        need(old['fresh_tokens'] == new['fresh_tokens'] == frozen['expected_usage']['prompt_tokens'] and
             old['reused_tokens'] == new['reused_tokens'] == 0,
             'Numerical clean replay must execute the same complete prefill work')
        response = json.loads((Path(response_root) / ('response-%04d.json' % number)).read_text())
        need(response['request_sha256'] == frozen['request_sha256'] and
             response['model'] == frozen['request']['model'] and
             response['finish_reason'] in ('stop', 'length', 'tool_calls'), 'Invalid numerical HTTP response')
        http_raw_accounting(new, response, frozen['request'])
        rows.append({'task_id': new['task_id'], 'index': new['index'], 'input_and_prefill_work_equal': True,
                     'old_message_equal_diagnostic': canonical_message(response['message']) == frozen['expected_message'],
                     'old_finish_equal_diagnostic': response['finish_reason'] == frozen['expected_observation']['finish_reason'],
                     'old_generated_work_equal_diagnostic': old['engine_generated'] == new['engine_generated'],
                     'baseline_generated': old['engine_generated'], 'candidate_generated': new['engine_generated'],
                     'request_cap': frozen['request']['max_tokens']})
    need(a['totals'] == aggregate(a['rows']) and b['totals'] == aggregate(b['rows']),
         'Numerical pooled totals not reproducible')
    raw_pass = all(x[k] for x in b['rows'] for k in ('application_exact', 'usage_exact', 'counters_exact'))
    need(b['status'] == ('PASS' if raw_pass else 'MISMATCH'), 'Numerical raw replay verdict inconsistent')
    return {'schema': 1, 'kind': 'agentops-numerical-fixed-input-comparison',
            'status': 'NUMERICAL_INPUT_AND_ACCOUNTING_PASS', 'profile': profile, 'rows': rows,
            'all_rows_input_and_accounting_valid': True, 'raw_harness_status': b['status'],
            'accounting_contract': 'api-output-and-native-done-segments-v1',
            'raw_receipts_unchanged': True, 'old_target_equality_claim': False,
            'baseline_totals': a['totals'], 'candidate_totals': b['totals'],
            'semantic_success': None, 'ttcr_measured': False, 'promotion_qualified': False,
            'scope': 'Fixed old HTTP requests, full rendered inputs and actual accounting. Live tasks separately determine semantic quality and useful completion time.'}


def http_own_replay(run, package, response_root, canonical_message, aggregate, profile, contract=None):
    """Recompute exactness against the new target's own frozen live responses."""
    need(contract is None or contract == ADAPTIVE_REPLAY_CONTRACT, 'Unknown own-target replay contract')
    adaptive = contract is not None
    need(run.get('status') in (('PASS', 'MISMATCH') if adaptive else ('PASS',)),
         'Own-target replay must finish under its declared equality contract')
    # Reuse the raw accounting checks; no cross-profile comparison is inferred.
    checked = http_replay_compare(run, run, package, response_root, canonical_message, aggregate, profile)
    stable = ('fresh_tokens', 'reused_tokens', 'output_tokens', 'engine_generated')
    draft = ('draft_offered', 'draft_accepted')
    counters = stable + draft
    draft_rows = []
    for number, (row, frozen) in enumerate(zip(run['rows'], package['rows']), 1):
        response = json.loads((Path(response_root) / ('response-%04d.json' % number)).read_text())
        expected = frozen['expected_observation']
        counter_equal = all(row[key] == expected[key] for key in counters)
        need(all(row[key] == expected[key] for key in (stable if adaptive else counters)) and
             all(row[key] is True for key in ('application_exact', 'usage_exact')) and
             row['counters_exact'] is counter_equal,
             'Own-target replay work or declared verdict differs')
        need(response['usage'] == frozen['expected_usage'] and
             canonical_message(response['message']) == frozen['expected_message'] and
             response['finish_reason'] == expected['finish_reason'], 'Own-target raw HTTP response differs')
        draft_rows.append({'task_id': row['task_id'], 'index': row['index'],
                           'live': {key: expected[key] for key in draft},
                           'replay': {key: row[key] for key in draft},
                           'equal': all(row[key] == expected[key] for key in draft)})
    return {'status': ('OWN_NUMERICAL_HTTP_RESULT_EXACT_ADAPTIVE_WORK_VALID' if adaptive
                       else 'OWN_NUMERICAL_HTTP_REPLAY_EXACT'), 'profile': profile,
            'request_count': len(checked['rows']), 'package_sha256': run['package_sha256'],
            'input_witness_sha256': run['input_witness_sha256'], 'totals': run['totals'],
            'contract': contract, 'raw_harness_status': run['status'],
            'accounting_contract': checked['accounting_contract'],
            'draft_work_rows': draft_rows, 'changed_draft_rows': sum(not row['equal'] for row in draft_rows),
            'raw_receipts_unchanged': True, 'old_target_equality_claim': False,
            'scope': ('Exact own-target responses/usage/finish and committed work, with actual internally consistent adaptive draft work; live task quality is separate.' if adaptive
                      else 'Exact new-target live responses, usage, generated work and draft counters on replay; live task quality is separate.')}
