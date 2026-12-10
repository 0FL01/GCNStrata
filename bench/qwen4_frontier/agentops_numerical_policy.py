"""Declared native arithmetic: own-target state and separate task quality.

Historical exact kernel/weight transitions retain their meaning. This schema
admits the affine W4A8 GU or complete W4A4 expert with unchanged model files,
sampling, context, placement and DFlash policy. Numerical quality is a later
live task gate; neither a token mismatch nor this module grants that gate.
"""
import copy
import importlib.util
import math
from pathlib import Path
import re

_spec = importlib.util.spec_from_file_location('numerical_spec_artifacts', Path(__file__).with_name('agentops_spec_policy.py'))
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)
need = S.need

NATIVE_SCHEMA = 'qwen4.decode.numerical-qualification.v1'
PROFILE = 'qwen4-q4k-affine-w4a8-v1'
CONTROL = 'STRATA_Q4_AFFINE_GU'
W4A4_PROFILE = 'qwen4-expert-affine-w4a4-midpoint-v1'
W4A4_CONTROL = 'STRATA_Q4_W4A4'


def resolved_implementation(env):
    if W4A4_CONTROL in env:
        need(env[W4A4_CONTROL] == '1' and CONTROL not in env,
             'Standalone W4A4 numerical implementation required')
        return 'w4a4'
    need(env.get(CONTROL) in ('dot4', 'dot8'), 'Declared affine dot implementation required')
    return env[CONTROL]


def config_transition(base, candidate, policy, declared):
    need(isinstance(declared, dict) and set(declared) == {'kind', 'environment_delta'} and
         declared.get('kind') in (PROFILE, W4A4_PROFILE), 'Explicit supported numerical target required')
    delta = declared['environment_delta']
    if declared['kind'] == W4A4_PROFILE:
        need(delta == {W4A4_CONTROL: '1'}, 'W4A4 target must name its standalone complete implementation')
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
    need(env.get('STRATA_Q4_MICROPIPE') == '4' and env.get('STRATA_Q4_Q8_POLICY') == '1' and
         env.get('STRATA_VERIFY_ALL_RESIDENT') == '1' and not {CONTROL,W4A4_CONTROL} & set(env),
         'Numerical v1 requires the resident e12 micro4 comparison profile')
    expected = copy.deepcopy(base)
    expected['env'].update(delta)
    need(candidate == expected, 'Candidate differs beyond the declared native arithmetic')
    return dict(delta)


def native_transition(plan, profiles, configs):
    need(plan.get('schema') == NATIVE_SCHEMA and 'kernel_transition' not in plan,
         'Numerical and historical kernel schemas are distinct')
    need(all(profiles[key]['drafter'] == 'dflash2' and profiles[key]['spec'] == 8
             for key in ('reference', 'candidate')), 'Numerical v1 profiles must both be DFlash8')
    return config_transition(configs['reference'], configs['candidate'], plan['policy'], plan['numerical_transition'])


def execution_profile_key(arm, mode):
    need(arm in ('reference', 'candidate', 'forced-reject') and mode in ('state', 'performance', 'capacity'),
         'Unknown numerical execution arm/mode')
    # All state arms, including the actual-T1 oracle, execute the new target.
    # Clean prefill/capacity comparison keeps the real old baseline identity.
    return 'candidate' if mode == 'state' or arm != 'reference' else 'reference'


def bank_witness(log, dot):
    """Require the loader's full replacement-bank readback, not just its env."""
    need(dot in ('dot4', 'dot8', 'w4a4'), 'Unknown numerical bank implementation')
    w4a4 = dot == 'w4a4'
    profile = W4A4_PROFILE if w4a4 else PROFILE
    expected_extra = 2818572288 if w4a4 else 3221225472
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
        if 8 <= layer < 32:
            expected = (12, 13, 1900544, 2359296, 1572864, 1572864) if w4a4 else (12, 13, 1900544, 2424832, 1703936, 1703936)
            need((gu, down, source, runtime, packed, offset) == expected,
                 'Declared Q4_K GU/Q5_K down replacement layout differs')
        else:
            need(packed == 0 and runtime == source, 'Unselected native bank was transformed')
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
         (8 if w4a4 else int(dot[-1]), 4, 40, 10240, 6144, expected_extra, verified, 1) and extra == expected_extra,
         'Numerical bank summary does not match all owner payloads')
    return {'layers': rows, 'resident_experts': 10240, 'packed_experts': 6144,
            'extra_bytes': extra, 'verified_bytes': verified, 'full_byte_readback': True, 'math_identity': profile,
            'hash_scope': 'Loader identity and full runtime payload; not an original GGUF prefix hash'}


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
