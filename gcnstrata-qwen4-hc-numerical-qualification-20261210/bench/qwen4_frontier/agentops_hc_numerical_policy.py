"""Explicit HC W16A16/DOT2 target; native admission, not HTTP promotion.

This target has its own schema and control. The shared numerical workflow keeps
fixed inputs/accounting and exact same-new-target state comparisons. AFFINE v1
and historical exact schemas do not admit this target implicitly.
"""
import copy
import importlib.util
from pathlib import Path
import re

_spec = importlib.util.spec_from_file_location('hc_numerical_shared', Path(__file__).with_name('agentops_numerical_policy.py'))
N = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(N)
need = N.need

NATIVE_SCHEMA = 'qwen4.decode.hc-dot2-numerical-qualification.v2'
PROFILE = 'qwen4-hc-w16a16-dot2-f32-v1'
CONTROL = 'STRATA_Q4_HC_DOT2'
LEGACY_HPA_CONTROL = 'STRATA_Q4_HC_HPA_WEIGHTS'
ENVIRONMENT_DELTA = {CONTROL: '1', LEGACY_HPA_CONTROL: '0'}
BANK_STARTUP_PREFIX = 'QWEN4_HC_DOT2_BANKS_COMPLETE '
ELEMENTS = {'down': 8192 * 256, 'up': 256 * 8192, 'inject': 8192 * 4}


def config_transition(base, candidate, policy, declared):
    need(isinstance(declared, dict) and set(declared) == {'kind', 'environment_delta'} and
         declared.get('kind') == PROFILE and declared.get('environment_delta') == ENVIRONMENT_DELTA,
         'Explicit standalone HC DOT2 numerical target required')
    N.selected_dflash_baseline(base, policy)
    need(not {CONTROL, N.CONTROL} & set(base['env']),
         'HC numerical reference must be the selected original arithmetic')
    need(base['env'].get(LEGACY_HPA_CONTROL) == '1',
         'HC numerical reference must retain selected original BF16 HPA')
    expected = copy.deepcopy(base)
    expected['env'].update(ENVIRONMENT_DELTA)
    need(candidate == expected, 'HC candidate differs beyond the declared arithmetic')
    return dict(ENVIRONMENT_DELTA)


def native_transition(plan, profiles, configs):
    need(plan.get('schema') == NATIVE_SCHEMA and
         not {'kernel_transition', 'head_transition'} & set(plan),
         'HC numerical and other transition schemas are distinct')
    need(all(profiles[key]['drafter'] == 'dflash2' and profiles[key]['spec'] == 8
             for key in ('reference', 'candidate')), 'HC v1 profiles must both be DFlash8')
    return config_transition(configs['reference'], configs['candidate'], plan['policy'], plan['numerical_transition'])


# These shared decisions retain exact state equality within the new target and
# fixed-input work validation across old/new targets. They do not compare old
# BF16 state as a mandatory numerical or quality ceiling.
execution_profile_key = N.execution_profile_key
compare_work = N.compare_work


def bank_startup_complete(log):
    # Owners can finish in any order; a single footer is not a full-model gate.
    return sum(line.startswith(BANK_STARTUP_PREFIX) for line in log.splitlines()) >= 4


def bank_witness(log, control):
    need(control == '1', 'HC DOT2 witness requires its exact control')
    pattern = (r'^QWEN4_HC_DOT2_MATRIX dev=(\d+) name=blk\.(\d+)\.hc_(attn|ffn)_(down|up|inject)\.weight '
               r'kind=(\d+) elements=(\d+) bytes=(\d+) verified_bytes=(\d+) '
               r'payload_fnv=([0-9a-f]{16}) rounded_words=(\d+)$')
    matches = re.findall(pattern, log, re.M)
    need(len(matches) == len(re.findall(r'^QWEN4_HC_DOT2_MATRIX ', log, re.M)) == 240,
         'Exactly 240 complete resident HC matrix witnesses required')
    rows = {}
    for fields in matches:
        dev_s, layer_s, half, role, kind_s, elems_s, size_s, verified_s, payload, changed_s = fields
        dev, layer, kind, elems, size, verified, changed = map(int,
            (dev_s, layer_s, kind_s, elems_s, size_s, verified_s, changed_s))
        key = (layer, half, role)
        need(0 <= layer < 40 and str(layer) == layer_s and dev == layer // 10 and
             key not in rows and kind == 6, 'HC owner/name/kind identity differs')
        need(elems == ELEMENTS[role] and size == verified == elems * 2 and 0 <= changed <= elems,
             'HC typed payload extent or full readback differs')
        rows[key] = {'owner': dev, 'elements': elems, 'bytes': size,
                     'verified_bytes': verified, 'rounded_words': changed, 'payload_fnv': payload}
    need(set(rows) == {(layer, half, role) for layer in range(40)
                      for half in ('attn', 'ffn') for role in ELEMENTS},
         'All 80 HC halves and all three matrices must be witnessed')
    footer = (r'^QWEN4_HC_DOT2_BANKS_COMPLETE math=(\S+) dev=(\d+) matrices=(\d+) words=(\d+) '
              r'verified_bytes=(\d+) rounded_words=(\d+) full_byte_readback=(\d+) extra_vram_bytes=(\d+)$')
    completions = re.findall(footer, log, re.M)
    need(len(completions) == len(re.findall(r'^QWEN4_HC_DOT2_BANKS_COMPLETE ', log, re.M)) == 4,
         'One complete HC footer per owner required')
    owners = {}
    for values in completions:
        math, dev_s, count_s, words_s, verified_s, changed_s, full_s, extra_s = values
        dev, count, words, verified, changed, full, extra = map(int, values[1:])
        need(math == PROFILE and dev in range(4) and dev not in owners,
             'HC owner completion identity differs')
        actual = [row for row in rows.values() if row['owner'] == dev]
        need((count, words, verified, changed, full, extra) ==
             (len(actual), sum(row['elements'] for row in actual),
              sum(row['verified_bytes'] for row in actual), sum(row['rounded_words'] for row in actual), 1, 0),
             'HC owner footer does not cover its actual resident matrices')
        need(count == 60 and verified == 169082880, 'HC ten-layer owner extent differs')
        owners[dev] = {'matrices': count, 'words': words, 'verified_bytes': verified,
                       'rounded_words': changed}
    verified = sum(row['verified_bytes'] for row in rows.values())
    need(verified == 676331520 and set(owners) == set(range(4)), 'HC full-model coverage differs')
    return {'math_identity': PROFILE, 'runtime_weight_kind': 6, 'matrix_count': 240,
            'hc_halves': 80, 'owners': owners, 'verified_bytes': verified,
            'full_byte_readback': True, 'extra_vram_bytes': 0,
            'matrices': {f'{layer}/{half}/{role}': value for (layer, half, role), value in rows.items()},
            'scope': 'Actual resident FP16 payload readback against its declared conversion; not old-BF16 state or task-quality equality.'}
