"""Explicit BF16-prefill / FP16-DOT2-decode target; native admission.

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

NATIVE_SCHEMA = 'qwen4.decode.hc-mixed-numerical-qualification.v1'
PROFILE = 'qwen4-hc-bf16-prefill-dot2-decode-v1'
CONTROL = 'STRATA_Q4_HC_DOT2'
LEGACY_HPA_CONTROL = 'STRATA_Q4_HC_HPA_WEIGHTS'
ENVIRONMENT_DELTA = {CONTROL: '2'}
BANK_STARTUP_PREFIX = 'QWEN4_HC_'
ELEMENTS = {'down': 8192 * 256, 'up': 256 * 8192, 'inject': 8192 * 4}


def config_transition(base, candidate, policy, declared):
    need(isinstance(declared, dict) and set(declared) == {'kind', 'environment_delta'} and
         declared.get('kind') == PROFILE and declared.get('environment_delta') == ENVIRONMENT_DELTA,
         'Explicit mixed HC numerical target required')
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
             for key in ('reference', 'candidate')), 'HC mixed profiles must both be DFlash8')
    return config_transition(configs['reference'], configs['candidate'], plan['policy'], plan['numerical_transition'])


# These shared decisions retain exact state equality within the new target and
# fixed-input work validation across old/new targets. They do not compare old
# BF16 state as a mandatory numerical or quality ceiling.
execution_profile_key = N.execution_profile_key
compare_work = N.compare_work


def bank_startup_complete(log):
    # Owners can finish in any order; a single footer is not a full-model gate.
    return all(sum(line.startswith(prefix) for line in log.splitlines()) >= 4
               for prefix in ('QWEN4_HC_DOT2_BANKS_COMPLETE ',
                              'QWEN4_HC_MIXED_BF16_BANKS_COMPLETE '))


def bank_witness(log, control):
    need(control == '2', 'HC DOT2 witness requires its exact control')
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
              sum(row['verified_bytes'] for row in actual), sum(row['rounded_words'] for row in actual),
              1, sum(row['verified_bytes'] for row in actual)),
             'HC owner footer does not cover its actual resident matrices')
        need(count == 60 and verified == 169082880, 'HC ten-layer owner extent differs')
        owners[dev] = {'matrices': count, 'words': words, 'verified_bytes': verified,
                       'rounded_words': changed}
    verified = sum(row['verified_bytes'] for row in rows.values())
    need(verified == 676331520 and set(owners) == set(range(4)), 'HC full-model coverage differs')
    primary_pattern = (r'^QWEN4_HC_MIXED_BF16_MATRIX dev=(\d+) name=blk\.(\d+)\.hc_(attn|ffn)_(down|up|inject)\.weight '
                       r'kind=(\d+) elements=(\d+) bytes=(\d+) verified_bytes=(\d+) payload_fnv=([0-9a-f]{16})$')
    primary_rows = {}
    matches = re.findall(primary_pattern, log, re.M)
    need(len(matches) == len(re.findall(r'^QWEN4_HC_MIXED_BF16_MATRIX ', log, re.M)) == 240,
         'Exactly 240 canonical BF16 primary readbacks required')
    for dev_s, layer_s, half, role, kind_s, elems_s, size_s, verified_s, payload in matches:
        dev, layer, kind, elems, size, readback = map(int, (dev_s, layer_s, kind_s, elems_s, size_s, verified_s))
        key = (layer, half, role)
        need(key in rows and key not in primary_rows and str(layer) == layer_s and
             dev == layer // 10 and kind == 1 and elems == ELEMENTS[role] and
             size == readback == elems * 2, 'Canonical BF16 owner, kind or full extent differs')
        primary_rows[key] = {'owner': dev, 'elements': elems, 'bytes': size,
                             'verified_bytes': readback, 'payload_fnv': payload}
    primary_footer = (r'^QWEN4_HC_MIXED_BF16_BANKS_COMPLETE math=(\S+) dev=(\d+) matrices=(\d+) '
                      r'verified_bytes=(\d+) full_byte_readback=(\d+)$')
    completions = re.findall(primary_footer, log, re.M)
    need(len(completions) == len(re.findall(r'^QWEN4_HC_MIXED_BF16_BANKS_COMPLETE ', log, re.M)) == 4,
         'Four canonical BF16 owner completions required')
    primary_owners = {}
    for math, dev_s, count_s, verified_s, full_s in completions:
        dev, count, readback, full = map(int, (dev_s, count_s, verified_s, full_s))
        actual = [r for r in primary_rows.values() if r['owner'] == dev]
        need(math == PROFILE and dev in range(4) and dev not in primary_owners and
             (count, readback, full) == (60, 169082880, 1) and
             len(actual) == count and sum(r['verified_bytes'] for r in actual) == readback,
             'Canonical BF16 owner completion differs')
        primary_owners[dev] = {'matrices': count, 'verified_bytes': readback}
    need(set(primary_rows) == set(rows) and set(primary_owners) == set(owners),
         'Primary and decode banks must cover the same owners and matrices')
    primary = {'matrix_count': 240, 'verified_bytes': verified, 'full_byte_readback': True,
               'owners': primary_owners,
               'matrices': {f'{layer}/{half}/{role}': value for (layer, half, role), value in primary_rows.items()}}
    return {'math_identity': PROFILE, 'runtime_weight_kind': 1, 'decode_sidecar_kind': 6, 'matrix_count': 240,
            'hc_halves': 80, 'owners': owners, 'verified_bytes': verified,
            'full_byte_readback': True, 'extra_vram_bytes': verified, 'primary_bf16': primary,
            'matrices': {f'{layer}/{half}/{role}': value for (layer, half, role), value in rows.items()},
            'scope': 'Separate canonical BF16 primary and converted FP16 decode bank readbacks; own consumer-mode arithmetic, not old-target state equality.'}
