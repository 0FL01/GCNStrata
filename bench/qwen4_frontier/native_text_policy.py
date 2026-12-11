"""Explicit production-cache text qualification contracts.

This stdlib-only module is also copied into the owned HTTP probe. It validates
declared arithmetic, actual serving policy and evidence; it never supplies a
quality verdict from another arithmetic profile or changes an environment.
"""
import copy
import hashlib
import json
import math
import re

SCHEMA = 'qwen4.native-text-warm-transition.v1'
ORIGINAL = 'qwen4-original-native-v1'
PHASE = 'qwen4-expert-affine-w4a4-g16-decode-g32-prefill-v3'
COEFF16 = 'qwen4-expert-affine-w4a4-phase-coeff16-rne-v1'
FRONT32 = 'qwen4-expert-phase-front32-iq4xs-affine16-v1'
COMBINED = 'qwen4-expert-phase-front32-coeff16-rne-v1'
QSA_OUTPUT = 'qwen4-phase-dense-qsa-output-w4a8-w4f16-v1'
GDN_QKV = 'qwen4-phase-dense-gdn-qkv-w4a8-w4f16-v1'
PROFILES = {
    ORIGINAL: {'controls': {}, 'implementation': None, 'packed_experts': 0, 'extra_bytes': 0},
    PHASE: {'controls': {'STRATA_Q4_W4A4': 'g16-g32pp'}, 'implementation': 'w4a4-phase',
            'packed_experts': 6144, 'extra_bytes': 2818572288},
    COEFF16: {'controls': {'STRATA_Q4_W4A4': 'g16-g32pp-coeff16'}, 'implementation': 'w4a4-phase-coeff16',
              'packed_experts': 6144, 'extra_bytes': 402653184},
    FRONT32: {'controls': {'STRATA_Q4_W4A4': 'g16-g32pp-front32'}, 'implementation': 'w4a4-phase-front32',
              'packed_experts': 8192, 'extra_bytes': 3892314112},
    COMBINED: {'controls': {'STRATA_Q4_W4A4': 'g16-g32pp-front32-coeff16'},
               'implementation': 'w4a4-phase-front32-coeff16', 'packed_experts': 8192, 'extra_bytes': 671088640},
    QSA_OUTPUT: {'controls': {'STRATA_Q4_W4A4': 'g16-g32pp', 'STRATA_Q4_DENSE_W4': 'qsa-output'},
                 'implementation': 'phase-dense-qsa-output', 'packed_experts': 6144, 'extra_bytes': 2818572288},
    GDN_QKV: {'controls': {'STRATA_Q4_W4A4': 'g16-g32pp', 'STRATA_Q4_DENSE_W4': 'gdn-qkv'},
              'implementation': 'phase-dense-gdn-qkv', 'packed_experts': 6144, 'extra_bytes': 2818572288},
}
ARITHMETIC_KEYS = {'STRATA_Q4_W4A4', 'STRATA_Q4_AFFINE_GU', 'STRATA_Q4_DENSE_W4', 'STRATA_Q4_ROUTER_F32',
                   'STRATA_Q4_NATIVE_COMPOSITION', 'STRATA_Q4_HC_DOT2'}
CACHE_POLICY = {'--prompt-cache': 6, '--prompt-cache-every': 16384, '--conversation-cache-mib': 0,
                'native_prompt_cache_root_default': 2048, 'parking_enabled': False}
NATIVE_OPTIONS = {'--prompt-cache': '6', '--prompt-cache-every': '16384', '--conversation-cache-mib': '0',
                  '--pipeline-windows': '0', '--max-context': '350000', '--prefill': '4096', '--kv': 'int8',
                  '--spec': '8', '--adapt-every': '0', '--prefill-pipe': '512'}
NO_OBSERVER = re.compile('PROFILE|TIMING|TRACE|DUMP|CAPTURE|REPORT|DIRECT_LOG|STATE_HASH|SNAPSHOT_VERIFY|MEMORY_DEBUG|DEBUG')
OBSERVER_ENV = {'ROCP_TOOL_ATTACH', 'ROCPROFILER_TOOL_LIBRARIES', 'HIP_TRACE_API', 'AMD_LOG_LEVEL',
                'ROCBLAS_LAYER', 'TENSILE_DB', 'HIP_LAUNCH_BLOCKING', 'AMD_SERIALIZE_KERNEL', 'AMD_SERIALIZE_COPY'}
PRECISION = 'STRATA_DFLASH2_QWEN_PROFILE'
REPLAY_EXACT = ('fresh_tokens', 'reused_tokens', 'output_tokens', 'engine_generated')
TASKS = ('stream-usage', 'admission', 'cache-audit', 'retry-debug')


def need(ok, why):
    if not ok:
        raise RuntimeError(why)


def encoded(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n').encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def identity(value):
    fields = {'source_commit': 40, 'elf_sha256': 64, 'config_sha256': 64}
    need(isinstance(value, dict) and set(value) == set(fields) and
         all(isinstance(value[k], str) and re.fullmatch('[0-9a-f]{' + str(n) + '}', value[k]) for k, n in fields.items()),
         'Full actual source, ELF and config identity required')
    return value


def profile(env, declared):
    need(declared in PROFILES, 'Undeclared native arithmetic profile')
    spec = PROFILES[declared]
    need({k: v for k, v in env.items() if k in ARITHMETIC_KEYS} == spec['controls'] and
         env.get('STRATA_Q4_HC_HPA_WEIGHTS') == '1', 'Actual arithmetic controls differ from the declared own target')
    return spec


def option(argv, key, default=None):
    need(isinstance(argv, list) and all(isinstance(x, str) for x in argv) and argv.count(key) <= 1,
         'Invalid or duplicate native option: ' + key)
    if key not in argv:
        return default
    at = argv.index(key)
    need(at + 1 < len(argv), 'Missing native option value: ' + key)
    return argv[at + 1]


def clean_environment(env):
    """Validate without deleting even the arithmetic precision selector."""
    need(isinstance(env, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()),
         'String-valued explicit runtime environment required')
    need(env.get(PRECISION) == 'mixed' and isinstance(env.get('STRATA_DFLASH2'), str) and
         env['STRATA_DFLASH2'].startswith('/'), 'Production DFlash2 mixed precision and artifact required')
    bad = [k for k in env if k in OBSERVER_ENV or k.startswith('STRATA_') and NO_OBSERVER.search(k) and k != PRECISION]
    need(not bad and not {'STRATA_DFLASH2_RECORD', 'STRATA_DFLASH2_REPLAY', 'STRATA_SPEC_DEPTH'} & env.keys(),
         'Clean qualification cannot contain an observer or proposal replay')
    need(env.get('ROCR_VISIBLE_DEVICES', '0,1,2,3') == '0,1,2,3', 'Actual four-owner visibility differs')
    return dict(env)


def serving_config(config, declared):
    need(config.get('cache_profile') == 'production' and config.get('env_to_user') is not True,
         'Explicit production cache profile with reproducible rendering required')
    argv, env = config['args'], config['env']
    for key, expected in NATIVE_OPTIONS.items():
        actual = option(argv, key)
        need(actual is not None and (float(actual) == 512 if key == '--prefill-pipe' else actual == expected),
             'Actual production native option differs: ' + key)
    need(option(argv, '--prompt-cache-root', '2048') == '2048' and '--mtp' not in argv,
         'Exact checkpoint root and single DFlash drafter required')
    clean_environment(env)
    profile(env, declared)
    need(env.get('STRATA_VERIFY_ALL_RESIDENT') == env.get('STRATA_VERIFY_NO_PCIE_STAGING') == '1',
         'Complete resident own target required')
    return list(argv), dict(env, ROCR_VISIBLE_DEVICES='0,1,2,3')


def declaration(value):
    need(isinstance(value, dict) and set(value) == {'schema', 'reference', 'candidate', 'cache_policy', 'environment_edits'} and
         value['schema'] == SCHEMA and value['cache_policy'] == CACHE_POLICY,
         'Exact warm native text declaration required')
    for role in ('reference', 'candidate'):
        row = value[role]
        need(set(row) == {'identity', 'math_profile'} and row['math_profile'] in PROFILES,
             'Explicit reference/candidate arithmetic and identity required')
        identity(row['identity'])
    need(value['candidate']['math_profile'] != ORIGINAL or value['candidate'] == value['reference'],
         'Original arithmetic may only be the exact selected reference')
    old = PROFILES[value['reference']['math_profile']]['controls']
    new = PROFILES[value['candidate']['math_profile']]['controls']
    expected = {'set': {k: v for k, v in new.items() if old.get(k) != v},
                'remove': sorted(set(old) - set(new))}
    need(value['environment_edits'] == expected, 'Arithmetic changes must be declared exactly, including removed controls')
    return value


def transition(base, candidate, value):
    declaration(value)
    serving_config(base, value['reference']['math_profile'])
    serving_config(candidate, value['candidate']['math_profile'])
    expected = copy.deepcopy(base)
    for key in value['environment_edits']['remove']:
        expected['env'].pop(key)
    expected['env'].update(value['environment_edits']['set'])
    need(candidate == expected, 'Warm qualification changed more than its explicit arithmetic controls')
    return value


def runtime(argv, env, reference_argv, reference_env, value, role):
    declaration(value)
    need(role in ('reference', 'candidate'), 'Explicit live probe role required')
    need(argv == reference_argv, 'Native arguments changed across the warm arithmetic comparison')
    for key, wanted in NATIVE_OPTIONS.items():
        actual = option(argv, key)
        need(actual is not None and (float(actual) == 512 if key == '--prefill-pipe' else actual == wanted),
             'Installed native cache/runtime policy differs: ' + key)
    need(option(argv, '--prompt-cache-root', '2048') == '2048', 'Installed checkpoint root differs')
    clean_environment(env)
    profile(reference_env, value['reference']['math_profile'])
    profile(env, value[role]['math_profile'])
    expected = dict(reference_env)
    if role == 'candidate':
        for key in value['environment_edits']['remove']:
            expected.pop(key)
        expected.update(value['environment_edits']['set'])
    need(env == expected, 'Installed environment differs beyond the declared arithmetic')
    return dict(reference_env)


def bank_summary(banks, declared):
    spec = PROFILES.get(declared)
    need(spec is not None, 'Undeclared bank profile')
    if declared == ORIGINAL:
        need(banks is None, 'Original reference acquired a transformed bank')
        return
    if declared == QSA_OUTPUT:
        need(banks.get('math_identity') == declared and set(banks) == {'math_identity', 'experts', 'dense'},
             'Complete own QSA bank identity required')
        bank_summary(banks['experts'], PHASE)
        need(banks['dense'].get('resident_dense_banks') == 10 and banks['dense'].get('full_byte_readback') is True,
             'All ten own QSA output banks required')
        return
    if declared == GDN_QKV:
        need(isinstance(banks, dict) and banks.get('math_identity') == declared and
             set(banks) == {'math_identity', 'experts', 'dense'}, 'Complete own GDN QKV bank identity required')
        bank_summary(banks['experts'], PHASE)
        dense = banks['dense']
        expected = {f'blk.{layer}.attn_qkv.weight' for layer in range(40) if layer % 4 != 3}
        need(dense.get('math_identity') == declared and dense.get('resident_dense_banks') == 30 and
             dense.get('layout_identity') == 'qwen4-dense-sym-w4-per32-f32scale-s16sum-v1' and
             set(dense.get('banks', {})) == expected and len(dense.get('layers', {})) == 30 and
             len(dense.get('owners', {})) == 4 and dense.get('extra_bytes') == dense.get('verified_bytes') == 346030080 and
             dense.get('full_byte_readback') is True and dense.get('finite_prompt_weights') is True and
             dense.get('original_dense_weights_retained') is True,
             'All thirty own GDN QKV banks and full finite payload readback required')
        return
    need(isinstance(banks, dict) and banks.get('math_identity') == declared and
         banks.get('resident_experts') == 10240 and banks.get('packed_experts') == spec['packed_experts'] and
         banks.get('extra_bytes') == spec['extra_bytes'] and banks.get('full_byte_readback') is True and
         len(banks.get('layers', {})) == 40,
         'Own full40 resident-bank inventory is incomplete or from another profile')


def state_gate(gate, candidate, reference=False):
    identity(candidate['identity'])
    need(gate.get('status') == 'WARM_OWN_TARGET_STATE_AND_ROLLBACK_PASS' and
         gate.get('production_selected') is False and gate.get('fresh_process_reset_replay_equal') is True and
         gate['identity']['plan']['schema'] in (('qwen4.warm-cache-native-state.v1', 'qwen4.warm-cache-native-state.v2')
                                               if reference else ('qwen4.warm-cache-native-state.v2',)) and
         gate['identity']['plan']['cache_policy'] == CACHE_POLICY,
         'Actual production-policy own state and rollback evidence required')
    p = gate['identity']['plan']['profile']
    need(p['source_commit'] == candidate['identity']['source_commit'] and
         p['binary']['sha256'] == candidate['identity']['elf_sha256'] and
         p['warm_config']['sha256'] == candidate['identity']['config_sha256'] and
         (p['numerical_profile'] == candidate['math_profile'] or reference and
          (p['numerical_profile'], candidate['math_profile']) in (('e12', ORIGINAL), ('qsa-output', QSA_OUTPUT))),
         'Native state proof belongs to another own target')
    need([arm['arm'] for arm in gate['arms']] == ['t1', 'dflash', 'fresh-replay', 'forced-reject'],
         'All four fresh own-target state arms required')
    for arm in gate['arms']:
        bank_summary(arm['checks'].get('numerical_resident_banks'), candidate['math_profile'])


def capacity_gate(gate, candidate, reference=False):
    identity(candidate['identity'])
    p = gate.get('warm_profile', {})
    need(gate.get('status') == 'WARM_FILLED_CAPACITY_OWN_REPLAY_PASS' and gate.get('own_replay_equal') is True and
         gate.get('cache_policy') == CACHE_POLICY and gate.get('production_selected') is False and
         p.get('source_commit') == candidate['identity']['source_commit'] and
         p.get('binary', {}).get('sha256') == candidate['identity']['elf_sha256'] and
         p.get('warm_config', {}).get('sha256') == candidate['identity']['config_sha256'] and
         (p.get('numerical_profile') == candidate['math_profile'] or reference and
          (p.get('numerical_profile'), candidate['math_profile']) in (('e12', ORIGINAL), ('qsa-output', QSA_OUTPUT))),
         'Actual own production-cache capacity proof required')
    need([arm['arm'] for arm in gate['arms']] == ['first', 'fresh-replay'], 'Filled capacity requires a real process reset')
    for arm in gate['arms']:
        need(arm.get('native_zero_exit') is True and arm.get('no_expert_streaming') is True and
             arm.get('no_host_parking') is True and len(arm['rows']) == 2, 'Actual resident capacity closure incomplete')
        cold, warm = arm['rows']
        need((cold['prompt'], cold['read_n'], cold['reused'], cold['generated']) == (349000, 349000, 0, 16) and
             (warm['prompt'], warm['read_n'], warm['reused'], warm['generated']) == (349016, 1, 349015, 16),
             'Actual filled continuation counts differ')
        bank_summary(arm.get('numerical_banks'), candidate['math_profile'])


def task_contract(run, expected, actual_identity):
    identity(actual_identity)
    need(run.get('kind') == 'agentops-live' and run.get('identity') == actual_identity and
         run.get('status') == 'PASS' and set(run.get('tasks', {})) == set(expected['tasks']) == set(TASKS) and
         len(run.get('results', [])) == 4, 'Fresh exact own four-task result required')
    for key in ('tasks', 'limits', 'sampling', 'image_sha256', 'implementation_sha256', 'runtime_policy', 'model'):
        need(run.get(key) == expected[key], 'Official task/transport contract changed: ' + key)
    for task in run['results']:
        need(task['status'] == 'success' and task['task_id'] in expected['tasks'] and
             task['task_sha256'] == expected['tasks'][task['task_id']] and
             task['totals']['counts_complete'] is True and not task['incomplete_request'] and
             isinstance(task['ttcr_s'], (int, float)) and math.isfinite(task['ttcr_s']) and task['ttcr_s'] > 0,
             'Actual complete independently accepted task evidence required')
    need({task['task_id'] for task in run['results']} == set(expected['tasks']), 'Duplicate or missing unchanged task')


def warm_counts(turns):
    need(turns, 'Actual HTTP/native turn accounting is missing')
    warm = []
    for row in turns:
        need(row.get('counts_complete') is True and
             all(type(row.get(key)) is int and row[key] >= 0 for key in REPLAY_EXACT) and
             row.get('cached_tokens') == row['reused_tokens'] and
             row.get('prompt_tokens') == row['fresh_tokens'] + row['reused_tokens'],
             'Actual HTTP cached_tokens and native read/reuse counters do not reconcile')
        if row['reused_tokens']:
            warm.append(row)
    need(warm, 'No actual warm continuation was observed')
    return {'requests': len(turns), 'warm_requests': len(warm), 'cold_requests': len(turns) - len(warm),
            'fresh_tokens': sum(r['fresh_tokens'] for r in turns), 'reused_tokens': sum(r['reused_tokens'] for r in turns)}


def reusable_reference(record, selected_identity, contract):
    identity(selected_identity)
    need(record.get('identity') == selected_identity and record.get('contract') == contract and
         record.get('status') == 'PASS_NATIVE_TEXT_WARM_QUALIFICATION' and
         record.get('task_passes') == 8 and record.get('own_replay_equal') is True and
         record.get('warm_counts', {}).get('warm_requests', 0) > 0,
         'Fresh matched reference required: selected identity or harness/render/transport/cache contract differs')
    return record
