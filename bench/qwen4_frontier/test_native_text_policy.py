"""CPU admission tests for direct production-policy own text qualification."""
import copy
import importlib.util
from pathlib import Path
import unittest

import agentops_http_candidate as C
import agentops_numerical_policy as N
import native_text_policy as P


def config(profile=P.ORIGINAL):
    env = {'STRATA_DFLASH2': '/models/immutable-dflash.gguf', 'STRATA_DFLASH2_QWEN_PROFILE': 'mixed',
           'STRATA_Q4_HC_HPA_WEIGHTS': '1', 'STRATA_VERIFY_ALL_RESIDENT': '1', 'STRATA_VERIFY_NO_PCIE_STAGING': '1'}
    env.update(P.PROFILES[profile]['controls'])
    return {'exe': '/qualified-strata', 'log': '/dev/stderr', 'cache_profile': 'production',
            'args': [v for k, value in P.NATIVE_OPTIONS.items() for v in (k, value)], 'env': env,
            'tokenizer': '/models/tokenizer', 'temperature': 0}


def ident(n):
    return {'source_commit': str(n) * 40, 'elf_sha256': str(n) * 64, 'config_sha256': str(n + 1) * 64}


def declaration(base=P.ORIGINAL, target=P.COMBINED):
    old, new = P.PROFILES[base]['controls'], P.PROFILES[target]['controls']
    return {'schema': P.SCHEMA, 'reference': {'identity': ident(1), 'math_profile': base},
            'candidate': {'identity': ident(3), 'math_profile': target}, 'cache_policy': dict(P.CACHE_POLICY),
            'environment_edits': {'set': {k: v for k, v in new.items() if old.get(k) != v},
                                  'remove': sorted(set(old) - set(new))}}


class WarmTextContract(unittest.TestCase):
    def test_arithmetic_transition_can_remove_selected_qsa_sidecar(self):
        before, after = config(P.QSA_OUTPUT), config(P.COMBINED)
        old, new = copy.deepcopy(before), copy.deepcopy(after)
        P.transition(before, after, declaration(P.QSA_OUTPUT))
        self.assertEqual((before, after), (old, new))
        C.config_delta(before, after, {}, policy={'kind': 'explicit-pinned-dflash'}, warm_text=declaration(P.QSA_OUTPUT))
        for mutate in (lambda d: d['env'].update(STRATA_Q4_DENSE_W4='qsa-output'),
                       lambda d: d.update(temperature=.2), lambda d: d['env'].update(STRATA_Q4_ROUTER_F32='1')):
            bad = copy.deepcopy(after); mutate(bad)
            with self.assertRaises(RuntimeError): P.transition(before, bad, declaration(P.QSA_OUTPUT))

    def test_unknown_and_misdeclared_profiles_are_rejected(self):
        value = declaration(); value['candidate']['math_profile'] = 'unqualified-composition'
        with self.assertRaises(RuntimeError): P.declaration(value)
        with self.assertRaises(RuntimeError): P.serving_config(config(P.FRONT32), P.COMBINED)
        value = declaration(P.QSA_OUTPUT); value['environment_edits']['remove'] = []
        with self.assertRaises(RuntimeError): P.declaration(value)

    def test_positive_cache_and_actual_period_are_required(self):
        for flag, val in (('--prompt-cache', '0'), ('--prompt-cache-every', '0'),
                          ('--conversation-cache-mib', '2048'), ('--max-context', '32768')):
            bad = config(P.COMBINED); bad['args'][bad['args'].index(flag) + 1] = val
            with self.subTest(flag=flag), self.assertRaises(RuntimeError): P.serving_config(bad, P.COMBINED)
        bad = config(P.COMBINED); bad['args'] += ['--prompt-cache', '6']
        with self.assertRaises(RuntimeError): P.serving_config(bad, P.COMBINED)
        bad = config(P.COMBINED); bad['cache_profile'] = 'cold-benchmark'
        with self.assertRaises(RuntimeError): P.serving_config(bad, P.COMBINED)

    def test_precision_selector_is_kept_but_observers_are_refused(self):
        env = config(P.COMBINED)['env']; expected = dict(env)
        self.assertEqual(P.clean_environment(env), expected)
        self.assertEqual(env, expected)
        for key in ('STRATA_Q4_PHASE_TRACE', 'STRATA_STATE_HASH', 'STRATA_DFLASH2_RECORD',
                    'STRATA_DFLASH2_REPLAY', 'STRATA_SPEC_DEPTH', 'STRATA_OTHER_PROFILE'):
            with self.subTest(key=key), self.assertRaises(RuntimeError): P.clean_environment(dict(env, **{key: '0'}))
        with self.assertRaises(RuntimeError): P.clean_environment(dict(env, STRATA_DFLASH2_QWEN_PROFILE='debug'))

    def test_live_runtime_checks_effective_environment_and_argv(self):
        before, after = config(P.QSA_OUTPUT), config(P.COMBINED)
        env = dict(after['env'], ROCR_VISIBLE_DEVICES='0,1,2,3')
        ref = dict(before['env'], ROCR_VISIBLE_DEVICES='0,1,2,3')
        self.assertEqual(P.runtime(after['args'], env, before['args'], ref, declaration(P.QSA_OUTPUT), 'candidate'), ref)
        with self.assertRaises(RuntimeError): P.runtime(after['args'], dict(env, STRATA_TILE='2'), before['args'], ref, declaration(P.QSA_OUTPUT), 'candidate')
        bad = after['args'] + ['--prompt-cache-root', '0']
        with self.assertRaises(RuntimeError): P.runtime(bad, env, bad, ref, declaration(P.QSA_OUTPUT), 'candidate')

    def test_registry_matches_actual_native_bank_dispatch(self):
        for name, spec in P.PROFILES.items():
            if name == P.ORIGINAL: continue
            self.assertEqual(N.resolved_implementation(config(name)['env']), spec['implementation'])
            if name not in (P.QSA_OUTPUT, P.GDN_QKV):
                self.assertEqual(N.W4A4_BANK_INVENTORIES[name], (spec['packed_experts'], spec['extra_bytes']))

    def test_gdn_qkv_is_one_explicit_family_on_plain_phase(self):
        before, after = config(P.PHASE), config(P.GDN_QKV)
        P.transition(before, after, declaration(P.PHASE, P.GDN_QKV))
        self.assertEqual(N.resolved_implementation(after['env']), N.GDN_QKV_IMPL)
        for change in ({'STRATA_Q4_W4A4': 'g16-g32pp-front32-coeff16'},
                       {'STRATA_Q4_W4A4': 'g16-g32pp-coeff16'}, {'STRATA_Q4_W4A4': 'g16-g32pp-front32'},
                       {'STRATA_Q4_HC_DOT2': '2'}, {'STRATA_Q4_ROUTER_F32': '1'},
                       {'STRATA_Q4_NATIVE_COMPOSITION': '1'}, {'STRATA_Q4_HC_HPA_WEIGHTS': '0'}):
            bad = copy.deepcopy(after); bad['env'].update(change)
            with self.subTest(change=change), self.assertRaises(RuntimeError): P.serving_config(bad, P.GDN_QKV)
            with self.subTest(change=change), self.assertRaises(RuntimeError): N.resolved_implementation(bad['env'])

    def test_gdn_qkv_full_bank_readback_and_consumer_census(self):
        lines = [f'DENSE_W4_PROFILE math={P.GDN_QKV} layout={N.DENSE_LAYOUT} layers=30 banks=30 '
                 'payload_bytes=346030080 originals_retained=1 prefill=fp16-expansion-each-call decode=w4a8-direct-f32']
        for layer in N.GDN_QKV_LAYERS:
            lines.append(f'DENSE_W4_BANK dev={layer//10} layer={layer} name=blk.{layer}.attn_qkv.weight '
                         'K=2048 M=8192 source_bytes=17825792 packed_bytes=11534336 verified_bytes=11534336 '
                         'full_payload_fnv=0123456789abcdef')
        for owner in range(4):
            count = 8-owner%2; payload = count*11534336
            lines.append(f'DENSE_W4_OWNER_COMPLETE math={P.GDN_QKV} layout={N.DENSE_LAYOUT} dev={owner} '
                         f'first={owner*10} last={owner*10+10} banks={count} payload_bytes={payload} verified_bytes={payload} '
                         'full_byte_readback=1 fp16_finite=1 originals_retained=1')
        log = '\n'.join(lines)+'\n'
        dense = N.dense_bank_witness(log, gdn_qkv=True)
        experts = {'math_identity': P.PHASE, 'resident_experts': 10240, 'packed_experts': 6144,
                   'extra_bytes': 2818572288, 'full_byte_readback': True, 'layers': {str(i): {} for i in range(40)}}
        banks = {'math_identity': P.GDN_QKV, 'experts': experts, 'dense': dense}
        P.bank_summary(banks, P.GDN_QKV)
        for bad in ('\n'.join(lines[1:]), log+lines[1]+'\n', log.replace('blk.0.attn_qkv', 'blk.0.attn_gate'),
                    log.replace('packed_bytes=11534336', 'packed_bytes=11534335', 1),
                    log.replace('dev=0 layer=0', 'dev=1 layer=0'), log.replace('fp16_finite=1', 'fp16_finite=0')):
            with self.assertRaises(RuntimeError): N.dense_bank_witness(bad, gdn_qkv=True)
        for key, value in (('math_identity', P.QSA_OUTPUT), ('layout_identity', 'other-layout'),
                           ('extra_bytes', 57671680), ('resident_dense_banks', 29),
                           ('finite_prompt_weights', False), ('banks', {})):
            bad = copy.deepcopy(banks); bad['dense'][key] = value
            with self.subTest(key=key), self.assertRaises(RuntimeError): P.bank_summary(bad, P.GDN_QKV)
        consumers = [f'DENSE_W4_GDN_QKV path={path} layer={layer}'
                     for path in ('prefill', 'verifier-record') for layer in N.GDN_QKV_LAYERS]
        witness = N.runtime_witness('\n'.join(consumers), N.GDN_QKV_IMPL)
        self.assertEqual(witness['required_layers'], list(N.GDN_QKV_LAYERS))
        for bad in (consumers[1:], consumers+[consumers[0]], consumers+['DENSE_W4_GDN_QKV path=scalar layer=3'],
                    consumers+['DENSE_W4_QSA_OUTPUT path=verifier-record layer=3']):
            with self.assertRaises(RuntimeError): N.runtime_witness('\n'.join(bad), N.GDN_QKV_IMPL)

    def bank(self):
        return {'math_identity': P.COMBINED, 'resident_experts': 10240, 'packed_experts': 8192,
                'extra_bytes': 671088640, 'full_byte_readback': True, 'layers': {str(i): {} for i in range(40)}}

    def test_partial_banks_and_another_numerical_profile_cannot_pass(self):
        P.bank_summary(self.bank(), P.COMBINED)
        for key, value in (('packed_experts', 6144), ('math_identity', P.FRONT32), ('extra_bytes', 3892314112),
                           ('full_byte_readback', False), ('layers', {'0': {}})):
            bad = self.bank(); bad[key] = value
            with self.subTest(key=key), self.assertRaises(RuntimeError): P.bank_summary(bad, P.COMBINED)

    def test_current_warm_driver_reaches_combined_bank_gate(self):
        path = Path(__file__).resolve().parents[1] / 'qwen4_decode/warm_cache_state.py'
        spec = importlib.util.spec_from_file_location('direct_state_under_test', path)
        W = importlib.util.module_from_spec(spec); spec.loader.exec_module(W)
        policy = Path(P.__file__).resolve()
        plan = {'schema': W.DIRECT_SCHEMA, 'profile': {'numerical_profile': P.COMBINED},
                'support_files': {str(policy): W.sha(policy)}}
        from types import SimpleNamespace
        self.assertEqual(W.numerical_implementation(SimpleNamespace(numerical_policy=N), plan, config(P.COMBINED)['env']),
                         'w4a4-phase-front32-coeff16')
        self.assertIsNone(W.runtime_witness(SimpleNamespace(numerical_policy=N), '', 'w4a4-phase-front32-coeff16'))
        plan['profile']['numerical_profile'] = P.GDN_QKV
        self.assertEqual(W.numerical_implementation(SimpleNamespace(numerical_policy=N), plan, config(P.GDN_QKV)['env']),
                         N.GDN_QKV_IMPL)
        with self.assertRaises(RuntimeError): W.runtime_witness(SimpleNamespace(numerical_policy=N), '', N.GDN_QKV_IMPL)

    def test_state_gate_cannot_borrow_other_profile_or_omit_an_arm(self):
        target = declaration()['candidate']
        p = {'source_commit': target['identity']['source_commit'], 'binary': {'sha256': target['identity']['elf_sha256']},
             'warm_config': {'sha256': target['identity']['config_sha256']}, 'numerical_profile': P.COMBINED}
        gate = {'status': 'WARM_OWN_TARGET_STATE_AND_ROLLBACK_PASS', 'production_selected': False,
                'fresh_process_reset_replay_equal': True, 'identity': {'plan': {'schema': 'qwen4.warm-cache-native-state.v2',
                  'cache_policy': P.CACHE_POLICY, 'profile': p}},
                'arms': [{'arm': a, 'checks': {'numerical_resident_banks': self.bank()}}
                         for a in ('t1', 'dflash', 'fresh-replay', 'forced-reject')]}
        P.state_gate(gate, target)
        changed = copy.deepcopy(gate); changed['arms'].pop()
        with self.assertRaises(RuntimeError): P.state_gate(changed, target)
        changed = copy.deepcopy(gate); changed['identity']['plan']['profile']['source_commit'] = 'f' * 40
        with self.assertRaises(RuntimeError): P.state_gate(changed, target)

    def test_missing_or_inconsistent_actual_warm_counters_rejected(self):
        row = {'counts_complete': True, 'fresh_tokens': 17, 'reused_tokens': 40000, 'output_tokens': 32,
               'engine_generated': 32, 'cached_tokens': 40000, 'prompt_tokens': 40017}
        self.assertEqual(P.warm_counts([row])['warm_requests'], 1)
        for key, value in (('cached_tokens', None), ('cached_tokens', 0), ('prompt_tokens', 17),
                           ('counts_complete', False), ('reused_tokens', -1)):
            bad = dict(row, **{key: value})
            with self.subTest(key=key, value=value), self.assertRaises(RuntimeError): P.warm_counts([bad])
        with self.assertRaises(RuntimeError): P.warm_counts([])

    def test_task_and_selected_identity_changes_require_fresh_quality(self):
        contract = {'tasks': dict(zip(P.TASKS, ['a', 'b', 'c', 'd'])), 'limits': {'turns': 12}, 'sampling': {'seed': 1234},
                    'image_sha256': 'sandbox', 'implementation_sha256': 'official', 'runtime_policy': {'spec': 8}, 'model': 'model'}
        run = dict(contract, kind='agentops-live', status='PASS', identity=ident(3),
             results=[{'task_id': name, 'task_sha256': task, 'status': 'success', 'totals': {'counts_complete': True},
                       'incomplete_request': False, 'ttcr_s': 1} for name, task in contract['tasks'].items()])
        P.task_contract(run, contract, ident(3))
        changed = copy.deepcopy(run); changed['tasks'][P.TASKS[0]] = 'weakened'
        with self.assertRaises(RuntimeError): P.task_contract(changed, contract, ident(3))
        with self.assertRaises(RuntimeError): P.task_contract(run, contract, ident(4))
        ref = {'identity': ident(1), 'contract': contract, 'status': 'PASS_NATIVE_TEXT_WARM_QUALIFICATION',
               'task_passes': 8, 'own_replay_equal': True, 'warm_counts': {'warm_requests': 8}}
        P.reusable_reference(ref, ident(1), contract)
        with self.assertRaises(RuntimeError): P.reusable_reference(ref, ident(3), contract)
        with self.assertRaises(RuntimeError): P.reusable_reference(ref, ident(1), dict(contract, model='changed'))


if __name__ == '__main__':
    unittest.main()
