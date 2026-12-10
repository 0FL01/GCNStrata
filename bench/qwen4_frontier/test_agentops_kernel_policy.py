import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agentops_kernel_policy as k
from test_agentops_spec_policy import PolicyTest


class KernelPolicyTest(unittest.TestCase):
    def configs(self):
        _, base, policy = PolicyTest().configs()
        candidate = copy.deepcopy(base)
        candidate['env'].update(k.DELTA)
        declared = {'kind': k.PROFILE, 'environment_delta': dict(k.DELTA)}
        return base, candidate, policy, declared

    def test_only_explicit_q8_delta(self):
        base, candidate, policy, declared = self.configs()
        self.assertEqual(k.config_transition(base, candidate, policy, declared), k.DELTA)
        for mutate in (lambda c: c['env'].update(STRATA_DFLASH2_T='8'),
                       lambda c: c['env'].update(STRATA_Q4_HC_DIRECT='1'),
                       lambda c: c['args'].extend(['--mtp', 'other']),
                       lambda c: c.update(model='other'),
                       lambda c: c['env'].pop('STRATA_Q4_Q8_POLICY')):
            changed = copy.deepcopy(candidate); mutate(changed)
            with self.assertRaises(RuntimeError):
                k.config_transition(base, changed, policy, declared)

    def test_selected_profile_and_declared_kind_are_not_relabelled(self):
        base, candidate, policy, declared = self.configs()
        for mutate in (lambda c: c['env'].update(STRATA_Q4_Q8_POLICY='0'),
                       lambda c: c['env'].update(STRATA_DFLASH2_RECORD='/tmp/proposals'),
                       lambda c: c['args'].__setitem__(c['args'].index('--spec') + 1, '4')):
            changed = copy.deepcopy(base); mutate(changed)
            with self.assertRaises(RuntimeError): k.config_transition(changed, candidate, policy, declared)
        with self.assertRaises(RuntimeError): k.config_transition(base, candidate, policy, {'kind': k.PROFILE})
        with self.assertRaises(RuntimeError): k.S.config_transition(base, candidate, policy)

    def test_runtime_requires_eight_to_eight_and_same_args(self):
        before = {'runtime_policy': {'spec': 8, 'context': 350000}, 'argv_sha256': 'a', 'environment_sha256': 'e'}
        after = {'runtime_policy': dict(before['runtime_policy']), 'argv_sha256': 'a',
                 'base_argv_sha256': 'a', 'base_environment_sha256': 'e'}
        k.runtime_transition(before, after)
        for key, value in (('argv_sha256', 'b'), ('base_environment_sha256', 'b'), ('runtime_policy', {'spec': 4})):
            changed = copy.deepcopy(after); changed[key] = value
            with self.assertRaises(RuntimeError): k.runtime_transition(before, changed)

    def test_state_reference_removes_drafter_without_mutating_clean_profile(self):
        base, _, _, _ = self.configs()
        observed = dict(base['env'], STRATA_TARGET_STATE_HASH='1')
        reference = k.state_reference_environment(observed)
        self.assertFalse(set(reference) & k.DFLASH_ENV)
        self.assertEqual(reference['STRATA_TARGET_STATE_HASH'], '1')
        self.assertEqual(reference['STRATA_HC_SPLIT'], '4')
        self.assertEqual(observed['STRATA_DFLASH2_T'], '0')

    def test_native_schema_cannot_cross_old_transition(self):
        base, candidate, policy, declared = self.configs()
        plan = {'schema': k.NATIVE_SCHEMA, 'policy': policy, 'kernel_transition': declared}
        profiles = {key: {'drafter': 'dflash2', 'spec': 8} for key in ('reference', 'candidate')}
        self.assertEqual(k.native_transition(plan, profiles, {'reference': base, 'candidate': candidate}), k.DELTA)
        profiles['reference']['drafter'] = 'mtp'
        with self.assertRaises(RuntimeError): k.native_transition(plan, profiles, {'reference': base, 'candidate': candidate})

    def test_forced_replay_bypasses_only_width_cost_without_mutating_candidate(self):
        env = {'STRATA_DFLASH2_COST_BY_WIDTH': '1', 'STRATA_DFLASH2_T': '0',
               'STRATA_DFLASH2': '/qualified-drafter', 'STRATA_Q4_Q8_POLICY': '1',
               'STRATA_TARGET_STATE_HASH': '1', 'STRATA_Q4_HC_DIRECT': '1'}
        original = dict(env)
        replay = k.forced_reject_environment(env)
        self.assertEqual(replay, {key: value for key, value in env.items()
                                  if key != 'STRATA_DFLASH2_COST_BY_WIDTH'})
        self.assertEqual(env, original)
        self.assertEqual(k.forced_reject_environment(replay), replay)
        self.assertIsNot(k.forced_reject_environment(replay), replay)


    def test_http_transition_keeps_installed_three_pack_aliases_once(self):
        import agentops_http_candidate as c
        from test_agentops_http_candidate import Fixtures
        _, _, policy, declared = self.configs()
        recipe=Fixtures.manifest(Path('/private/packet'))['recipe']
        recipe['candidate']={'speculative_policy':policy,'kernel_transition':declared}
        recipe['external_pins']=[];extra=''
        for item in k.S.artifact_closure(policy):
            source='/installed/dflash/'+Path(item['path']).name
            recipe['external_pins'].append({'path':source,'sha256':item['sha256']})
            extra+=c.bind_text(source,item['path'])
        original=Fixtures.compose().replace('    healthcheck:\n',extra+'    healthcheck:\n')
        text=c.compose_text(original,Path('/private/packet'),recipe,'f'*32)
        for item in k.S.artifact_closure(policy):
            self.assertEqual(text.count('        target: '+item['path']+'\n'),1)
        self.assertEqual(text.count('create_host_path: false'),7)
        for bad in (original.replace('create_host_path: false','create_host_path: true',1),
                    original.replace('read_only: true','read_only: false',1),
                    original.replace('    healthcheck:\n',extra+'    healthcheck:\n')):
            with self.assertRaises(RuntimeError):c.compose_text(bad,Path('/private/packet'),recipe,'f'*32)
        recipe['external_pins'][0]['sha256']='c'*64
        with self.assertRaises(RuntimeError):c.compose_text(original,Path('/private/packet'),recipe,'f'*32)

    def test_http_normalization_does_not_reintroduce_mtp(self):
        import agentops_http_container as p
        base,candidate,policy,declared=self.configs()
        expected=base['env']
        self.assertEqual(p.normalize_reference_environment(expected,{},expected,k.PROFILE),expected)
        self.assertEqual(p.normalize_reference_environment(candidate['env'],k.DELTA,expected,k.PROFILE),expected)
        with self.assertRaises(RuntimeError):
            p.normalize_reference_environment(candidate['env'],k.DELTA,expected,k.S.PROFILE)
        with self.assertRaises(RuntimeError):
            p.normalize_reference_environment(candidate['env'],dict(k.DELTA,STRATA_OTHER='1'),expected,k.PROFILE)


    def test_hc_ep_candidates_keep_selected_q8_and_exact_named_delta(self):
        base, _, policy, _ = self.configs()
        base['env'].update(k.DELTA)
        for kind in (k.HC_PROFILE, k.EP_PROFILE, k.EP_HC_PROFILE, k.WIDTH_COST_PROFILE, k.EP2_PROFILE, k.KQUANT_PROFILE, k.TP_PROFILE, k.TP_CACHE_PROFILE, k.RANK_OWNED_PROFILE):
            delta = k.TRANSITIONS[kind]
            declared = {'kind': kind, 'environment_delta': dict(delta)}
            candidate = copy.deepcopy(base); candidate['env'].update(delta)
            self.assertEqual(k.config_transition(base, candidate, policy, declared), delta)
            plan = {'schema': k.NATIVE_SCHEMA, 'policy': policy, 'kernel_transition': declared}
            profiles = {key: {'drafter': 'dflash2', 'spec': 8} for key in ('reference', 'candidate')}
            self.assertEqual(k.native_transition(plan, profiles, {'reference':base,'candidate':candidate}),delta)
            for mutate in (lambda c:c['env'].pop('STRATA_Q4_Q8_POLICY'),
                           lambda c:c['env'].update(STRATA_DFLASH2_T='8'),
                           lambda c:c['env'].update(STRATA_Q4_EP_WINDOW_REPORT='1'),
                           lambda c:c['args'].__setitem__(c['args'].index('--spec')+1,'4')):
                changed=copy.deepcopy(candidate);mutate(changed)
                with self.assertRaises(RuntimeError):k.config_transition(base,changed,policy,declared)
            unqualified=copy.deepcopy(base);unqualified['env'].pop('STRATA_Q4_Q8_POLICY')
            with self.assertRaises(RuntimeError):k.config_transition(unqualified,candidate,policy,declared)
            with self.assertRaises(RuntimeError):k.config_transition(candidate,candidate,policy,declared)
            for bad in (dict(declared,kind=k.PROFILE),
                        dict(declared,environment_delta=dict(delta,STRATA_OTHER='1')),
                        dict(declared,approved=True)):
                with self.assertRaises(RuntimeError):k.transition(bad)

    def test_new_http_profiles_cannot_hide_controls_or_drop_selected_controls(self):
        import agentops_http_container as p
        self.assertEqual(p.KERNEL_DELTAS,k.TRANSITIONS)
        for kind in (k.HC_PROFILE,k.EP_PROFILE,k.EP_HC_PROFILE,k.WIDTH_COST_PROFILE,k.EP2_PROFILE,k.KQUANT_PROFILE,k.TP_PROFILE,k.TP_CACHE_PROFILE,k.RANK_OWNED_PROFILE):
            delta=k.TRANSITIONS[kind]
            reference={'STRATA_Q4_Q8_POLICY':'1','STRATA_DFLASH2_T':'0'}
            candidate=dict(reference,**delta)
            self.assertEqual(p.normalize_reference_environment(reference,{},reference,kind),reference)
            self.assertEqual(p.normalize_reference_environment(candidate,delta,reference,kind),reference)
            for changed,declared in ((dict(candidate,STRATA_Q4_Q8_POLICY='0'),delta),
                                     (dict(candidate,**{next(iter(delta)):'0'}),delta),
                                     (candidate,dict(delta,STRATA_Q4_Q8_POLICY='1')),
                                     (candidate,k.DELTA)):
                with self.assertRaises(RuntimeError):p.normalize_reference_environment(changed,declared,reference,kind)

    def test_rank_ownership_rejects_other_state_and_peer_schedules(self):
        base, _, policy, _ = self.configs(); base['env'].update(k.DELTA)
        delta = k.TRANSITIONS[k.RANK_OWNED_PROFILE]
        declared = {'kind':k.RANK_OWNED_PROFILE, 'environment_delta':dict(delta)}
        candidate = copy.deepcopy(base); candidate['env'].update(delta)
        self.assertEqual(k.config_transition(base,candidate,policy,declared),delta)
        for key in ('STRATA_Q4_EP_WINDOW','STRATA_Q4_TP_SELECTIVE','STRATA_QWEN4_TREE',
                    'STRATA_ONE_TOKEN_COMMIT','STRATA_SPLIT_OVERLAP','STRATA_Q4_MOE_WORLDGRAPH'):
            before = copy.deepcopy(base); before['env'][key] = '1'
            after = copy.deepcopy(before); after['env'].update(delta)
            with self.assertRaises(RuntimeError): k.config_transition(before,after,policy,declared)
        for value in ('0','2',''):
            after = copy.deepcopy(candidate); after['env']['STRATA_Q4_RANK_OWNED'] = value
            with self.assertRaises(RuntimeError): k.config_transition(base,after,policy,declared)

    def test_full_ownership_preserves_selected_arithmetic_and_two_control_binding(self):
        base, _, policy, _ = self.configs(); base['env'].update(k.DELTA)
        delta = k.TRANSITIONS[k.FULL_OWNED_PROFILE]
        declared = {'kind':k.FULL_OWNED_PROFILE, 'environment_delta':dict(delta)}
        candidate = copy.deepcopy(base); candidate['env'].update(delta)
        self.assertEqual(k.config_transition(base,candidate,policy,declared),delta)
        for key,value in (('STRATA_QFUSE','1'),('STRATA_HC_Q8','1'),('STRATA_ROUTE_PER_TOKEN','0'),
                          ('STRATA_ROUTE_PROJ_PER_TOKEN','0'),('STRATA_Q4_MICROPIPE','2'),
                          ('STRATA_Q4_KQUANT_REUSE','1'),('STRATA_Q4_FULL_OWNED','1')):
            before = copy.deepcopy(base); before['env'][key] = value
            after = copy.deepcopy(before); after['env'].update(delta)
            with self.assertRaises(RuntimeError): k.config_transition(before,after,policy,declared)
        for key in delta:
            after = copy.deepcopy(candidate); del after['env'][key]
            with self.assertRaises(RuntimeError): k.config_transition(base,after,policy,declared)

    def test_sequential_ep_after_hc_retains_prior_hc(self):
        base,_,policy,_=self.configs();base['env'].update(k.DELTA,STRATA_Q4_HC_DIRECT='1')
        declared={'kind':k.EP_PROFILE,'environment_delta':dict(k.TRANSITIONS[k.EP_PROFILE])}
        candidate=copy.deepcopy(base);candidate['env'].update(declared['environment_delta'])
        self.assertEqual(k.config_transition(base,candidate,policy,declared),declared['environment_delta'])
        candidate['env'].pop('STRATA_Q4_HC_DIRECT')
        with self.assertRaises(RuntimeError):k.config_transition(base,candidate,policy,declared)


    def test_ep2_requires_both_controls_and_cannot_relabel_ep4_or_kquant(self):
        base,_,policy,_=self.configs();base['env'].update(k.DELTA)
        declared={'kind':k.EP2_PROFILE,'environment_delta':dict(k.TRANSITIONS[k.EP2_PROFILE])}
        candidate=copy.deepcopy(base);candidate['env'].update(declared['environment_delta'])
        self.assertEqual(k.config_transition(base,candidate,policy,declared),declared['environment_delta'])
        for mutate in (lambda c:c['env'].pop('STRATA_Q4_EP_RANKS'),
                       lambda c:c['env'].pop('STRATA_Q4_EP_WINDOW'),
                       lambda c:c['env'].update(STRATA_Q4_EP_RANKS='4'),
                       lambda c:c['env'].update(STRATA_Q4_KQUANT_REUSE='1')):
            changed=copy.deepcopy(candidate);mutate(changed)
            with self.assertRaises(RuntimeError):k.config_transition(base,changed,policy,declared)
        for kind in (k.EP_PROFILE,k.KQUANT_PROFILE):
            with self.assertRaises(RuntimeError):k.config_transition(base,candidate,policy,
                {'kind':kind,'environment_delta':dict(k.TRANSITIONS[kind])})

    def test_selective_tp_rejects_conflicting_peer_schedules_and_keeps_selected_kernels(self):
        base,_,policy,_=self.configs()
        base['env'].update(k.DELTA,STRATA_Q4_HC_DIRECT='1',STRATA_Q4_KQUANT_REUSE='1',
                           STRATA_DFLASH2_COST_BY_WIDTH='1')
        declared={'kind':k.TP_PROFILE,'environment_delta':dict(k.TRANSITIONS[k.TP_PROFILE])}
        candidate=copy.deepcopy(base);candidate['env'].update(declared['environment_delta'])
        self.assertEqual(k.config_transition(base,candidate,policy,declared),declared['environment_delta'])
        for key in ('STRATA_Q4_EP_WINDOW','STRATA_Q4_EP_HELPER','STRATA_Q4_DENSE_PEERS',
                    'STRATA_SPLIT_OVERLAP','STRATA_DF_BRANCH','STRATA_SIDE_MIXER','STRATA_Q4_EP_RANKS'):
            changed=copy.deepcopy(base);changed['env'][key]='1'
            after=copy.deepcopy(changed);after['env'].update(declared['environment_delta'])
            with self.assertRaises(RuntimeError):k.config_transition(changed,after,policy,declared)
        for key in ('STRATA_Q4_HC_DIRECT','STRATA_Q4_KQUANT_REUSE','STRATA_DFLASH2_COST_BY_WIDTH'):
            after=copy.deepcopy(candidate);after['env'].pop(key)
            with self.assertRaises(RuntimeError):k.config_transition(base,after,policy,declared)

    def test_cached_tp_requires_both_controls_and_excludes_other_distributed_schedules(self):
        base, _, policy, _ = self.configs(); base['env'].update(k.DELTA)
        declared = {'kind':k.TP_CACHE_PROFILE, 'environment_delta':dict(k.TRANSITIONS[k.TP_CACHE_PROFILE])}
        candidate = copy.deepcopy(base); candidate['env'].update(declared['environment_delta'])
        self.assertEqual(k.config_transition(base,candidate,policy,declared),declared['environment_delta'])
        for key in ('STRATA_Q4_TP_SELECTIVE','STRATA_Q4_TP_LOCAL_CACHE'):
            for value in (None,'0','2',''):
                changed=copy.deepcopy(candidate)
                if value is None: changed['env'].pop(key)
                else: changed['env'][key]=value
                with self.assertRaises(RuntimeError): k.config_transition(base,changed,policy,declared)
        for key in ('STRATA_Q4_MOE_TP','STRATA_Q4_MOE_WORLDGRAPH','STRATA_QWEN4_TREE'):
            changed=copy.deepcopy(base); changed['env'][key]='1'
            after=copy.deepcopy(changed); after['env'].update(declared['environment_delta'])
            with self.assertRaises(RuntimeError): k.config_transition(changed,after,policy,declared)
        wrong={'kind':k.TP_PROFILE,'environment_delta':dict(k.TRANSITIONS[k.TP_PROFILE])}
        with self.assertRaises(RuntimeError): k.config_transition(base,candidate,policy,wrong)

    def test_width_cost_is_explicit_and_removed_only_for_no_drafter_state_oracle(self):
        base, _, policy, _ = self.configs(); base['env'].update(k.DELTA)
        delta = k.TRANSITIONS[k.WIDTH_COST_PROFILE]
        declared = {'kind': k.WIDTH_COST_PROFILE, 'environment_delta': dict(delta)}
        candidate = copy.deepcopy(base); candidate['env'].update(delta)
        self.assertEqual(k.config_transition(base, candidate, policy, declared), delta)
        self.assertNotIn('STRATA_DFLASH2_COST_BY_WIDTH', k.state_reference_environment(candidate['env']))
        self.assertEqual(candidate['env']['STRATA_DFLASH2_COST_BY_WIDTH'], '1')
        for value in ('0', '2', ''):
            changed = copy.deepcopy(candidate); changed['env']['STRATA_DFLASH2_COST_BY_WIDTH'] = value
            with self.assertRaises(RuntimeError): k.config_transition(base, changed, policy, declared)

    def test_later_kernel_transition_cannot_drop_selected_width_cost(self):
        base, _, policy, _ = self.configs(); base['env'].update(k.DELTA, STRATA_DFLASH2_COST_BY_WIDTH='1')
        declared = {'kind': k.EP_PROFILE, 'environment_delta': dict(k.TRANSITIONS[k.EP_PROFILE])}
        candidate = copy.deepcopy(base); candidate['env'].update(declared['environment_delta'])
        self.assertEqual(k.config_transition(base, candidate, policy, declared), declared['environment_delta'])
        changed = copy.deepcopy(candidate); changed['env'].pop('STRATA_DFLASH2_COST_BY_WIDTH')
        with self.assertRaises(RuntimeError): k.config_transition(base, changed, policy, declared)
        invalid = copy.deepcopy(base); invalid['env']['STRATA_DFLASH2_COST_BY_WIDTH'] = '0'
        with self.assertRaises(RuntimeError): k.config_transition(invalid, candidate, policy, declared)


if __name__ == '__main__':
    unittest.main()
