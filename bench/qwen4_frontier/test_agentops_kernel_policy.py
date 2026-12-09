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


if __name__ == '__main__':
    unittest.main()
