#!/usr/bin/env python3
"""CPU boundary checks for the distinct image-original HTTP profile."""
import unittest
import modality_http_container as C


class ModalityHttpEnvironment(unittest.TestCase):
    def setUp(self):
        self.base = {'STRATA_DFLASH2_QWEN_PROFILE': 'mixed', 'STRATA_DFLASH2_ADAPTIVE': '1',
            'STRATA_Q4_Q8_POLICY': '1', 'STRATA_HPA': '1'}
        self.delta = {'STRATA_Q4_W4A4': C.MODALITY_CONTROL}
        self.actual = dict(self.base, **self.delta)

    def check(self, actual, delta, profile=C.MODALITY_PROFILE):
        return C.normalize_reference_environment(actual, delta, self.base, profile)

    def test_actual_e12_reference(self):
        self.assertEqual(self.check(self.base, {}), self.base)

    def test_exact_modality_candidate(self):
        self.assertEqual(self.check(self.actual, self.delta), self.base)

    def test_missing_modality_control(self):
        with self.assertRaises(RuntimeError):
            self.check(self.base, self.delta)

    def test_modality_control_not_declared(self):
        with self.assertRaises(RuntimeError):
            self.check(self.actual, {})

    def test_phase_leaf_is_not_modality(self):
        with self.assertRaises(RuntimeError):
            self.check(dict(self.base, STRATA_Q4_W4A4='g16-g32pp'), {'STRATA_Q4_W4A4': 'g16-g32pp'})

    def test_extra_numerical_delta(self):
        delta = dict(self.delta, STRATA_Q4_ROUTER_F32='1')
        with self.assertRaises(RuntimeError):
            self.check(dict(self.base, **delta), delta)

    def test_affine_conflict(self):
        with self.assertRaises(RuntimeError):
            self.check(dict(self.actual, STRATA_Q4_AFFINE_GU='dot8'), self.delta)

    def test_changed_retained_control(self):
        with self.assertRaises(RuntimeError):
            self.check(dict(self.actual, STRATA_HPA='0'), self.delta)

    def test_modality_rejected_by_old_phase_identity(self):
        with self.assertRaises(RuntimeError):
            self.check(self.actual, self.delta, C.W4A4_PHASE_PROFILE)

    def test_original_phase_contract_unchanged(self):
        delta = {'STRATA_Q4_W4A4': 'g16-g32pp'}
        self.assertEqual(self.check(dict(self.base, **delta), delta, C.W4A4_PHASE_PROFILE), self.base)


if __name__ == '__main__':
    unittest.main()
