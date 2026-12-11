"""CPU protocol discrimination; synthetic logs are not hardware evidence."""
import copy
from pathlib import Path
import tempfile
import unittest
import qualify_spec as gate
import test_numerical_policy as shared_tests
P = gate.hc_mixed_numerical_policy

def fixtures():
    base, candidate, policy, _ = shared_tests.NumericalPolicyTest().fixtures()
    base['env'][P.LEGACY_HPA_CONTROL] = '1'
    candidate['env'].pop(gate.numerical_policy.CONTROL)
    candidate['env'].update(P.ENVIRONMENT_DELTA)
    candidate['env'][P.LEGACY_HPA_CONTROL] = '1'
    return base, candidate, policy, {'kind': P.PROFILE, 'environment_delta': dict(P.ENVIRONMENT_DELTA)}

def bank_log():
    lines = []
    for dev in (2, 0, 3, 1):  # Completion order must not imply ownership.
        words = changed = verified = 0
        for layer in range(dev * 10, (dev + 1) * 10):
            for half in ('attn', 'ffn'):
                for role, elems in P.ELEMENTS.items():
                    rounded = (layer + len(role)) % 3
                    words += elems; changed += rounded; verified += elems * 2
                    lines.append(f'QWEN4_HC_DOT2_MATRIX dev={dev} name=blk.{layer}.hc_{half}_{role}.weight '
                        f'kind=6 elements={elems} bytes={elems*2} verified_bytes={elems*2} '
                        f'payload_fnv=0123456789abcdef rounded_words={rounded}')
                    lines.append(f'QWEN4_HC_MIXED_BF16_MATRIX dev={dev} name=blk.{layer}.hc_{half}_{role}.weight '
                        f'kind=1 elements={elems} bytes={elems*2} verified_bytes={elems*2} '
                        f'payload_fnv=fedcba9876543210')
        lines.append(f'QWEN4_HC_DOT2_BANKS_COMPLETE math={P.PROFILE} dev={dev} matrices=60 words={words} '
            f'verified_bytes={verified} rounded_words={changed} full_byte_readback=1 extra_vram_bytes={verified}')
        lines.append(f'QWEN4_HC_MIXED_BF16_BANKS_COMPLETE math={P.PROFILE} dev={dev} matrices=60 '
            f'verified_bytes={verified} full_byte_readback=1')
    return '\n'.join(lines) + '\n', lines

class HcMixedNumericalPolicyTest(unittest.TestCase):
    def test_explicit_target_and_separate_schema(self):
        base, candidate, policy, declared = fixtures()
        self.assertEqual(P.config_transition(base, candidate, policy, declared), P.ENVIRONMENT_DELTA)
        with self.assertRaises(RuntimeError): gate.numerical_policy.config_transition(base, candidate, policy, declared)
        profiles = {key: {'drafter': 'dflash2', 'spec': 8} for key in ('reference', 'candidate')}
        plan = {'schema': P.NATIVE_SCHEMA, 'policy': policy, 'numerical_transition': declared}
        P.native_transition(plan, profiles, {'reference': base, 'candidate': candidate})
        for schema in (gate.hc_numerical_policy.NATIVE_SCHEMA, gate.numerical_policy.NATIVE_SCHEMA, gate.kernel_policy.NATIVE_SCHEMA,
                       'qwen4.decode.spec-qualification.v1', 'qwen4.decode.hc-dot2-numerical-qualification.v1'):
            with self.assertRaises(RuntimeError):
                P.native_transition(dict(plan, schema=schema), profiles, {'reference': base, 'candidate': candidate})
        for key, value in ((gate.numerical_policy.CONTROL, 'dot4'), ('STRATA_DFLASH2_COST_BY_WIDTH', '1'), (P.CONTROL, '0'), (P.CONTROL, '1'), (P.CONTROL, 'true')):
            bad = copy.deepcopy(candidate); bad['env'][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(RuntimeError): P.config_transition(base, bad, policy, declared)
        for key in (P.CONTROL, gate.numerical_policy.CONTROL):
            old = copy.deepcopy(base); new = copy.deepcopy(candidate); old['env'][key] = new['env'][key] = '1'
            with self.assertRaises(RuntimeError): P.config_transition(old, new, policy, declared)

    def test_selected_hpa_preserved_by_explicit_mixed_profile(self):
        base, candidate, policy, declared = fixtures()
        for value in (None, '0', 'true', 'false'):
            broken = copy.deepcopy(candidate)
            if value is None: broken['env'].pop(P.LEGACY_HPA_CONTROL)
            else: broken['env'][P.LEGACY_HPA_CONTROL] = value
            with self.subTest(candidate_hpa=value), self.assertRaises(RuntimeError):
                P.config_transition(base, broken, policy, declared)
        for value in (None, '0', 'true'):
            old = copy.deepcopy(base)
            if value is None: old['env'].pop(P.LEGACY_HPA_CONTROL)
            else: old['env'][P.LEGACY_HPA_CONTROL] = value
            with self.subTest(reference_hpa=value), self.assertRaises(RuntimeError):
                P.config_transition(old, candidate, policy, declared)
        undeclared = {'kind': P.PROFILE, 'environment_delta': {P.CONTROL: '2', P.LEGACY_HPA_CONTROL: '0'}}
        with self.assertRaises(RuntimeError): P.config_transition(base, candidate, policy, undeclared)

    def test_same_new_target_state_and_original_performance_reference(self):
        for arm in ('reference', 'candidate', 'forced-reject'):
            self.assertEqual(P.execution_profile_key(arm, 'state'), 'candidate')
        for mode in ('capacity', 'performance'):
            self.assertEqual(P.execution_profile_key('reference', mode), 'reference')
        _, candidate, _, _ = fixtures()
        env = gate.kernel_policy.state_reference_environment(candidate['env'])
        self.assertEqual(env[P.CONTROL], '2')
        self.assertEqual(env[P.LEGACY_HPA_CONTROL], '1')
        self.assertFalse(any(k.startswith('STRATA_DFLASH2') or k == 'STRATA_Q4_MICROPIPE' for k in env))
        forced = gate.kernel_policy.forced_reject_environment(candidate['env'])
        self.assertEqual(forced[P.CONTROL], '2')
        self.assertEqual(forced[P.LEGACY_HPA_CONTROL], '1')

    def test_complete_resident_payload_and_out_of_order_owners(self):
        log, _ = bank_log(); result = P.bank_witness(log, '2')
        self.assertEqual((result['matrix_count'], result['hc_halves'], result['verified_bytes']), (240, 80, 676331520))
        self.assertEqual(set(result['owners']), {0, 1, 2, 3})
        self.assertEqual(result['extra_vram_bytes'], 676331520)
        self.assertEqual(result['primary_bf16']['verified_bytes'], 676331520)
        self.assertEqual(result['runtime_weight_kind'], 1)
        self.assertTrue(result['full_byte_readback']); self.assertTrue(P.bank_startup_complete(log))
        with self.assertRaises(RuntimeError): P.bank_witness(log, '0')

    def test_partial_or_wrong_resident_payload_rejected(self):
        log, lines = bank_log()
        mutations = [('\n'.join(lines[1:])), log + lines[0] + '\n', '\n'.join(lines[:-1]), log + lines[-1] + '\n']
        replacements = [('payload_fnv=0123456789abcdef', 'payload_fnv=xyz'), ('kind=6', 'kind=4'),
            ('dev=2 name=blk.20.', 'dev=1 name=blk.20.'), ('blk.20.hc_attn_down', 'blk.40.hc_attn_down'),
            ('blk.20.hc_attn_down', 'blk.020.hc_attn_down'), ('blk.20.hc_ffn_down', 'blk.20.hc_attn_down'),
            ('elements=2097152', 'elements=2097151'), ('bytes=4194304 verified_bytes=', 'bytes=4194302 verified_bytes='),
            ('verified_bytes=4194304', 'verified_bytes=2'), ('rounded_words=0', 'rounded_words=999999999'),
            (P.PROFILE, 'old-bf16'), ('matrices=60', 'matrices=59'), ('verified_bytes=169082880', 'verified_bytes=169082878'),
            ('full_byte_readback=1', 'full_byte_readback=0'), ('extra_vram_bytes=169082880', 'extra_vram_bytes=16'),
            ('kind=1', 'kind=6'), ('payload_fnv=fedcba9876543210', 'payload_fnv=bad')]
        for old, new in replacements:
            self.assertIn(old, log); mutations.append(log.replace(old, new, 1))
        for i, bad in enumerate(mutations):
            with self.subTest(mutation=i), self.assertRaises(RuntimeError): P.bank_witness(bad, '2')
        self.assertFalse(P.bank_startup_complete('\n'.join(lines[:-1])))

    def test_startup_waits_for_all_owners_with_existing_deadline(self):
        log, lines = bank_log()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'native.log'; path.write_text('\n'.join(lines[:-1]) + '\n')
            class DelayedOwner:
                end = gate.q.time.monotonic() + 1
                taken = 0
                def take(self, until):
                    self.taken += 1; self.until = until; path.write_text(log)
                    return 0, lines[-1] + '\n'
            native = DelayedOwner(); deadline = gate.q.time.monotonic() + .5
            result = gate.numerical_bank_startup(native, path, '2', deadline, P)
            self.assertEqual(native.taken, 1); self.assertLessEqual(native.until, min(native.end, deadline))
            self.assertEqual(result['hc_halves'], 80)
            gate.numerical_bank_startup(native, path, '2', deadline, P)
            self.assertEqual(native.taken, 1)

if __name__ == '__main__': unittest.main()
