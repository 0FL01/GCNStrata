"""CPU protocol tests; no GPU or task-quality claims."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qualify_spec as gate

P = gate.numerical_policy


class NumericalPolicyTest(unittest.TestCase):
    def fixtures(self, dot='dot4'):
        policy = {'kind': gate.policy.PROFILE,
                  'drafter': {'path': '/models/draft-Q4_0.gguf', 'sha256': 'a' * 64},
                  'companions': {q: {'path': '/models/draft-' + q + '.gguf', 'sha256': 'b' * 64}
                                 for q in ('Q8_0', 'BF16')}}
        base = {'exe': '/qualified-strata', 'log': '/dev/stderr',
                'args': ['--native', '/models/target.gguf', '--spec', '8', '--pipeline-windows', '0',
                         '--prompt-cache', '0', '--adapt-every', '0', '--max-context', '350000',
                         '--kv', 'int8', '--no-prefill-borrow'],
                'env': {'STRATA_Q4_MICROPIPE': '4', 'STRATA_Q4_Q8_POLICY': '1',
                        'STRATA_VERIFY_ALL_RESIDENT': '1',
                        'STRATA_DFLASH2': '/models/draft-Q4_0.gguf',
                        'STRATA_DFLASH2_TARGET': '/models/target.gguf',
                        'STRATA_DFLASH2_QWEN_HEAD': 'q8', 'STRATA_DFLASH2_QWEN_PROFILE': 'mixed',
                        'STRATA_DFLASH2_QWEN_FAST': '1', 'STRATA_DFLASH2_T': '0'}}
        candidate = copy.deepcopy(base)
        candidate['env'][P.CONTROL] = dot
        declared = {'kind': P.PROFILE, 'environment_delta': {P.CONTROL: dot}}
        return base, candidate, policy, declared

    def test_explicit_math_and_only_declared_delta(self):
        for dot in ('dot4', 'dot8'):
            base, candidate, policy, declared = self.fixtures(dot)
            self.assertEqual(P.config_transition(base, candidate, policy, declared), {P.CONTROL: dot})
            for label, fn in [
                ('target', lambda c: c['args'].__setitem__(1, '/other/model.gguf')),
                ('context', lambda c: c['args'].__setitem__(c['args'].index('--max-context') + 1, '32768')),
                ('other-math', lambda c: c['env'].update(STRATA_Q4_HC_DOT2='1')),
                ('scheduler', lambda c: c['env'].update(STRATA_DFLASH2_COST_BY_WIDTH='1')),
                ('missing-control', lambda c: c['env'].pop(P.CONTROL)),
                ('wrong-dot', lambda c: c['env'].update({P.CONTROL: 'fast'}))]:
                broken = copy.deepcopy(candidate); fn(broken)
                with self.subTest(dot=dot, mutation=label), self.assertRaises(RuntimeError):
                    P.config_transition(base, broken, policy, declared)
        for declared in ({'kind': P.PROFILE}, {'kind': 'old-exact', 'environment_delta': {P.CONTROL: 'dot4'}},
                         {'kind': P.PROFILE, 'environment_delta': {P.CONTROL: 'dot2'}}):
            base, candidate, policy, _ = self.fixtures()
            with self.assertRaises(RuntimeError): P.config_transition(base, candidate, policy, declared)

    def test_state_uses_same_new_target_and_removes_only_drafter_schedule(self):
        for arm in ('reference', 'candidate', 'forced-reject'):
            self.assertEqual(P.execution_profile_key(arm, 'state'), 'candidate')
        for mode in ('performance', 'capacity'):
            self.assertEqual(P.execution_profile_key('reference', mode), 'reference')
            self.assertEqual(P.execution_profile_key('candidate', mode), 'candidate')
        _, candidate, _, _ = self.fixtures('dot8')
        env = gate.kernel_policy.state_reference_environment(candidate['env'])
        self.assertEqual(env[P.CONTROL], 'dot8')
        self.assertFalse(any(k.startswith('STRATA_DFLASH2') or k == 'STRATA_Q4_MICROPIPE' for k in env))
        self.assertEqual(env['STRATA_Q4_Q8_POLICY'], '1')
        forced = gate.kernel_policy.forced_reject_environment(candidate['env'])
        self.assertEqual(forced[P.CONTROL], 'dot8')
        self.assertEqual(forced['STRATA_Q4_MICROPIPE'], '4')

    def test_complete_w4a4_declaration_and_own_target_state(self):
        base, _, policy, _ = self.fixtures()
        candidate = copy.deepcopy(base)
        candidate['env'][P.W4A4_CONTROL] = '1'
        declared = {'kind': P.W4A4_PROFILE, 'environment_delta': {P.W4A4_CONTROL: '1'}}
        self.assertEqual(P.config_transition(base, candidate, policy, declared), {P.W4A4_CONTROL: '1'})
        for build in (lambda env: env, gate.kernel_policy.state_reference_environment,
                      gate.kernel_policy.forced_reject_environment):
            env = build(copy.deepcopy(candidate['env']))
            self.assertEqual(P.resolved_implementation(env), 'w4a4')
            self.assertEqual(env[P.W4A4_CONTROL], '1')
        for delta in ({P.W4A4_CONTROL: '0'}, {P.W4A4_CONTROL: 'dot8'},
                      {P.W4A4_CONTROL: '1', P.CONTROL: 'dot8'}):
            changed = copy.deepcopy(base); changed['env'].update(delta)
            with self.subTest(delta=delta), self.assertRaises(RuntimeError):
                P.config_transition(base, changed, policy, dict(declared, environment_delta=delta))
            with self.assertRaises(RuntimeError): P.resolved_implementation(changed['env'])
        with self.assertRaises(RuntimeError):
            P.config_transition(candidate, candidate, policy, declared)

    def test_g16_is_a_distinct_complete_runtime_target(self):
        base, _, policy, _ = self.fixtures()
        candidate = copy.deepcopy(base); candidate['env'][P.W4A4_CONTROL] = 'g16'
        declared = {'kind': P.W4A4_G16_PROFILE, 'environment_delta': {P.W4A4_CONTROL: 'g16'}}
        self.assertEqual(P.config_transition(base, candidate, policy, declared), declared['environment_delta'])
        for build in (lambda env: env, gate.kernel_policy.state_reference_environment,
                      gate.kernel_policy.forced_reject_environment):
            self.assertEqual(P.resolved_implementation(build(copy.deepcopy(candidate['env']))), 'w4a4-g16')
        with self.assertRaises(RuntimeError):
            P.config_transition(base, candidate, policy, dict(declared, kind=P.W4A4_PROFILE))
        old = copy.deepcopy(candidate); old['env'][P.W4A4_CONTROL] = '1'
        with self.assertRaises(RuntimeError): P.config_transition(base, old, policy, declared)

    def test_phase_mixed_is_an_explicit_third_runtime_target(self):
        base, _, policy, _ = self.fixtures()
        candidate = copy.deepcopy(base); candidate['env'][P.W4A4_CONTROL] = 'g16-g32pp'
        declared = {'kind': P.W4A4_PHASE_PROFILE, 'environment_delta': {P.W4A4_CONTROL: 'g16-g32pp'}}
        self.assertEqual(P.config_transition(base, candidate, policy, declared), declared['environment_delta'])
        for build in (lambda env: env, gate.kernel_policy.state_reference_environment,
                      gate.kernel_policy.forced_reject_environment):
            self.assertEqual(P.resolved_implementation(build(copy.deepcopy(candidate['env']))), 'w4a4-phase')
        for profile, control in ((P.W4A4_PROFILE, '1'), (P.W4A4_G16_PROFILE, 'g16')):
            with self.assertRaises(RuntimeError):
                P.config_transition(base, candidate, policy, dict(declared, kind=profile))
            old = copy.deepcopy(candidate); old['env'][P.W4A4_CONTROL] = control
            with self.assertRaises(RuntimeError): P.config_transition(base, old, policy, declared)

    def row(self):
        return {'case': 'pp64k/0', 'input_sha256': 'a' * 64, 'prompt': 65536, 'read_n': 65536,
                'reused': 0, 'generated': 3, 'tokens': [1, 2, 3], 'finish': 'length',
                'pp_ms': 100, 'tg_ms': 30}

    def test_coeff16_and_front32_have_independent_own_targets(self):
        base, _, policy, _ = self.fixtures()
        for profile, control, implementation in (
                (P.W4A4_COEFF16_PROFILE, 'g16-g32pp-coeff16', 'w4a4-phase-coeff16'),
                (P.W4A4_FRONT32_PROFILE, 'g16-g32pp-front32', 'w4a4-phase-front32'),
                (P.W4A4_FRONT32_COEFF16_PROFILE, 'g16-g32pp-front32-coeff16', 'w4a4-phase-front32-coeff16')):
            candidate = copy.deepcopy(base); candidate['env'][P.W4A4_CONTROL] = control
            declared = {'kind': profile, 'environment_delta': {P.W4A4_CONTROL: control}}
            self.assertEqual(P.config_transition(base, candidate, policy, declared), declared['environment_delta'])
            for build in (lambda env: env, gate.kernel_policy.state_reference_environment,
                          gate.kernel_policy.forced_reject_environment):
                env = build(copy.deepcopy(candidate['env']))
                self.assertEqual(env[P.W4A4_CONTROL], control)
                self.assertEqual(P.resolved_implementation(env), implementation)
            for other in (P.W4A4_PHASE_PROFILE, P.W4A4_COEFF16_PROFILE, P.W4A4_FRONT32_PROFILE, P.W4A4_FRONT32_COEFF16_PROFILE):
                if other != profile:
                    with self.subTest(profile=profile, other=other), self.assertRaises(RuntimeError):
                        P.config_transition(base, candidate, policy, dict(declared, kind=other))
            for delta in ({P.DENSE_CONTROL: 'qsa-output'}, {P.ROUTER_CONTROL: '1'}, {P.CONTROL: 'dot8'}):
                env = dict(candidate['env'], **delta)
                with self.subTest(profile=profile, delta=delta), self.assertRaises(RuntimeError):
                    P.resolved_implementation(env)
        with self.assertRaises(RuntimeError):
            P.resolved_implementation({P.W4A4_CONTROL: 'g16-g32pp-coeff16-front32'})

    def new_profile_bank_log(self, front, compact):
        profile = (P.W4A4_FRONT32_COEFF16_PROFILE if front and compact else
                   P.W4A4_FRONT32_PROFILE if front else P.W4A4_COEFF16_PROFILE)
        lines, total_verified, total_extra = [], 0, 0
        for layer in range(40):
            gu, down = (23, 13) if layer < 8 else (12, 13) if layer < 32 else (13, 14)
            source = 1835008 if layer < 8 else 1900544 if layer < 32 else 2301952
            selected = (0 if front else 8) <= layer < 32
            runtime = (1966080 if compact else 2359296) if selected else source
            packed = (1310720 if compact else 1572864) if selected else 0
            offset = packed if selected else 1114112 if layer < 8 else 1441792
            total_verified += 256 * runtime; total_extra += 256 * (runtime - source)
            lines.append(f'AFFINE_GU_BANK dev={layer//10} layer={layer} experts=256 gu_type={gu} down_type={down} '
                         f'source_bytes={source} runtime_bytes={runtime} packed_gu_bytes={packed} down_offset={offset} '
                         f'verified_bytes={256*runtime} full_payload_fnv=0123456789abcdef')
        count = 8192 if front else 6144
        lines.append(f'AFFINE_GU_BANKS_COMPLETE math={profile} dot=8 owners=4 layers=40 experts=10240 '
                     f'packed_experts={count} extra_bytes={total_extra} verified_bytes={total_verified} full_byte_readback=1')
        return '\n'.join(lines) + '\n'

    def test_new_profile_full_layout_witnesses_do_not_alias(self):
        for front, compact in ((False, True), (True, False), (True, True)):
            profile = (P.W4A4_FRONT32_COEFF16_PROFILE if front and compact else
                       P.W4A4_FRONT32_PROFILE if front else P.W4A4_COEFF16_PROFILE)
            impl = P.W4A4_IMPLEMENTATIONS[P.W4A4_CONTROLS[profile]]
            log = self.new_profile_bank_log(front, compact)
            witness = P.bank_witness(log, impl)
            P.require_bank_summary(witness, profile)
            self.assertEqual(witness['packed_experts'], 8192 if front else 6144)
            self.assertEqual(witness['extra_bytes'], 671088640 if front and compact else 3892314112 if front else 402653184)
            for other in ('w4a4-phase', 'w4a4-phase-coeff16', 'w4a4-phase-front32', 'w4a4-phase-front32-coeff16'):
                if other != impl:
                    with self.assertRaises(RuntimeError): P.bank_witness(log, other)
            for label, bad in (
                    ('source', log.replace('gu_type=23', 'gu_type=12', 1)),
                    ('coda', log.replace('down_type=14', 'down_type=13', 1)),
                    ('count', log.replace(f'packed_experts={8192 if front else 6144}', 'packed_experts=1')),
                    ('partial', '\n'.join(log.splitlines()[1:])),
                    ('offset', log.replace(f'down_offset={1310720 if compact else 1572864}', 'down_offset=1179648', 1))):
                with self.subTest(front=front, compact=compact, mutation=label), self.assertRaises(RuntimeError): P.bank_witness(bad, impl)
            forged = copy.deepcopy(witness); forged['extra_bytes'] = 2818572288
            with self.assertRaises(RuntimeError): P.require_bank_summary(forged, profile)

    def bank_log(self):
        lines, verified = [], 0
        for layer in range(40):
            selected = 8 <= layer < 32
            source, runtime = (1900544, 2424832) if selected else (1900544, 1900544)
            packed, offset = (1703936, 1703936) if selected else (0, 1179648)
            verified += 256 * runtime
            lines.append(f'AFFINE_GU_BANK dev={layer//10} layer={layer} experts=256 gu_type=12 down_type=13 '
                         f'source_bytes={source} runtime_bytes={runtime} packed_gu_bytes={packed} down_offset={offset} '
                         f'verified_bytes={256*runtime} full_payload_fnv=0123456789abcdef')
        lines.append('AFFINE_GU_BANKS_COMPLETE math=' + P.PROFILE + ' dot=4 owners=4 layers=40 experts=10240 '
                     f'packed_experts=6144 extra_bytes=3221225472 verified_bytes={verified} full_byte_readback=1')
        log = '\n'.join(lines) + '\n'
        return log, verified, lines

    def test_complete_replacement_bank_witness_rejects_partial_or_wrong_layout(self):
        log, verified, lines = self.bank_log()
        result = P.bank_witness(log, 'dot4')
        self.assertEqual(result['verified_bytes'], verified)
        self.assertEqual(result['packed_experts'], 6144)
        for label, broken in [('missing', '\n'.join(lines[1:])), ('duplicate', log + lines[0] + '\n'),
                              ('wrong-owner', log.replace('dev=0 layer=0', 'dev=1 layer=0')),
                              ('old-bank', log.replace('runtime_bytes=2424832', 'runtime_bytes=1900544', 1)),
                              ('wrong-offset', log.replace('down_offset=1703936', 'down_offset=1179648', 1)),
                              ('unverified', log.replace('full_byte_readback=1', 'full_byte_readback=0')),
                              ('truncated-summary', '\n'.join(lines[:-1])),
                              ('wrong-count', log.replace('packed_experts=6144', 'packed_experts=4096'))]:
            with self.subTest(mutation=label), self.assertRaises(RuntimeError): P.bank_witness(broken, 'dot4')
        with self.assertRaises(RuntimeError): P.bank_witness(log, 'dot8')

    def test_complete_w4a4_banks_cannot_masquerade_as_original_down(self):
        log, verified, _ = self.bank_log()
        log = (log.replace('runtime_bytes=2424832', 'runtime_bytes=2359296')
               .replace('packed_gu_bytes=1703936', 'packed_gu_bytes=1572864')
               .replace('down_offset=1703936', 'down_offset=1572864')
               .replace('verified_bytes=620756992', 'verified_bytes=603979776')
               .replace('math=' + P.PROFILE, 'math=' + P.W4A4_PROFILE)
               .replace(' dot=4 ', ' dot=8 ')
               .replace('extra_bytes=3221225472', 'extra_bytes=2818572288')
               .replace('verified_bytes=' + str(verified), 'verified_bytes=' + str(verified - 402653184)))
        witness = P.bank_witness(log, 'w4a4')
        self.assertEqual(witness['math_identity'], P.W4A4_PROFILE)
        self.assertEqual(witness['extra_bytes'], 2818572288)
        for bad in (log.replace('down_offset=1572864', 'down_offset=1703936', 1),
                    log.replace('runtime_bytes=2359296', 'runtime_bytes=2424832', 1),
                    log.replace('math=' + P.W4A4_PROFILE, 'math=' + P.PROFILE),
                    log.replace('extra_bytes=2818572288', 'extra_bytes=3221225472')):
            with self.assertRaises(RuntimeError): P.bank_witness(bad, 'w4a4')
        for implementation in ('dot4', 'dot8'):
            with self.assertRaises(RuntimeError): P.bank_witness(log, implementation)
        per16 = log.replace(P.W4A4_PROFILE, P.W4A4_G16_PROFILE)
        self.assertEqual(P.bank_witness(per16, 'w4a4-g16')['math_identity'], P.W4A4_G16_PROFILE)
        with self.assertRaises(RuntimeError): P.bank_witness(log, 'w4a4-g16')
        with self.assertRaises(RuntimeError): P.bank_witness(per16, 'w4a4')
        phase = log.replace(P.W4A4_PROFILE, P.W4A4_PHASE_PROFILE)
        self.assertEqual(P.bank_witness(phase, 'w4a4-phase')['math_identity'], P.W4A4_PHASE_PROFILE)
        for other in (log, per16):
            with self.assertRaises(RuntimeError): P.bank_witness(other, 'w4a4-phase')
        for implementation in ('w4a4', 'w4a4-g16'):
            with self.assertRaises(RuntimeError): P.bank_witness(phase, implementation)

    def test_stdout_ready_before_stderr_bank_footer_uses_existing_deadline(self):
        log, verified, lines = self.bank_log()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'native.log'
            path.write_text('\n'.join(lines[:-1]) + '\n')
            class DelayedFooter:
                end = gate.q.time.monotonic() + 1
                taken = 0
                def take(self, until):
                    self.taken += 1
                    self.until = until
                    path.write_text(log)
                    return 0, lines[-1] + '\n'
            native = DelayedFooter()
            deadline = gate.q.time.monotonic() + 0.5
            result = gate.numerical_bank_startup(native, path, 'dot4', deadline)
            self.assertEqual(native.taken, 1)
            self.assertLessEqual(native.until, min(native.end, deadline))
            self.assertEqual(result['verified_bytes'], verified)
            # A footer already pumped before READY needs no queue consumption.
            gate.numerical_bank_startup(native, path, 'dot4', deadline)
            self.assertEqual(native.taken, 1)

    def test_clean_work_retains_numerical_divergence_without_quality_claim(self):
        a = self.row(); b = copy.deepcopy(a); b['tokens'] = [1, 7, 9]
        r = P.compare_work(a, b, 3)
        self.assertFalse(r['output_ids_equal_diagnostic'])
        self.assertFalse(r['task_quality_claim'])
        self.assertFalse(r['old_target_state_equality_claim'])
        b.update(tokens=[1], generated=1, finish='stop')
        self.assertFalse(P.compare_work(a, b, 3)['generated_work_equal_diagnostic'])

    def test_input_budget_accounting_and_timing_cannot_be_relaxed(self):
        for key, value in [('input_sha256', 'b' * 64), ('prompt', 123), ('reused', 1), ('read_n', 12),
                           ('generated', 0), ('generated', 4), ('generated', True), ('tokens', [1, -1, 3]),
                           ('tokens', [1, 248320, 3]), ('finish', 'cancel'), ('pp_ms', float('nan')),
                           ('tg_ms', 0), ('tg_ms', -1)]:
            a = self.row(); b = copy.deepcopy(a); b[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(RuntimeError): P.compare_work(a, b, 3)
        a = self.row(); b = copy.deepcopy(a); b.update(tokens=[1], generated=1)
        with self.assertRaises(RuntimeError): P.compare_work(a, b, 3)

    def test_historical_state_equality_is_not_relaxed(self):
        # Numerical state still calls the same exact target-state comparator.
        a = self.row(); b = copy.deepcopy(a); b['tokens'] = [1, 5, 3]
        with self.assertRaises(RuntimeError): gate.compare_target(a, b)


if __name__ == '__main__':
    unittest.main()
