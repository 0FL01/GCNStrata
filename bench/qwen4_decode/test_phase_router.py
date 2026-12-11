"""CPU config derivation, native admission and Phase/router evidence regressions."""
from argparse import Namespace
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import prepare_phase_router as B

G, N = B.gate, B.N


class PhaseRouterTest(unittest.TestCase):
    def fixture(self, root):
        def write(name, value):
            path = root / name
            path.write_bytes(B.encoded(value) if isinstance(value, dict) else value)
            return {'path': str(path), 'sha256': B.sha(path)}

        df = {fmt: write('draft-' + fmt + '.gguf', fmt.encode()) for fmt in ('Q4_0', 'Q8_0', 'BF16')}
        policy = {'kind': G.policy.PROFILE, 'drafter': df['Q4_0'],
                  'companions': {fmt: df[fmt] for fmt in ('Q8_0', 'BF16')}}
        env = {N.W4A4_CONTROL: 'g16-g32pp', 'STRATA_Q4_HC_HPA_WEIGHTS': '1', 'STRATA_Q4_MICROPIPE': '4',
               'STRATA_Q4_Q8_POLICY': '1', 'STRATA_VERIFY_ALL_RESIDENT': '1', 'STRATA_DFLASH2': df['Q4_0']['path'],
               'STRATA_DFLASH2_TARGET': '/models/target.gguf', 'STRATA_DFLASH2_QWEN_HEAD': 'q8',
               'STRATA_DFLASH2_QWEN_PROFILE': 'mixed', 'STRATA_DFLASH2_QWEN_FAST': '1', 'STRATA_DFLASH2_T': '0'}
        args = ['--native', '/models/target.gguf', '--spec', '8', '--pipeline-windows', '0', '--prompt-cache', '0',
                '--adapt-every', '0', '--max-context', '350000', '--kv', 'int8', '--no-prefill-borrow']
        config = write('phase.json', {'exe': '/qualified-strata', 'log': '/dev/stderr', 'args': args, 'env': env})
        elf = write('r13-strata', b'\x7fELF synthetic R13')
        anchor = {**N.QUALIFIED_PHASE_ANCHOR, 'config_sha256': config['sha256'], 'elf_sha256': elf['sha256']}
        phase = {**anchor, 'drafter': 'dflash2', 'spec': 8, 'config': config['path'], 'binary': elf['path']}
        caps = [64, 390, 390] + [389] * 24 + [2813]
        corpus = write('corpus.json', {'config_sha256': 'c' * 64, 'rows': [
            {'task_id': f'case-{i}', 'ids': [i, 42], 'cap': cap, 'request_sha256': f'{i:064x}'}
            for i, cap in enumerate(caps)],
            'sampling': {'temperature': 0, 'top_k': 1, 'top_p': 1, 'seed': 1234,
                         'min_p': 0, 'repetition_penalty': 1, 'frequency_penalty': 0, 'presence_penalty': 0}})
        fixtures = write('fixtures.json', {str(n): {'ids': [42] * n, 'input_sha256': G.q.ids_sha([42] * n)}
                                         for n in (256, 2048, 65536, 349000)})
        seed = write('r13.json', {'schema': N.NATIVE_SCHEMA, 'image': G.q.IMAGE, 'candidate': phase,
                                 'reference': {'historical_comparator': True}, 'policy': policy, 'fixtures': fixtures,
                                 'corpus': dict(corpus, render_config_sha256='c' * 64), 'mounts': [str(root)],
                                 'locks': [], 'base_index': 0, 'other_index': 1,
                                 'numerical_transition': {'kind': N.W4A4_PHASE_PROFILE,
                                                          'environment_delta': {N.W4A4_CONTROL: 'g16-g32pp'}}})
        binary = write('candidate-strata', b'\x7fELF synthetic new build')
        Path(binary['path']).chmod(0o700)
        return seed, anchor, binary

    def test_derivation_and_real_check_only_runner(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            seed, anchor, binary = self.fixture(root)
            with patch.object(B, 'R13_PLAN_SHA256', seed['sha256']), patch.object(N, 'QUALIFIED_PHASE_ANCHOR', anchor):
                def prepare(elf_sha):
                    return B.prepare(seed['path'], binary['path'], 'b' * 40, elf_sha, root / 'out')

                with self.assertRaisesRegex(RuntimeError, 'New same-ELF build pin differs'):
                    prepare('1' * 64)
                self.assertFalse((root / 'out').exists())
                receipt = prepare(binary['sha256'])
                plan = json.loads(Path(receipt['plan']).read_bytes())
                cfg = {role: json.loads(Path(plan[role]['config']).read_bytes()) for role in ('reference', 'candidate')}
                expected = copy.deepcopy(cfg['reference']); expected['env'][N.ROUTER_CONTROL] = '1'
                self.assertEqual(cfg['candidate'], expected)
                self.assertEqual(plan['reference']['config_sha256'], anchor['config_sha256'])
                self.assertEqual(plan['candidate']['elf_sha256'], plan['reference']['elf_sha256'])
                for mode in ('state', 'decode', 'performance', 'capacity'):
                    stdout = io.StringIO()
                    with contextlib.redirect_stdout(stdout):
                        G.run(Namespace(plan=receipt['plan'], plan_sha256=receipt['plan_sha256'], check_only=True,
                                        mode=mode, gdn_full=mode == 'state', out=str(root / 'no-run')))
                    self.assertEqual(json.loads(stdout.getvalue())['status'], 'CPU_ADMISSION_PASS')
                self.assertFalse((root / 'no-run').exists())
                for label in ('reference', 'candidate'):
                    drift = copy.deepcopy(plan); drift[label]['source_commit'] = 'f' * 40
                    with self.assertRaisesRegex(RuntimeError, 'one new ELF'):
                        N.native_transition(drift, drift, cfg)
                for mode in ('1', 'g16', 'g16-g32pp-image-original'):
                    drift = copy.deepcopy(cfg); drift['candidate']['env'][N.W4A4_CONTROL] = mode
                    with self.assertRaises(RuntimeError):
                        N.native_transition(plan, plan, drift)
                for key in ('STRATA_Q4_HC_DOT2', N.DENSE_CONTROL, N.COMPOSITION_CONTROL, 'STRATA_Q4_Q8_POLICY'):
                    drift = copy.deepcopy(cfg); drift['candidate']['env'][key] = '2'
                    with self.assertRaises(RuntimeError):
                        N.native_transition(plan, plan, drift)
                Path(seed['path']).write_bytes(b'changed')
                with self.assertRaisesRegex(RuntimeError, 'R13 plan pin'):
                    prepare(binary['sha256'])

    def test_witness_requires_both_router_consumers_and_full_phase_banks(self):
        lines, verified = [], 0
        for layer in range(40):
            transformed = 8 <= layer < 32
            source = 1900544
            runtime, packed, offset = (2359296, 1572864, 1572864) if transformed else (source, 0, 1179648)
            verified += 256 * runtime
            lines.append(f'AFFINE_GU_BANK dev={layer//10} layer={layer} experts=256 gu_type=12 down_type=13 '
                         f'source_bytes={source} runtime_bytes={runtime} packed_gu_bytes={packed} down_offset={offset} '
                         f'verified_bytes={256*runtime} full_payload_fnv=0000000000000001')
        lines += [f'AFFINE_GU_BANKS_COMPLETE math={N.W4A4_PHASE_PROFILE} dot=8 owners=4 layers=40 experts=10240 '
                  f'packed_experts=6144 extra_bytes=2818572288 verified_bytes={verified} full_byte_readback=1',
                  f'QWEN4_ROUTER_PROFILE math={N.ROUTER_PROFILE} experts=256 topk=8 prompt=fp32 decode=fp32 extra_bytes=0',
                  f'QWEN4_PHASE_ROUTER_PROFILE math={N.PHASE_ROUTER_PROFILE} experts={N.W4A4_PHASE_PROFILE} '
                  f'router={N.ROUTER_PROFILE} router_extra_bytes=0']
        log = '\n'.join(lines) + '\n'
        self.assertTrue(N.bank_log_ready(log, N.PHASE_ROUTER_IMPL))
        result = N.bank_witness(log, N.PHASE_ROUTER_IMPL)
        self.assertEqual(result['experts'], N.bank_witness(log, 'w4a4-phase'))
        self.assertEqual(result['router']['extra_bytes'], 0)
        for broken in (lines[1:], lines[:-1], lines + lines[-1:]):
            with self.assertRaises(RuntimeError):
                N.bank_witness('\n'.join(broken), N.PHASE_ROUTER_IMPL)
        active = [f'QWEN4_ROUTER_ACTIVE path={path} math={N.ROUTER_PROFILE} experts=256 topk=8'
                  for path in ('prefill', 'decode')]
        self.assertEqual(N.runtime_witness(log + '\n'.join(active), N.PHASE_ROUTER_IMPL)['math_identity'],
                         N.PHASE_ROUTER_PROFILE)
        for broken in (active[:1], active + active[:1]):
            with self.assertRaises(RuntimeError):
                N.runtime_witness(log + '\n'.join(broken), N.PHASE_ROUTER_IMPL)
        # The new native admission does not silently grant an HTTP contract.
        self.assertNotIn(N.PHASE_ROUTER_PROFILE, N.SUPPORTED_PROFILES)

    def test_decode_report_keeps_changed_work_out_of_equal_count_cohort(self):
        rows = [{'arm': arm, 'rows': {f'agentops/{i}': {'generated': 2, 'tg_ms': 5, 'tokens': [42, 43]}
                                      for i in range(28)}} for arm in ('reference', 'candidate')]
        rows[1]['rows']['agentops/0'].update(generated=1, tokens=[42])
        rows[1]['rows']['agentops/1']['tokens'] = [42, 41]
        report = N.phase_router_decode_screen(rows)
        self.assertEqual(report['equal_generated_count_requests'], 27)
        self.assertEqual(report['equal_output_ids_requests'], 26)
        self.assertEqual(report['all']['phase_router']['generated'], 55)
        self.assertEqual(report['equal_generated_count']['phase_router']['generated'], 54)
        self.assertFalse(report['live_task_quality_qualified'])


    def test_prefill_guardrail_requires_cold_matched_work(self):
        rows = [{'arm': arm, 'rows': {f'pp64k/{i}': {'prompt': 65536, 'read_n': 65536, 'reused': 0, 'pp_ms': pp}
                                      for i in range(2)}}
                for arm, pp in [('reference', 100), ('candidate', 105)]]
        self.assertTrue(N.phase_router_prefill_screen(rows)['within_bound'])
        rows[1]['rows']['pp64k/0']['pp_ms'] = 106
        self.assertFalse(N.phase_router_prefill_screen(rows)['within_bound'])
        rows[1]['rows']['pp64k/0']['reused'] = 1
        with self.assertRaises(RuntimeError):
            N.phase_router_prefill_screen(rows)


if __name__ == '__main__':
    unittest.main()
