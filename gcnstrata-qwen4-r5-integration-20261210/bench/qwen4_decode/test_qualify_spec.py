from pathlib import Path
import copy
import hashlib
import json
import struct
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qualify_spec as gate


class QualificationTest(unittest.TestCase):
    def row(self):
        owner = {key: '0' for key in gate.q.OWNER}
        state = {key: 'same' for key in gate.q.COMMITTED}
        return {'case': 'probe', 'input_sha256': 'a' * 64, 'tokens': [1, 2, 3], 'finish': 'length',
                'prompt': 30, 'reused': 0, 'read_n': 30, 'generated': 3,
                'accept': 1, 'offered': 3, 'states': [{'owner': owner, 'state': state}]}

    def test_draft_counters_are_observed_only(self):
        a, b = self.row(), self.row()
        b.update(accept=5, offered=14)
        self.assertTrue(gate.compare_target(a, b)['committed_state_equal'])
        self.assertFalse(gate.compare_target(a, b)['raw_drafter_and_spare_state_equality_claim'])

    def test_output_work_and_state_mismatch_rejected(self):
        for key, value in [('tokens', [1, 4, 3]), ('finish', 'stop'), ('reused', 1), ('read_n', 29)]:
            a, b = self.row(), self.row()
            b[key] = value
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                gate.compare_target(a, b)
        a, b = self.row(), self.row()
        b['states'][0]['state']['gdn'] = 'changed'
        with self.assertRaises(RuntimeError):
            gate.compare_target(a, b)

    def test_state_requires_matching_prefill_boundaries(self):
        a, b = self.row(), self.row()
        a['progress'] = [['24', '30', '100', '240'], ['29', '30', '120', '240']]
        b['progress'] = [['29', '30', '120', '240']]
        with self.assertRaisesRegex(RuntimeError, 'prefill boundaries differ'):
            gate.compare_target(a, b)
        b['progress'] = [['24', '30', '200', '120'], ['29', '30', '240', '120']]
        self.assertTrue(gate.compare_target(a, b)['committed_state_equal'])

    def test_stop_different_frontier_never_claims_state_equality(self):
        a, b = self.row(), self.row()
        a['finish'] = b['finish'] = 'cancel'
        b['tokens'].append(7)
        b['generated'] += 1
        b['states'][0]['state']['gdn'] = 'changed'
        value = gate.compare_target(a, b, True)
        self.assertEqual(value['common_tokens'], 3)
        self.assertFalse(value['committed_state_equal'])

    def test_stop_equal_frontier_checks_state(self):
        a, b = self.row(), self.row()
        a['finish'] = b['finish'] = 'cancel'
        b['states'][0]['state']['gdn'] = 'changed'
        with self.assertRaises(RuntimeError):
            gate.compare_target(a, b, True)

    def test_reject_records_match_native_byte_layout(self):
        tokens = [17, 248319, 0, 13]
        blob = gate.rejection_payload([11] * 50, tokens)
        self.assertEqual(len(blob), 52 * (len(tokens) - 1))
        for j in range(len(tokens) - 1):
            record = struct.unpack_from('<3q7i', blob, 52 * j)
            self.assertEqual(record[:3], (50 + j, tokens[j], 8))
            self.assertNotEqual(record[3], tokens[j + 1])
            self.assertTrue(all(0 <= x < 248320 for x in record[3:]))

    def test_all_state_arms_admit_native_observer(self):
        clean = ['--context', '350000', '--spec', '4', '--mtp', 'drafter', '--mtp-window', '32768', '--prompt-cache', '0']
        for arm in ('reference', 'candidate', 'forced-reject'):
            with self.subTest(arm=arm):
                args = gate.state_args(clean, arm)
                self.assertGreater(int(args[args.index('--prompt-cache') + 1]), 0)
                self.assertEqual(args[args.index('--context') + 1], '350000')
                if arm == 'reference':
                    self.assertEqual(args[args.index('--spec') + 1], '2')
                    self.assertNotIn('--mtp', args)
                    self.assertNotIn('--mtp-window', args)
        self.assertEqual(clean[-1], '0')

    def test_remove_args_rejects_duplicates_or_missing_values(self):
        self.assertEqual(gate.remove_args(['--mtp', 'x', '--spec', '4'], ['--mtp']), ['--spec', '4'])
        for args in (['--mtp'], ['--mtp', 'x', '--mtp', 'y']):
            with self.assertRaises(RuntimeError):
                gate.remove_args(args, ['--mtp'])

    def test_selected_e12_micro_profile_builds_pinned_actual_t1_command(self):
        # A CPU command/pinning regression, not an execution of this fixture ELF.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); binary = root / 'strata'; config = root / 'config.json'
            binary.write_bytes(b'unit-fixture-not-a-runtime-elf')
            for groups in ('2', '4'):
                with self.subTest(groups=groups):
                    cfg = {'args': ['--native', '/model/trunk.gguf', '--native-dense-gguf', '/model/trunk.gguf',
                                    '--pack', '/model/pack', '--max-context', '350000', '--kv', 'int8',
                                    '--spec', '8', '--pipeline-windows', '0', '--prompt-cache', '0', '--adapt-every', '0'],
                           'env': {'STRATA_Q4_MICROPIPE': groups, 'STRATA_Q4_Q8_POLICY': '1',
                                   'STRATA_DFLASH2': '/model/draft.gguf', 'STRATA_DFLASH2_TARGET': '/model/trunk.gguf',
                                   'STRATA_DFLASH2_T': '0', 'STRATA_DFLASH2_COST_BY_WIDTH': '1'}}
                    config.write_text(json.dumps(cfg))
                    row = {'source_commit': 'e12e899feb9d40353267c149f2876946aa184e56',
                           'binary': str(binary), 'elf_sha256': gate.q.sha(binary),
                           'config': str(config), 'config_sha256': gate.q.sha(config), 'spec': 8, 'drafter': 'dflash2'}
                    profile = gate.checked_profile(row); original = copy.deepcopy(profile)
                    args = gate.state_args(profile['args'], 'reference')
                    env = gate.kernel_policy.state_reference_environment(dict(profile['env'], **gate.STATE_ENV))
                    cmd = gate.command('fixture', 'fixture-owner', 'fixture-image', profile['binary'], args, env, [], [])
                    self.assertIn(str(binary) + ':/qualified-strata:ro', cmd)
                    self.assertEqual(args[args.index('--spec') + 1], '2')
                    self.assertGreater(int(args[args.index('--prompt-cache') + 1]), 0)
                    for option in ('--native', '--native-dense-gguf', '--pack', '--max-context', '--kv'):
                        self.assertEqual(args[args.index(option) + 1], cfg['args'][cfg['args'].index(option) + 1])
                    self.assertFalse(any(key.startswith('STRATA_DFLASH2') or key == 'STRATA_Q4_MICROPIPE' for key in env))
                    self.assertEqual(env['STRATA_Q4_Q8_POLICY'], '1')
                    self.assertEqual(profile, original)
                    self.assertTrue(all(profile[key] == row[key] for key in row))
                    forced = gate.kernel_policy.forced_reject_environment(profile['env'])
                    self.assertEqual(forced['STRATA_Q4_MICROPIPE'], groups)
                    self.assertEqual(forced['STRATA_DFLASH2'], '/model/draft.gguf')
                    self.assertNotIn('STRATA_DFLASH2_COST_BY_WIDTH', forced)
                    candidate_args = gate.state_args(profile['args'], 'candidate')
                    self.assertEqual(candidate_args[candidate_args.index('--spec') + 1], '8')
            binary.write_bytes(b'changed-after-pin')
            with self.assertRaises(RuntimeError): gate.checked_profile(row)


class MtpWeightQualificationTest(unittest.TestCase):
    def test_only_runtime_directory_may_change(self):
        base = {'exe': '/qualified-strata', 'log': '/dev/stderr', 'env': {'STRATA_Q4_Q8_POLICY': '1'},
                'args': ['--native', '/target/trunk40.gguf', '--spec', '4', '--pipeline-windows', '0',
                         '--prompt-cache', '0', '--adapt-every', '0', '--mtp-window', '32768', '--mtp', '/old/mtp']}
        candidate = copy.deepcopy(base)
        candidate['args'][-1] = '/new/mtp'
        gate.mtp_weight_policy.config_transition(base, candidate, '/old/mtp', '/new/mtp')
        mutations = [('target', lambda c: c['args'].__setitem__(1, '/other/trunk.gguf')),
                     ('kernel', lambda c: c['env'].update(STRATA_Q4_TP_SELECTIVE='1')),
                     ('policy', lambda c: c['env'].update(STRATA_Q4_MTP_ADAPT='2')),
                     ('drafter', lambda c: c['env'].update(STRATA_DFLASH2='/drafter.gguf'))]
        for label, fn in mutations:
            broken = copy.deepcopy(candidate)
            fn(broken)
            with self.subTest(label=label), self.assertRaises(RuntimeError):
                gate.mtp_weight_policy.config_transition(base, broken, '/old/mtp', '/new/mtp')

    def test_loaded_runtime_files_are_manifest_pinned(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            files = {}
            for name in gate.mtp_weight_policy.FILES:
                raw = ('fixture:' + name).encode()
                (path / name).write_bytes(raw)
                files[name] = {'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
            manifest = path / 'manifest.json'
            manifest.write_text(json.dumps({'kind': 'qwen4-native-mtp-runtime', 'block': 40,
                                             'expert_type_ids': [13, 13], 'files': files}))
            row = {'path': str(path), 'manifest': str(manifest),
                   'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest()}
            self.assertEqual(gate.mtp_weight_policy.runtime(row), files)
            (path / 'experts.bin').write_bytes(b'changed expert bytes')
            with self.assertRaisesRegex(RuntimeError, 'Loaded MTP runtime differs'):
                gate.mtp_weight_policy.runtime(row)


if __name__ == '__main__':
    unittest.main()
