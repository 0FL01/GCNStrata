"""CPU admission/export regressions; no container or GPU is started."""
import copy
import importlib.util
import os
from pathlib import Path
import tempfile
import struct
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('candidate_driver', HERE / 'candidate_driver.py')
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)


def config(spec=4, pw=0, drafter='mtp'):
    args = ['--spec', str(spec), '--pipeline-windows', str(pw), '--prompt-cache', '0', '--adapt-every', '0']
    env = {}
    if drafter == 'mtp':
        args += ['--mtp', '/model/mtp.gguf']
    if drafter == 'dflash2':
        env['STRATA_DFLASH2'] = '/model/df2.gguf'
    return {'args': args, 'env': env}


class CandidateTest(unittest.TestCase):
    def test_dflash_runtime_config_is_independent_of_frozen_render_identity(self):
        cfg = config(8, 0, 'dflash2')
        cfg['env']['STRATA_DFLASH2_QWEN_PROFILE'] = 'mixed'
        original = copy.deepcopy(cfg)
        args, env = c.resolve(cfg, 8, 0, 'dflash2', 'timing', [])
        self.assertEqual(cfg, original)
        self.assertNotIn('--mtp', args)
        self.assertEqual(env['STRATA_DECODE_TIMING'], '1')
        corpus = {'config_sha256': 'a' * 64, 'sampling': {'temperature': 0, 'top_k': 1, 'top_p': 1,
                  'seed': 1234, 'min_p': 0, 'repetition_penalty': 1, 'frequency_penalty': 0, 'presence_penalty': 0}}
        c.validate_corpus(corpus, 'a' * 64)
        with self.assertRaisesRegex(RuntimeError, 'rendered corpus/config'):
            c.validate_corpus(corpus, 'b' * 64)

    def test_capture_path_is_owned_and_actual_width_is_filtered(self):
        _, env = c.resolve(config(8), 8, 0, 'mtp', 'capture',
                           ['STRATA_Q4_VERIFY_CAPTURE_T=4', 'STRATA_Q4_VERIFY_CAPTURE_SKIP=0'])
        self.assertEqual(env['STRATA_Q4_VERIFY_CAPTURE_DIR'], c.exporter.CAPTURE_ROOT)
        self.assertEqual(env['STRATA_Q4_VERIFY_CAPTURE_T'], '4')
        with self.assertRaisesRegex(RuntimeError, 'capacity'):
            c.resolve(config(2), 2, 0, 'mtp', 'capture', ['STRATA_Q4_VERIFY_CAPTURE_T=4'])

    def test_tap_capture_path_is_fixed_and_requires_pw0(self):
        _, env = c.resolve(config(8, 0, 'dflash2'), 8, 0, 'dflash2', 'taps', [])
        self.assertEqual(env['STRATA_DFLASH2_TAPS_DUMP'], c.exporter.CAPTURE_ROOT + '/dflash2-taps.bin')
        self.assertNotIn('STRATA_Q4_VERIFY_CAPTURE_DIR', env)
        with self.assertRaisesRegex(RuntimeError, 'PW0'):
            c.resolve(config(4, 2), 4, 2, 'mtp', 'taps', [])
        with self.assertRaisesRegex(RuntimeError, '--env permits'):
            c.resolve(config(), 4, 0, 'mtp', 'taps', ['STRATA_DFLASH2_TAPS_DUMP=/tmp/other'])

    def test_tap_fixture_keeps_complete_committed_prefix_and_exact_ids(self):
        fixture = c.module('test_dflash2_fixture', HERE / 'dflash2_tap_fixture.py')
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dump = root / 'dflash2-taps.bin'
            prompt, output = [41, 42], list(range(43, 59))
            with dump.open('wb') as f:
                # Stage order differs from token order, as in PP4 prefill.
                for tap in (3, 0, 4, 1, 2):
                    for pos in range(17):
                        f.write(struct.pack('<qii', pos, tap, fixture.WIDTH))
                        f.write(np.full(fixture.WIDTH, pos + tap / 8, dtype='<f4').tobytes())
            result = fixture.convert(dump, prompt, output, root / 'fixture')
            self.assertEqual(result['complete_rows'], 17)
            self.assertEqual(result['uncaptured_final_rows_trimmed'], 1)
            ids = np.fromfile(root / 'fixture/agentops.ids.bin', dtype='<i4')
            self.assertEqual(ids.tolist(), (prompt + output)[:17])
            taps = np.fromfile(root / 'fixture/agentops.taps.f32', dtype='<f4').reshape(17, 5, fixture.WIDTH)
            self.assertTrue(np.all(taps[12, 4] == 12.5))
            # A missing GPU tap owner must not be silently padded or trimmed.
            raw = dump.read_bytes()
            dump.write_bytes(raw[fixture.RECORD:])
            with self.assertRaisesRegex(RuntimeError, 'context gap'):
                fixture.convert(dump, prompt, output, root / 'bad')

    def test_tap_export_accepts_only_one_bounded_owned_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            root.chmod(0o700)
            tap = root / c.exporter.TAPS_NAME
            tap.write_bytes(b'frame')
            extra = root / 'extra.bin'
            extra.write_bytes(b'extra')
            with self.assertRaisesRegex(RuntimeError, 'one fixed file'):
                c.exporter.export(root, os.getuid(), os.getgid(), os.getuid(), kind='taps')
            extra.unlink()
            result = c.exporter.export(root, os.getuid(), os.getgid(), os.getuid(), kind='taps')
            self.assertEqual(result['kind'], 'taps')
            self.assertEqual(result['files'], 1)

    def test_unknown_directory_and_ambient_capture_overrides_are_rejected(self):
        for mode, value in [('capture', 'STRATA_Q4_VERIFY_CAPTURE_DIR=/elsewhere'),
                            ('capture', 'STRATA_COMMIT_TIMING=1'), ('clean', 'STRATA_Q4_VERIFY_CAPTURE_T=4')]:
            with self.assertRaisesRegex(RuntimeError, '--env permits'):
                c.resolve(config(), 4, 0, 'mtp', mode, [value])
        cfg = config()
        cfg['env']['STRATA_Q4_VERIFY_CAPTURE_SKIP'] = '0'
        with self.assertRaisesRegex(RuntimeError, 'diagnostic env'):
            c.resolve(cfg, 4, 0, 'mtp', 'capture', [])

    def test_missing_spec_duplicate_options_and_ignored_mtp_are_rejected(self):
        cfg = config()
        cfg['args'] += ['--spec', '8']
        with self.assertRaisesRegex(RuntimeError, 'Duplicate'):
            c.resolve(cfg, 4, 0, 'mtp', 'clean', [])
        with self.assertRaisesRegex(RuntimeError, 'ignore MTP'):
            c.resolve(config(1), 1, 0, 'mtp', 'clean', [])
        with self.assertRaisesRegex(RuntimeError, 'drafter expectation'):
            c.resolve(config(4, 0, 'none'), 4, 0, 'mtp', 'clean', [])

    def test_pw2_has_explicit_mtp_and_profiler_scope(self):
        c.resolve(config(4, 2), 4, 2, 'mtp', 'clean', [])
        c.resolve(config(4, 2), 4, 2, 'mtp', 'capture', [])
        with self.assertRaisesRegex(RuntimeError, 'parities'):
            c.resolve(config(4, 2), 4, 2, 'mtp', 'verify', [])
        with self.assertRaisesRegex(RuntimeError, 'PW2 requires'):
            c.resolve(config(4, 2, 'none'), 4, 2, 'none', 'clean', [])

    def test_writer_export_refuses_symlinks_before_changing_any_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            root.chmod(0o700)
            good = root / 'moe-p1-d0-v1-l0-w1-t4.bin'
            good.write_bytes(b'frame')
            good.chmod(0o644)
            link = root / 'moe-p1-d0-v1-l0-w2-t4.bin'
            link.symlink_to(good.name)
            with self.assertRaisesRegex(RuntimeError, 'singly-linked'):
                c.exporter.export(root, os.getuid(), os.getgid(), os.getuid())
            self.assertEqual(good.stat().st_mode & 0o777, 0o644)
            link.unlink()
            result = c.exporter.export(root, os.getuid(), os.getgid(), os.getuid())
            self.assertEqual(result['files'], 1)
            self.assertEqual(good.stat().st_mode & 0o777, 0o600)


if __name__ == '__main__':
    unittest.main()
