"""CPU-only boundary/control-flow tests; no native engine, Docker or GPU calls."""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock


spec = importlib.util.spec_from_file_location('capture_dense', Path(__file__).with_name('capture_dense.py'))
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)


def config():
    return {'env': {'STRATA_Q4_HC': '1', 'STRATA_MMQ_QWEN4_RESIDENT': '1'},
            'args': ['--prompt-cache', '0', '--prefill-pipe', '512', '--max-context', '350000',
                     '--kv', 'int8', '--prefill', '4096', '--spec', '4', '--adapt-every', '0', '--pipeline-windows', '0']}


def log_text(t):
    return ''.join('DENSE_CAPTURE device={device} layer={layer} role={role} type={type} pos={pos} '
                   'T={T} K={K} bytes={bytes} file=/dense-capture/'.format(**shape) + name + '\n'
                   for name, shape in d.expected_files(t).items())


def packet(root):
    binary, cfg, fixtures, reference = (root / name for name in ('native', 'cfg.json', 'fixtures.json', 'reference.json'))
    binary.write_bytes(b'CPU MOCK ONLY, NOT AN ELF')
    d.q.dump(cfg, config())
    frozen, rows = {}, []
    for n, _ in d.CASES:
        ids = [i % 97 for i in range(n)]
        frozen[str(n)] = {'ids': ids, 'sha256': d.q.ids_sha(ids)}
        rows.append({'case': 'cold/' + str(n), 'n': n, 'prompt': n, 'read_n': n, 'cap': 32, 'reused': 0,
                     'tokens': [17, 29], 'generated': 2, 'finish': 'stop', 'accept': 1, 'offered': 4,
                     'states': [], 'tail': {'experts_streamed': '0'}, 'input_sha256': frozen[str(n)]['sha256'],
                     'output_sha256': d.q.ids_sha([17, 29])})
    d.q.dump(fixtures, frozen)
    d.q.dump(reference, rows)
    model = root / 'model'; model.mkdir()
    args = argparse.Namespace(binary=str(binary), elf_sha256=d.q.sha(binary), source_commit='0' * 40,
                              config=str(cfg), config_sha256=d.q.sha(cfg), fixtures=str(fixtures),
                              reference=str(reference), reference_sha256=d.q.sha(reference),
                              out=str(root / 'capture'), mount=[str(model)])
    return args, frozen, rows


class CaptureTests(unittest.TestCase):
    def test_finite_bits_size_dtype_and_sha(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'x'
            for dtype, finite, nonfinite in (
                    ('f16', [0, 0x8000, 0x0001, 0x7bff, 0xfbff], [0x7c00, 0xfc00, 0x7e00]),
                    ('bf16', [0, 0x8000, 0x0001, 0x7f7f, 0xff7f], [0x7f80, 0xff80, 0x7fc0])):
                data = struct.pack('<5H', *finite); path.write_bytes(data)
                checked = d.check_payload(path, len(data), dtype)
                self.assertEqual(checked, {'sha256': hashlib.sha256(data).hexdigest(), 'finite_words': 5})
                with self.assertRaisesRegex(RuntimeError, 'exact size'):
                    d.check_payload(path, len(data) + 2, dtype)
                for value in nonfinite:
                    path.write_bytes(struct.pack('<H', value))
                    with self.assertRaisesRegex(RuntimeError, 'Nonfinite'):
                        d.check_payload(path, 2, dtype)
            # The same bits are finite BF16 but nonfinite FP16: do not interchange masks.
            path.write_bytes(struct.pack('<H', 0x7f00))
            d.check_payload(path, 2, 'bf16')
            with self.assertRaisesRegex(RuntimeError, 'Nonfinite'):
                d.check_payload(path, 2, 'f16')

    def test_symlink_hardlink_and_fifo_are_not_payloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); target = root / 'target'; target.write_bytes(b'\0\0')
            link = root / 'link'; link.symlink_to(target)
            with self.assertRaises(OSError):
                d.check_payload(link, 2, 'f16')
            link.unlink(); os.link(target, link)
            with self.assertRaisesRegex(RuntimeError, 'regular file'):
                d.check_payload(link, 2, 'f16')
            link.unlink(); os.mkfifo(link)
            with self.assertRaisesRegex(RuntimeError, 'regular file'):
                d.check_payload(link, 2, 'f16')

    def test_six_log_records_must_match_shape_owner_and_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / 'native.log'
            for t, total in ((2560, 80 << 20), (4096, 128 << 20)):
                original = log_text(t); log.write_text(original)
                self.assertEqual(len(d.capture_lines(log, t)), 6)
                self.assertEqual(sum(x['bytes'] for x in d.expected_files(t).values()), total)
                for corrupt in (original + original.splitlines()[0] + '\n',
                                '\n'.join(original.splitlines()[:-1]) + '\n',
                                original.replace('device=0', 'device=1', 1),
                                original.replace('pos=0', 'pos=1', 1),
                                original.replace('/dense-capture/', '/other/', 1),
                                original.replace('bytes=', 'malformed=', 1)):
                    log.write_text(corrupt)
                    with self.assertRaises(RuntimeError):
                        d.capture_lines(log, t)

    def test_extra_or_missing_capture_file_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); log = root / 'native.log'; log.write_text(log_text(2560))
            data = root / 'data'; data.mkdir()
            for name in d.expected_files(2560):
                (data / name).touch()
            (data / 'unexpected').touch()
            with self.assertRaisesRegex(RuntimeError, 'exactly the six'):
                d.validate_captures(data, log, 2560)
            (data / 'unexpected').unlink(); next(data.iterdir()).unlink()
            with self.assertRaisesRegex(RuntimeError, 'exactly the six'):
                d.validate_captures(data, log, 2560)

    def test_profile_cannot_change_cache_pipe_or_add_observers(self):
        env, args = d.capture_profile(config(), 2560)
        self.assertEqual(args, config()['args'])
        self.assertEqual(env['STRATA_Q4_DENSE_CAPTURE_T'], '2560')
        self.assertFalse(set(env) & set(d.q.STATE_ENV))
        for key in ('--prompt-cache', '--prefill-pipe', '--adapt-every'):
            cfg = config(); cfg['args'][cfg['args'].index(key) + 1] = '1'
            with self.assertRaisesRegex(RuntimeError, 'R1 argument'):
                d.capture_profile(cfg, 2560)
        for key in ('STRATA_STATE_HASH', 'STRATA_MTP_PREFILL_PROFILE', 'STRATA_HC_CAPTURE_DIR', 'ROCBLAS_LAYER'):
            cfg = config(); cfg['env'][key] = '0'
            with self.assertRaisesRegex(RuntimeError, 'observer'):
                d.capture_profile(cfg, 2560)

    def test_reference_mismatch_fails_before_native_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, frozen, rows = packet(Path(tmp))
            rows[0]['input_sha256'] = '1' * 64
            d.q.dump(a.reference, rows); a.reference_sha256 = d.q.sha(a.reference)
            with mock.patch.dict(os.environ, {'QWEN4_LAB_NAME': 'qwen4-prefill-frontier-123'}), \
                    mock.patch.object(d.q, 'Native') as native:
                with self.assertRaisesRegex(RuntimeError, 'matched cache0'):
                    d.run(a)
                native.assert_not_called()
            self.assertFalse(Path(a.out).exists())

    def test_two_shapes_use_fresh_processes_and_only_capture_writable_bind(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, frozen, rows = packet(Path(tmp))
            instances, active = [], []
            class Native:
                def __init__(self, cmd, name, owner, log, timeout):
                    if active:
                        raise AssertionError('previous native process still alive')
                    self.closed = False; self.info = {'prefill_pipe': '512'}
                    self.p = SimpleNamespace(returncode=0)
                    self.owner, self.cmd = owner, cmd
                    instances.append(self); active.append(self)
                    self.t = int(next(x.split('=', 1)[1] for x in cmd if x.startswith('STRATA_Q4_DENSE_CAPTURE_T=')))
                    binds = [cmd[i + 1] for i, x in enumerate(cmd) if x == '-v']
                    writable = [x for x in binds if not x.endswith(':ro')]
                    if len(writable) != 1 or not writable[0].endswith(':/dense-capture:rw'):
                        raise AssertionError('unexpected writable host bind')
                    directory = Path(writable[0].removesuffix(':/dense-capture:rw'))
                    if list(directory.iterdir()):
                        raise AssertionError('capture directory was reused')
                    for file, shape in d.expected_files(self.t).items():
                        with (directory / file).open('xb') as stream:
                            stream.truncate(shape['bytes'])   # sparse finite zeros, labelled CPU fixtures
                    Path(log).write_text(log_text(self.t))
                def ready(self, timeout):
                    pass
                def request(self, ids, cap, ckpt, pipe, case, state, timeout):
                    if cap != 32 or ckpt != 0 or pipe is not None or state:
                        raise AssertionError('request profile changed')
                    if ' pipe=' in d.q.native_request_line(ids, cap, ckpt, pipe):
                        raise AssertionError('request pipe override was sent')
                    self.n = len(ids)
                    return copy.deepcopy(next(row for row in rows if row['case'] == case))
                def close(self, ok):
                    if not ok:
                        raise AssertionError('fixture request failed')
                    self.closed = True; active.remove(self)
            with mock.patch.dict(os.environ, {'QWEN4_LAB_NAME': 'qwen4-prefill-frontier-123'}), \
                    mock.patch.object(d, 'inspect_container', return_value=None), \
                    mock.patch.object(d, 'cleanup_owned') as cleanup, mock.patch.object(d.q, 'Native', Native):
                d.run(a)
                self.assertEqual(cleanup.call_count, 2)
            self.assertEqual([(x.n, x.t, x.closed) for x in instances], [(32768, 2560, True), (65536, 4096, True)])
            self.assertNotEqual(instances[0].owner, instances[1].owner)
            summary = json.loads((Path(a.out) / 'summary.private.json').read_text())
            self.assertEqual(summary['status'], 'PASS')
            self.assertEqual([len(x['files']) for x in summary['captures']], [6, 6])
            self.assertTrue(all(not x['comparison']['committed_state_compared'] for x in summary['captures']))
            self.assertIn('no clean timing claim', summary['identity']['scope'])

    def test_nonzero_exit_after_done_cannot_pass_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, _, rows = packet(Path(tmp))
            class FailedAfterDone:
                def __init__(self, *args):
                    self.info = {'prefill_pipe': '512'}
                    self.p = SimpleNamespace(returncode=7)
                def ready(self, _timeout):
                    pass
                def request(self, *args):
                    return copy.deepcopy(rows[0])
                def close(self, ok):
                    assert ok   # the request passed; the process did not
            with mock.patch.dict(os.environ, {'QWEN4_LAB_NAME': 'qwen4-prefill-frontier-123'}), \
                    mock.patch.object(d, 'inspect_container', return_value=None), \
                    mock.patch.object(d, 'cleanup_owned') as cleanup, \
                    mock.patch.object(d, 'validate_captures') as validate, mock.patch.object(d.q, 'Native', FailedAfterDone):
                with self.assertRaisesRegex(RuntimeError, 'exited nonzero'):
                    d.run(a)
                cleanup.assert_called_once()
                validate.assert_not_called()

    def test_cleanup_cannot_remove_foreign_container(self):
        foreign = {'Id': 'foreign-id', 'Config': {'Labels': {'qwen4.qualification.owner': 'another'}}}
        with mock.patch.object(d, 'inspect_container', return_value=foreign), mock.patch.object(d.subprocess, 'run') as run:
            with self.assertRaisesRegex(RuntimeError, 'foreign container'):
                d.cleanup_owned('selected', 'mine')
            run.assert_not_called()
        owned = {'Id': 'owned-id', 'Config': {'Labels': {'qwen4.qualification.owner': 'mine'}}}
        with mock.patch.object(d, 'inspect_container', side_effect=[owned, None]), \
                mock.patch.object(d.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, '', '')) as run:
            d.cleanup_owned('selected', 'mine')
            self.assertEqual(run.call_args.args[0], ['docker', 'rm', '-f', 'owned-id'])

    def test_inspection_error_is_not_absence(self):
        failure = subprocess.CompletedProcess([], 1, '[]\n', 'permission denied\n')
        with mock.patch.object(d.subprocess, 'run', return_value=failure):
            with self.assertRaisesRegex(RuntimeError, 'absence is not established'):
                d.inspect_container('selected')

    def test_existing_evidence_survives_main_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, _, _ = packet(Path(tmp))
            out = Path(a.out); out.mkdir()
            original = b'{"status":"IMMUTABLE"}\n'
            (out / 'summary.private.json').write_bytes(original)
            (out / 'identity.private.json').write_text('{}')
            argv = ['capture_dense.py']
            for key, value in vars(a).items():
                for item in value if isinstance(value, list) else [value]:
                    argv += ['--' + key.replace('_', '-'), item]
            with mock.patch.object(d.sys, 'argv', argv), mock.patch.object(d.signal, 'signal'), \
                    mock.patch.dict(os.environ, {'QWEN4_LAB_NAME': 'qwen4-prefill-frontier-123'}):
                self.assertEqual(d.main(), 1)
            self.assertEqual((out / 'summary.private.json').read_bytes(), original)
            self.assertFalse((out / 'failure.private.json').exists())


if __name__ == '__main__':
    unittest.main()
