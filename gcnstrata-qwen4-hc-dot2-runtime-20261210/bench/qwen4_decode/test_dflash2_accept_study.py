#!/usr/bin/env python3
"""CPU rejection tests for the private study format and independent selector."""
import ctypes
import importlib.util
from pathlib import Path
import struct
import json
import subprocess
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('study', HERE / 'dflash2_accept_study.py')
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)
study.load_numpy()
np = study.np


def fixture():
    header = study.HEADER.pack(b'DF2STDY1', 1, 1, 8, 2048, 256, 64, 3, 2, 248320, 10, 18)
    truth = np.arange(10, 18, dtype='<i4')
    ids = np.tile(np.arange(64, dtype='<i4'), (7, 1))
    logits = np.tile(-np.arange(64, dtype='<f4'), (7, 1))
    rank = truth[1:] + 1
    arrays = (truth, truth[1:], ids[:, :16], logits[:, :16], rank, ids, logits,
              np.zeros((8, 2048), dtype='<f4'), np.zeros((7, 256), dtype='<f4'), np.ones((3, 5), dtype='<f8'))
    # Ensure every ordinary token belongs to top16; last two intentionally differ from gold.
    arrays = list(arrays)
    arrays[1] = np.minimum(truth[1:], 15).astype('<i4')
    return header + struct.pack('<Q', 10) + b''.join(x.tobytes() for x in arrays)


def refinement_fixture(frozen=1):
    raw = fixture()
    header = bytearray(raw[:study.HEADER.size])
    header[:8] = b'DF2RFIN1'
    body = raw[study.HEADER.size:]
    # Extra header count and a copy of first-pass proposals after the final proposals.
    return bytes(header) + struct.pack('<I', frozen) + body[:68] + body[40:68] + body[68:]


class StudyTest(unittest.TestCase):
    def read(self, raw):
        with tempfile.TemporaryDirectory(prefix='dflash-study-test-') as tmp:
            path = Path(tmp) / 'fixture.bin'
            path.write_bytes(raw)
            return study.read_study(path)

    def test_valid_record(self):
        result = self.read(fixture())
        self.assertEqual(result['count'], 1)
        self.assertEqual(result['records'][0]['position'], 10)

    def test_truncated(self):
        for cut in (1, 7, 64, 8192):
            with self.subTest(cut=cut), self.assertRaises(RuntimeError):
                self.read(fixture()[:-cut])

    def test_refinement_valid(self):
        for frozen in (0, 1, 2):
            result = self.read(refinement_fixture(frozen))
            self.assertEqual(result['frozen'], frozen)
            self.assertTrue(result['refinement'])

    def test_refinement_bad_count(self):
        with self.assertRaises(RuntimeError):
            self.read(refinement_fixture(3))

    def test_refinement_missing_header(self):
        with self.assertRaises(RuntimeError):
            self.read(refinement_fixture()[:study.HEADER.size + 3])

    def test_refinement_frozen_identity(self):
        raw = bytearray(refinement_fixture())
        first = study.HEADER.size + 4 + 68
        struct.pack_into('<i', raw, first, 99)
        with self.assertRaises(RuntimeError):
            self.read(raw)

    def test_refinement_frozen_need_not_be_in_new_head(self):
        raw = bytearray(refinement_fixture())
        record = study.HEADER.size + 4
        struct.pack_into('<i', raw, record + 40, 99)
        struct.pack_into('<i', raw, record + 68, 99)
        self.assertEqual(self.read(raw)['records'][0]['tokens'][0], 99)

    def test_refinement_unfrozen_must_be_in_new_head(self):
        raw = bytearray(refinement_fixture())
        struct.pack_into('<i', raw, study.HEADER.size + 4 + 44, 99)
        with self.assertRaises(RuntimeError):
            self.read(raw)

    def test_refinement_baseline_first_pass_identity(self):
        raw = bytearray(refinement_fixture(0))
        struct.pack_into('<i', raw, study.HEADER.size + 4 + 68, 99)
        with self.assertRaises(RuntimeError):
            self.read(raw)

    def test_trailing(self):
        with self.assertRaises(RuntimeError):
            self.read(fixture() + b'\0')

    def test_wrong_position(self):
        raw = bytearray(fixture())
        struct.pack_into('<Q', raw, study.HEADER.size, 11)
        with self.assertRaises(RuntimeError):
            self.read(raw)

    def test_bad_gold_rank(self):
        raw = bytearray(fixture())
        offset = study.HEADER.size + 8 + 8 * 4 + 7 * 4 + 7 * 16 * 8
        struct.pack_into('<i', raw, offset, 1)
        with self.assertRaises(RuntimeError):
            self.read(raw)

    def test_bad_top16_identity(self):
        raw = bytearray(fixture())
        offset = study.HEADER.size + 8 + 8 * 4 + 7 * 4
        struct.pack_into('<i', raw, offset, 100)
        with self.assertRaises(RuntimeError):
            self.read(raw)

    def test_nonfinite(self):
        raw = bytearray(fixture())
        struct.pack_into('<d', raw, len(raw) - 8, float('nan'))
        with self.assertRaises(RuntimeError):
            self.read(raw)

    def test_selector_fmaf_reference(self):
        rng = np.random.default_rng(817)
        projected, predecessor = rng.standard_normal((2, 256), dtype=np.float32)
        successors = rng.standard_normal((64, 256), dtype=np.float32)
        unary = rng.standard_normal(64, dtype=np.float32)
        actual = study.selector_scores(projected, predecessor, successors, unary)
        libm = ctypes.CDLL('libm.so.6')
        fmaf = libm.fmaf
        fmaf.argtypes = (ctypes.c_float, ctypes.c_float, ctypes.c_float)
        fmaf.restype = ctypes.c_float
        ps = (projected * predecessor).astype(np.float32)
        reference = []
        for row, base in zip(successors, unary):
            acc = 0.
            for x, y in zip(ps, row):
                acc = fmaf(float(x), float(y), acc)
            reference.append(np.float32(np.float32(acc) + base))
        np.testing.assert_array_equal(actual.view(np.uint32), np.asarray(reference, dtype=np.float32).view(np.uint32))

    def test_teacher_forced_prefix_invariant(self):
        # Altering tokens after the first failure cannot increase the accepted prefix.
        truth = np.arange(8)
        native = np.array([1, 2, 99, 20, 21, 22, 23])
        teacher = np.array([1, 2, 99, 4, 5, 6, 7])
        self.assertEqual(study.prefix(native, truth), 2)
        self.assertEqual(study.prefix(teacher, truth), 2)

    def test_installed_lock_descriptors_required(self):
        with self.assertRaises(RuntimeError):
            study.inherited_locks([{'fd': 3, 'path': '/tmp/a'}, {'fd': 4, 'path': '/tmp/b'}])

    def test_cleanup_foreign_container_refused(self):
        info = {'Name': '/qwen4-prefill-frontier-test', 'Id': 'a' * 64,
                'Config': {'Labels': {'qwen4.prefill.frontier': 'owned',
                    'qwen4.dflash2.study.owner': 'other', 'qwen4.qualification.owner': 'other'}}}
        reply = subprocess.CompletedProcess([], 0, json.dumps([info]), '')
        with mock.patch.object(study.subprocess, 'run', return_value=reply) as run:
            with self.assertRaises(RuntimeError):
                study.stop_owned('qwen4-prefill-frontier-test', 'mine')
            self.assertEqual(run.call_count, 1)

    def test_cleanup_absent_container(self):
        reply = subprocess.CompletedProcess([], 1, '', 'Error: No such object: qwen4-prefill-frontier-test')
        with mock.patch.object(study.subprocess, 'run', return_value=reply) as run:
            self.assertEqual(study.stop_owned('qwen4-prefill-frontier-test', 'mine')['status'], 'ABSENT')
            self.assertEqual(run.call_count, 1)


    def test_cleanup_lowercase_docker_error(self):
        reply = subprocess.CompletedProcess([], 1, '[]\n', 'error: no such object: qwen4-prefill-frontier-test')
        with mock.patch.object(study.subprocess, 'run', return_value=reply) as run:
            self.assertEqual(study.stop_owned('qwen4-prefill-frontier-test', 'mine')['status'], 'ABSENT')
            self.assertEqual(run.call_count, 1)


if __name__ == '__main__':
    unittest.main()
