"""CPU fixtures: never invoke the engine, Docker, SSH or read real weights."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
BENCH = TOOLS / 'nemo_bench'
sys.path.insert(0, str(BENCH))
from snapcache import Cache, engine_options, identity, negotiated

H5 = 'c2fd1d7ac804df54ec06fb0dc3c4aa2d73ee53dd14fef1ab7f7447064fd6214d'
D10 = {'NEMO_MTP': '1', 'NEMO_LOCK_EMBED': '1'}
D9 = dict(D10, NEMO_MICRO='256', NEMO_CHUNK='8192', NEMO_Q8_FAST='2', NEMO_DSA_MQA='4')
for key in ('BALANCE BRANCH CDF CHAIN DSA_FUSE DSA_RADIX DSA_TILE EARLY_HEAD FORK GDP_FUSE '
            'MX_BATCH MX_PLANE PIPE_KV Q8I SPLIT_HEAD TOP1 TOPK WIDE').split():
    D9['NEMO_' + key] = '1'


class Lab(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        shutil.copy(TOOLS / 'lab/env.sh', self.bin)
        self.tree = self.root / 'builds/a/src'
        self.source = self.tree / 'serve/nemo/__main__.py'
        self.source.parent.mkdir(parents=True)
        self.source.write_text(f'QUALIFIED = {D10!r}')
        self.model = self.root / 'mock'
        with self.model.open('wb') as f:
            f.truncate(55168915904)  # sparse file, no model data
        st = self.model.stat()
        self.receipt = self.root / 'weights.json'
        self.receipt.write_text(json.dumps(dict(sha=H5, identity=[st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns])))
        self.out = self.root / 'out'
        self.env = dict(PATH=os.environ['PATH'], STRATA_RD=str(self.root), STRATA_MODEL=str(self.model),
                        STRATA_WEIGHTS_RECEIPT=str(self.receipt), NEMO_RAM_MIB='999', NEMO_LOCK_EMBED='1')

    def source_env(self):
        return subprocess.run(['bash', '-uc', '. "$1" "$2" && env', 'fixture', self.bin / 'env.sh', self.tree],
                              env=self.env, capture_output=True, text=True)

    def test_policies(self):
        for name, policy in [('D9', D9), ('D10', D10)]:
            self.source.write_text(f'QUALIFIED = {policy!r}')
            run = self.source_env()
            self.assertEqual(run.returncode, 0, run.stderr)
            env = dict(line.split('=', 1) for line in run.stdout.splitlines())
            self.assertEqual(env['STRATA_POLICY'], name)
            self.assertEqual(env['STRATA_MODEL_SHA256'], H5)
            self.assertEqual({k:v for k,v in env.items() if k.startswith('NEMO_')},
                             {k:v for k,v in policy.items() if k != 'NEMO_LOCK_EMBED'})

    def test_bad_policy(self):
        for text in (f'QUALIFIED = {D10!r}\nQUALIFIED.clear()', '', 'QUALIFIED =', 'QUALIFIED = {}', f'QUALIFIED = {D10!r}\nQUALIFIED = {D10!r}',
                     f'QUALIFIED = {dict(D9, NEMO_MICRO="128")!r}',
                     f'QUALIFIED = {dict(D10, NEMO_RAM_MIB="1")!r}',
                     f'QUALIFIED = {dict(D10, NEMO_MTP="1; false")!r}'):
            self.source.write_text(text)
            self.assertNotEqual(self.source_env().returncode, 0, text)

    def test_bad_receipt(self):
        self.receipt.write_text(self.receipt.read_text().replace(H5, '0' * 64))
        self.assertNotEqual(self.source_env().returncode, 0)
        self.env.pop('STRATA_WEIGHTS_RECEIPT')
        self.assertNotEqual(self.source_env().returncode, 0)

    def test_pp_failure(self):
        (self.bin / 'ppbench.py').write_text('raise SystemExit(37)')
        run = subprocess.run([BENCH / 'pp', self.out, '8192', '1', 'a', 'nonexistent'], env=self.env)
        self.assertEqual(run.returncode, 37)

    def test_strict_summary(self):
        row = dict(tag='a1.r1', prompt='0', n=44, tokens=2, tps=100, hit_ms=None, miss_ms=1,
                   acc=0, digest=123, prefill_mode='cold')
        valid = json.dumps(row) + '\n'
        for i, text in enumerate(['', 'broken\n'+valid, valid*2, '{}\n', valid.replace('100', 'NaN'), valid.replace('a1.r1','a1.r2'), valid]):
            (self.bin / 'dec2.py').write_text(f'print({text!r}, end="")')
            out = self.root / str(i)
            run = subprocess.run([BENCH / 'ab-decode', out, '0', '2', '1', 'a'], env=self.env, capture_output=True)
            self.assertEqual(run.returncode == 0, text == valid, run.stderr)
            self.assertEqual((out / 'summary.txt').exists(), text == valid)

    def test_plan_options(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(engine_options(self.model), {})
            self.assertIsNone(negotiated(object()))
            for k, v in [('NEMO_DECODE_PLAN', ''), ('NEMO_DECODE_PLAN', 'other'),
                         ('NEMO_PROFILE', 't2'), ('NEMO_STEER', 'unused')]:
                with patch.dict(os.environ, {k: v}), self.assertRaises(ValueError):
                    engine_options(self.model)
            os.environ.update(NEMO_DECODE_PLAN='mi50', STRATA_MODEL_SHA256=H5)
            with self.assertRaises(ValueError):
                engine_options(self.model)
            os.environ['STRATA_WEIGHTS_RECEIPT'] = str(self.receipt)
            options = engine_options(self.model)
            self.assertEqual(options, {'decode_plan': 'mi50'})
            for actual in [None, dict(profile='off'), dict(profile='off', decode_plan='mi50', model_sha256='0'*64)]:
                with self.assertRaises(RuntimeError):
                    negotiated(SimpleNamespace(identity=actual), **options)
            self.model.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                engine_options(self.model)

    def test_layout_namespace(self):
        d12 = SimpleNamespace(identity=dict(profile='off', decode_plan='mi50', model_sha256=H5))
        d13 = SimpleNamespace(identity=dict(d12.identity, weight_layout='h5mx1'))
        with patch.dict(os.environ, {'NEMO_SNAP_ARITH': 'a'*64}, clear=True):
            stock = Cache(self.root, self.model, 'b'*64, 500000)
            os.environ['NEMO_DECODE_PLAN'] = 'mi50'
            fast = Cache(self.root, self.model, 'c'*64, 500000)
            ids = [1, 2]
            self.assertEqual(len({stock.identify(ids), fast.identify(ids, d12), fast.identify(ids, d13)}), 3)
            self.assertEqual(negotiated(d13, 'mi50'), d13.identity)
            with self.assertRaises(RuntimeError):
                fast.identify(ids)
            with self.assertRaises(RuntimeError):
                stock.transfer(d13, ids)

    def test_namespace(self):
        with patch.dict(os.environ, {'STRATA_POLICY':'D10', 'STRATA_MODEL_SHA256':H5}, clear=True):
            def key():
                return Cache(self.root, self.model, 'a'*64, 500000).identify([1, 2])[0]
            self.assertEqual((identity()['chunk'], identity()['micro']), (8192, 256))
            base = key()
            self.assertEqual(base, key())
            for k, v in [('NEMO_MICRO','128'), ('NEMO_CHUNK','1024'), ('STRATA_POLICY','D9'), ('NEMO_RAM_MIB','512')]:
                with patch.dict(os.environ, {k:v}):
                    self.assertNotEqual(base, key())


if __name__ == '__main__':
    unittest.main()
