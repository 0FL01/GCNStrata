"""Numerical provenance and graph/arena ownership gates for prompt hidden batch."""
import hashlib
import importlib.util
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPEC = importlib.util.spec_from_file_location('mtp_shadow', HERE/'prepare_mtp_hidden_probe.py')
shadow = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(shadow)


class RuntimeHiddenContract(unittest.TestCase):
    def test_qualified_arithmetic_is_byte_identical(self):
        source = (ROOT/'src/kernels/cuda/native_mmvq.cu').read_text()
        header, proof = shadow.generated(source)
        expected = header.replace('// Generated bench-only shadow; never link this into strata.\n#pragma once\n',
                                  '// Source-pinned arithmetic from the qualified NC8 batch probe.\n')
        expected = expected.replace('mtp_hidden_probe_detail', 'qwen4_mtp_hidden_detail')
        runtime = (ROOT/'src/kernels/cuda/qwen4_mtp_hidden.cu').read_text()
        actual = runtime.split('// BEGIN PINNED MTP HIDDEN ARITHMETIC\n', 1)[1].split(
            '// END PINNED MTP HIDDEN ARITHMETIC\n', 1)[0]
        self.assertEqual(actual, expected)
        self.assertEqual(proof['wave_body_sha256'], proof['batch_arithmetic_reversed_sha256'])
        self.assertTrue(proof['quant_body_unchanged'])
        # A one-operator arithmetic mutation cannot pass this identity gate.
        self.assertNotEqual(actual.replace('tmp[j][i] += F::apply', 'tmp[j][i] -= F::apply', 1), expected)

    def test_launch_matches_measured_chain(self):
        source = (ROOT/'src/kernels/cuda/qwen4_mtp_hidden.cu').read_text()
        fn = shadow.declaration(source, 'bool qwen4_mtp_hidden_batch(')
        self.assertLess(fn.index('qwen4_mtp_hidden_batch_spans'), fn.index('<<<'))
        self.assertLess(fn.index('return false;'), fn.index('<<<'))
        self.assertEqual(fn.count('<<<'), 2)
        self.assertIn('quantize_all_rows_kernel<<<kQwen4MtpHiddenValues / 256, 256, 0, cs>>>', fn)
        self.assertIn('batched_nc8_wave_kernel<F, 8, 1, true><<<dim3(4, 512), 256, 0, cs>>>', fn)
        self.assertEqual(fn.count('check();'), 2)
        for forbidden in ('cudaMalloc', 'cudaMemcpy', 'Synchronize', 'Create', 'std::getenv', 'fprintf'):
            self.assertNotIn(forbidden, fn)

    def test_prompt_route_and_original_fallback(self):
        source = (ROOT/'src/core/mtp.cpp').read_text()
        front = shadow.declaration(source, 'bool MtpDrafter::record_front(')
        forward = shadow.declaration(source, 'bool MtpDrafter::record_forward(')
        self.assertIn('prefill_stamps, hidden_capture, !full)', forward)
        self.assertIn('prefill_hidden_batch_, prompt_only, max_t_, prefill_group_', front)
        self.assertLess(front.index('qwen4_mtp_hidden_batch_scope'), front.index('qwen4_mtp_hidden_batch('))
        self.assertIn('for (int c0 = 0; c0 < T * HC; c0 += 8)', front)
        self.assertIn('native_quantize_q8_1(hn_ + (size_t) c0 * N, xq_, (int) N, nc, cs);', front)
        self.assertIn('native_mmvq(wt_fc_hidden, wp_fc_hidden, xq_, h2_ + (size_t) c0 * N, (int) N, (int) N, nc, cs);', front)
        self.assertLess(front.index('qwen4_mtp_hidden_batch('), front.index('add_streams_broadcast'))
        for name in ('capture_round', 'capture_step'):
            fn = shadow.declaration(source, 'bool MtpDrafter::'+name+'(')
            self.assertNotIn('prompt_only', fn)
            self.assertNotIn('hidden_batch', fn)
        h = (ROOT/'include/strata/core/mtp.hpp').read_text()
        self.assertIn('bool prompt_only = false', h)

    def test_private_tail_and_graph_lifetime(self):
        source = (ROOT/'src/core/mtp.cpp').read_text()
        load = shadow.declaration(source, 'bool MtpDrafter::load(')
        carve = shadow.declaration(load, 'auto carve = ')
        self.assertLess(carve.index('dummy_inj_'), carve.index('prefill_hidden_xq_'))
        self.assertEqual(carve[carve.index('prefill_hidden_xq_'):].count('b.take'), 1)
        self.assertIn('? b.take<uint8_t>(strata::kernels::kQwen4MtpHiddenQuantBytes) : nullptr;', carve)
        self.assertIn('native_q8_1_bytes((int) (NH * HD), 8)', carve)
        destructor = shadow.declaration(source, 'MtpDrafter::~MtpDrafter()')
        self.assertLess(destructor.index('cudaGraphExecDestroy'), destructor.index('cudaFree(arena_)'))
        self.assertNotIn('cudaFree(prefill_hidden_xq_)', source)


if __name__ == '__main__':
    unittest.main()
