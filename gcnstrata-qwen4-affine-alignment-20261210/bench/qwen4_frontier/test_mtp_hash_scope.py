#!/usr/bin/env python3
"""CPU source/address witnesses, not reconstruction of an unrecorded GPU tape.

No actual input IDs, model access, runtime execution or device allocation.
"""
import hashlib
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
COMPONENTS = ('k', 'v', 'k_scale', 'v_scale')


def simulate(history, final_accept=3, *, read_extra=0, write_offset=0, omit_scale=False):
    """PW0/spec4 witness: prompt320, 32 outputs, accept20/offered33.

    The acceptance ordering is constructed, not inferred from an aggregate
    native counter. Every MTP attention read must follow a current-request
    write to every code/scale component at that cell.
    """
    prompt, cap, window = 320, 32, 32768
    cells = [{key: ('prior', 'same-prefix' if i < prompt - 1 else history, i, key)
              for key in COMPONENTS} for i in range(512)]
    initial_prefix_hash = hashlib.sha256(repr(cells[:prompt - 1]).encode()).hexdigest()
    writes, reads = set(), []
    def write(cell, kind, prefill=False):
        actual = cell if prefill else cell + write_offset
        for key in COMPONENTS:
            if omit_scale and not prefill and key.endswith('scale'):
                continue
            cells[actual][key] = ('current', kind, cell, key)
        writes.add(actual)
    def read(cell):
        for at in range(max(0, cell + 1 - window), cell + 1 + read_extra):
            for key in COMPONENTS:
                if cells[at][key][0] != 'current':
                    raise AssertionError(('read before current write', at, key, cell))
            reads.append((at, tuple(cells[at][key] for key in COMPONENTS)))
    for cell in range(prompt - 1):
        write(cell, 'prefill', True)
    remaining = 20 - final_accept
    acceptance = []
    for _ in range(10):
        a = min(3, remaining); acceptance.append(a); remaining -= a
    assert remaining == 0
    acceptance = [0] + acceptance + [final_accept]
    p, produced = prompt - 1, 0
    for a in acceptance:
        kept = a + 1
        produced += kept
        if produced < cap:
            for cell in range(p, p + kept):
                write(cell, 'catchup')
            anchor = p + a
            read(anchor)
            for j in (1, 2):
                write(anchor + j, 'speculative')
                read(anchor + j)
        p += kept
    assert produced == cap and p == 351 and sum(acceptance) == 20
    prefix = cells[:p]
    return {'L': p, 'accepted': sum(acceptance), 'offered': 33,
            'initial_prefix_hash': initial_prefix_hash,
            'unwritten': [i for i, cell in enumerate(prefix) if cell['k'][0] != 'current'],
            'reads': reads, 'prefix': prefix,
            'raw_hash': hashlib.sha256(repr(prefix).encode()).hexdigest()}


def hash_segments(length, width, heads=2, page=4):
    """Exact source address formula, including the last partial page."""
    return [(((pg * heads + head) * page + a) * width, (e - a) * width)
            for pg in range((length + page - 1) // page) for head in range(heads)
            for a, e in [(0, min(length, (pg + 1) * page) - pg * page)]]


class MtpHashScopeTests(unittest.TestCase):
    def test_bound_source_paths_and_index_expressions(self):
        generate = (ROOT / 'src/program/generate.cpp').read_text()
        mtp = (ROOT / 'src/core/mtp.cpp').read_text()
        header = (ROOT / 'include/strata/core/mtp.hpp').read_text()
        q8 = (ROOT / 'src/kernels/cuda/kv_q8.cu').read_text()
        reader = (ROOT / 'src/kernels/cuda/qsa_decode_attn.cu').read_text()
        window = (ROOT / 'src/kernels/cuda/verify_kernels.cu').read_text()
        coupling = (ROOT / 'include/strata/core/coupled_draft.hpp').read_text()
        session = (ROOT / 'src/core/session.cpp').read_text()
        geometry = (ROOT / 'include/strata/core/geometry.hpp').read_text()
        reset = generate.split('int64_t reread_to = -1;', 1)[1].split('} else if (!from_live)', 1)[0]
        self.assertIn('if (resume == 0)', reset)
        self.assertIn('session_zero', reset)
        self.assertNotIn('mtp.', reset)
        self.assertIn('j < s.qsa_alloc', session)
        self.assertIn('qsa_state_zero(s.qsa_states[s.qsa_ord0 + j]', session)
        self.assertIn('void set_prompt_len(int64_t n) { prompt_len_ = n; }', header)
        self.assertIn('qsa_state_zero(st_, g, nullptr);', mtp)
        self.assertIn('const bool drafted = !use_mtp || eos || produced_n >= max_new ||', generate)
        self.assertIn('if (!mtp_catchup_all()) T = a + 1;', mtp)
        self.assertIn('std::min(max_t_ - 1, max_drafts_)', mtp)
        self.assertIn('for (int j = 1; j < max_steps; ++j)', mtp)
        self.assertIn('put(t, p + t);', mtp)
        self.assertIn('return p + a + j;', coupling)
        self.assertIn('stp[i * 4 + 0] = (int32_t) cell;', mtp)
        self.assertIn('stp[i * 4 + 1] = (int32_t) (cell + 1);', mtp)
        self.assertIn('const int n_kv = st[1];', window)
        self.assertIn('ids[q * stride + j] = start + j;', window)
        self.assertIn('const int n_ids = __ldg(step + kStepWidth);', reader)
        self.assertIn('if (t < n_here)', reader)
        self.assertIn('if (c >= n_here || srow[c] < 0)', reader)
        self.assertIn('for (; c + 4 <= n_here; c += 4)', reader)
        self.assertIn('for (; c < n_here; ++c)', reader)
        self.assertIn('const long long pos = (long long) __ldg(step + kStepPos);', q8)
        self.assertIn('if (t == 0) (is_v ? v_scale : k_scale)[row * groups + g] = sbits;', q8)
        self.assertIn('const int64_t mL = std::min<int64_t>(L, ms.max_cells);', generate)
        self.assertIn('hash_cells(pool, w, 0, mL, h_mtp)', generate)
        self.assertIn('scb = (qs.head_dim / 64) * 2', generate)
        self.assertIn('n_head_kv = 2;', geometry)
        self.assertIn('head_dim = 256;', geometry)
        self.assertIn('s.page_size = 4;', (ROOT / 'include/strata/kernels/qsa.hpp').read_text())

    def test_history_tail_changes_raw_hash_without_any_reader_observing_it(self):
        for final_a, expected in ((0, []), (1, []), (2, [350]), (3, [349, 350])):
            a, b = simulate('A', final_a), simulate('B', final_a)
            self.assertEqual(a['initial_prefix_hash'], b['initial_prefix_hash'])
            self.assertEqual(a['unwritten'], expected)
            self.assertEqual(a['reads'], b['reads'])
            self.assertEqual(a['raw_hash'] == b['raw_hash'], not expected)
            if expected:
                self.assertLess(max(row[0] for row in a['reads']), min(expected))

    def test_read_mask_write_offset_and_scale_faults_are_detected(self):
        for fault in ({'read_extra': 1}, {'write_offset': 1}, {'omit_scale': True}):
            with self.subTest(fault=fault), self.assertRaisesRegex(AssertionError, 'read before current write'):
                simulate('A', **fault)

    def test_hash_prefix_includes_codes_and_scales_but_not_page_padding(self):
        L, heads, page = 351, 2, 4
        total = 0
        for width in (256, 256, 8, 8):
            segments = hash_segments(L, width)
            total += sum(size for _, size in segments)
            for cell in (0, 318, 319, 348, 349, 350, 351, 352):
                for head in range(heads):
                    at = (((cell // page) * heads + head) * page + cell % page) * width
                    included = any(start <= at and at + width <= start + size for start, size in segments)
                    self.assertEqual(included, cell < L)
        self.assertEqual(total, 370656)
        self.assertEqual(2 * (2 * 256 + 2 * 8), 1056)


if __name__ == '__main__':
    unittest.main(verbosity=2)
