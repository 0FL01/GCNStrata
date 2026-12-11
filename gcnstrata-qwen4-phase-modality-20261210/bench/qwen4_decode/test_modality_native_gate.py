#!/usr/bin/env python3
"""CPU boundary tests only: fabricated protocol rows are never hardware evidence."""
import copy
from pathlib import Path
import sys
import unittest
import modality_bank_witness as M
import modality_native_gate as G


def line(kind, row):
    return M.PREFIX + kind + ' ' + ' '.join(str(k) + '=' + str(v) for k, v in row.items())


def bank(layer, generation):
    leaf = M.PHASE if generation % 2 == 0 else M.ORIGINAL
    if layer < 8:
        gu, down, source, offset = 23, 13, 1835008, 1114112
    elif layer < 32:
        gu, down, source, offset = 12, 13, 1900544, 1179648
    else:
        gu, down, source, offset = 13, 14, 2301952, 1441792
    eligible = 8 <= layer < 32
    slot = 2359296 if eligible else source
    active = slot if leaf == M.PHASE else source
    if eligible and leaf == M.PHASE:
        offset = 1572864
    return {'generation': generation, 'leaf': leaf, 'dev': layer // 10, 'layer': layer,
        'experts': 256, 'gu_type': gu, 'down_type': down, 'source_bytes': source,
        'slot_payload_bytes': slot, 'active_payload_bytes': active, 'down_offset': offset,
        'verified_bytes': 256 * active,
        'full_payload_fnv': format(layer + (1000 if eligible and leaf == M.ORIGINAL else 0), '016x')}


def protocol(generations=3):
    rows = [line('PROFILE', {'policy': M.POLICY, 'text_leaf': M.PHASE, 'image_leaf': M.ORIGINAL,
        'signal': 'validated_GENI', 'sticky': 'compatible_prefix', 'transition': 'full_cache_flush',
        'storage': 'resident_rebind', 'owners': 4, 'disk_sessions': 'refused'})]
    for gen in range(generations):
        leaf = M.PHASE if gen % 2 == 0 else M.ORIGINAL
        rows += [line('BANK', bank(layer, gen)) for layer in range(40)]
        rows.append(line('BANKS_COMPLETE', {'policy': M.POLICY, 'generation': gen, 'leaf': leaf,
            'owners': 4, 'layers': 40, 'experts': 10240, 'packed_experts': 6144 if leaf == M.PHASE else 0,
            'storage_extra_bytes': M.EXTRA, 'active_extra_bytes': M.EXTRA if leaf == M.PHASE else 0,
            'verified_bytes': M.TOTAL[leaf], 'full_byte_readback': 1}))
        if gen:
            rows.append(line('TRANSITION', {'policy': M.POLICY, 'generation': gen,
                'from': M.ORIGINAL if leaf == M.PHASE else M.PHASE, 'to': leaf,
                'owners': 4, 'experts': 10240, 'graphs': 'recaptured', 'cache': 'flushed',
                'checkpoints': 1, 'parked': 1, 'ms': '12.5', 'request_prefill_accounted': 1}))
        rows.append(line('REQUEST', {'policy': M.POLICY, 'generation': gen, 'leaf': leaf,
                                    'images': int(leaf == M.ORIGINAL), 'compatible_prefix': 0}))
    return rows


def parse(rows):
    witness = M.Witness()
    for at, raw in enumerate(rows, 1):
        witness.feed(raw, at)
    return witness.result()


class BankBoundaryTests(unittest.TestCase):
    def test_positive_repeated_leaf(self):
        result = parse(protocol(5))
        self.assertEqual(len(result['banks']), 5)
        self.assertEqual(sum(x['experts'] for x in result['banks'][0]), 10240)

    def reject_mutation(self, selector, before, after):
        rows = protocol()
        index = next(i for i, row in enumerate(rows) if selector(row))
        self.assertIn(before, rows[index])
        rows[index] = rows[index].replace(before, after, 1)
        with self.assertRaises(RuntimeError):
            parse(rows)

    def test_wrong_owner(self):
        self.reject_mutation(lambda row: 'BANK generation=0 ' in row and 'layer=10 ' in row, 'dev=1', 'dev=0')

    def test_wrong_original_extent(self):
        self.reject_mutation(lambda row: 'BANK generation=1 ' in row and 'layer=8 ' in row,
                             'active_payload_bytes=1900544', 'active_payload_bytes=2359296')

    def test_wrong_original_down_offset(self):
        self.reject_mutation(lambda row: 'BANK generation=1 ' in row and 'layer=8 ' in row,
                             'down_offset=1179648', 'down_offset=1572864')

    def test_noneligible_format_change(self):
        self.reject_mutation(lambda row: 'BANK generation=0 ' in row and 'layer=0 ' in row, 'gu_type=23', 'gu_type=12')

    def test_incomplete_footer(self):
        rows = protocol()
        del rows[next(i for i, row in enumerate(rows) if 'BANK generation=1 ' in row and 'layer=39 ' in row)]
        with self.assertRaises(RuntimeError):
            parse(rows)

    def test_wrong_total_readback(self):
        self.reject_mutation(lambda row: 'BANKS_COMPLETE ' in row, 'verified_bytes=22968008704', 'verified_bytes=22968008703')

    def test_repeated_leaf_fingerprint_changed(self):
        self.reject_mutation(lambda row: 'BANK generation=2 ' in row and 'layer=8 ' in row,
                             'full_payload_fnv=0000000000000008', 'full_payload_fnv=0000000000000009')

    def test_request_before_recapture(self):
        rows = protocol()
        at = next(i for i, row in enumerate(rows) if 'TRANSITION ' in row)
        rows[at], rows[at + 1] = rows[at + 1], rows[at]
        with self.assertRaises(RuntimeError):
            parse(rows)

    def test_image_on_phase(self):
        self.reject_mutation(lambda row: 'REQUEST ' in row, 'images=0', 'images=1')

    def test_infinite_transition_time(self):
        self.reject_mutation(lambda row: 'TRANSITION ' in row, 'ms=12.5', 'ms=nan')

    def test_duplicate_fields(self):
        rows = protocol()
        rows[1] += ' experts=256'
        with self.assertRaises(RuntimeError):
            parse(rows)


class StopBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2]
        cls.q = G.module('modality_boundary_q', root / 'bench/results/2026-12-08-qwen4-prefill-frontier/qualify.py')

    def receive(self, *, trigger=True, changed=None):
        events = [(1003, 'DONE 0 91 50.0 0.0 cancel 0 0 0 0 0 0 0 0 0 experts_streamed=0\n'),
                  (1004, 'strata serve: prompt 91 tokens = 50.0 ms\n')]
        if changed:
            events[0] = (events[0][0], changed(events[0][1]))
        iterator = iter(events)
        proof = {'generation': 3, 'layer': 0, 'bank_record_ns': 1001, 'sent_ns': 1002} if trigger else {}
        return G.receive_rebind_stop(self.q, lambda: next(iterator), lambda _: None,
            list(range(91)), 32, 'synthetic/rebind-stop', 1000, proof)

    def test_zero_read_cancel_is_explicit(self):
        row = self.receive()
        self.assertEqual((row['read_n'], row['generated'], row['stop']['trigger']), (0, 0, 'resident-rebind'))
        self.assertEqual(row['states'], [])

    def test_missing_trigger_rejected(self):
        with self.assertRaises(RuntimeError):
            self.receive(trigger=False)

    def test_non_cancel_rejected(self):
        with self.assertRaises(RuntimeError):
            self.receive(changed=lambda raw: raw.replace(' cancel ', ' length '))

    def test_streaming_rejected(self):
        with self.assertRaises(RuntimeError):
            self.receive(changed=lambda raw: raw.replace('experts_streamed=0', 'experts_streamed=1'))

    def test_full_read_not_rebind_stop(self):
        with self.assertRaises(RuntimeError):
            self.receive(changed=lambda raw: raw.replace(' 0 experts_streamed=', ' 91 experts_streamed='))


class ClosureBoundaryTests(unittest.TestCase):
    def test_retained_holders_record_terminal_failure(self):
        class Resources:
            def campaign_kfd(self, gpus, timeout):
                self.args = gpus, timeout
                raise RuntimeError('synthetic retained holder')
        resources = Resources()
        result = G.close_resources(resources, Path('/synthetic'), {'lease_plan_sha256': 'pin'}, {'owner': 1})
        self.assertEqual(resources.args, ([0, 1, 2, 3], 20))
        self.assertEqual(result['status'], 'FAIL_MODALITY_NATIVE_CLOSURE')
        self.assertIsNone(result['kfd_after'])
        self.assertIn('synthetic retained holder', result['closure_error'])

    def test_empty_and_same_owner(self):
        class Resources:
            def campaign_kfd(self, gpus, timeout):
                return {'status': 'OWN_DEVICES_EMPTY'}
            def validate_lease(self, *args):
                return {'owner': 1}
        result = G.close_resources(Resources(), Path('/synthetic'), {'lease_plan_sha256': 'pin'}, {'owner': 1})
        self.assertEqual(result, {'kfd_after': {'status': 'OWN_DEVICES_EMPTY'}})

    def test_changed_owner_records_failure(self):
        class Resources:
            def campaign_kfd(self, gpus, timeout):
                return {'status': 'OWN_DEVICES_EMPTY'}
            def validate_lease(self, *args):
                return {'owner': 2}
        result = G.close_resources(Resources(), Path('/synthetic'), {'lease_plan_sha256': 'pin'}, {'owner': 1})
        self.assertEqual(result['status'], 'FAIL_MODALITY_NATIVE_CLOSURE')
        self.assertEqual(result['kfd_after']['status'], 'OWN_DEVICES_EMPTY')


if __name__ == '__main__':
    unittest.main()
