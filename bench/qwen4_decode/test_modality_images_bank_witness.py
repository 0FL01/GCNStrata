#!/usr/bin/env python3
"""Synthetic CPU protocol tests; these rows are not runtime evidence."""
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import modality_images_bank_witness as I
from test_modality_native_gate import line, protocol


def admission(source='cgroup'):
    floor = (2 << 30) + (437 << 20)
    available = 34644951040 + floor
    charged, credit = 16 << 30, (0 if source == 'meminfo' else 2 << 30)
    return line('HOST_IMAGES_ADMISSION', {
        'bytes': 34644951040, 'original_bytes': 20149436416, 'extra_phase_bytes': 14495514624,
        'available_bytes': available, 'floor_bytes': floor, 'memory_source': source,
        'limit_bytes': available + charged - credit, 'charged_bytes': charged, 'reclaimable_bytes': credit,
        'baseline_rss_mib': 2048, 'baseline_peak_rss_mib': 2485, 'peak_reserve_mib': 437,
        'cgroup_strict': 1, 'gpu_extra_bytes': 0})


def fixture(generations=3, source='cgroup'):
    """Use the frozen bank fixture; insert new rows in C++ emission order."""
    rows = []
    for row in protocol(generations):
        kind = row.split()[0].removeprefix(I.PREFIX)
        values = dict(word.split('=') for word in row.split()[1:])
        gen = int(values.get('generation', 0))
        rows.append(row)
        if kind == 'PROFILE':
            rows.append(admission(source))
        elif kind == 'BANK' and gen and int(values['layer']) % 10 == 9:
            dev = int(values['dev'])
            rows.append(line('REBIND_OWNER', {
                'generation': gen, 'dev': dev, 'leaf': values['leaf'], 'experts': 2560,
                'immutable_source': 1, 'cached_digest_proven_by_memcmp': 1,
                'full_byte_readback': 1, 'host_ms': f'{9 + dev}.123456'}))
        elif kind == 'BANKS_COMPLETE' and not gen:
            rows.append(line('HOST_IMAGES_COMPLETE', {
                'owners': 4, 'layers': 40, 'experts': 10240, 'bytes': 34644951040,
                'original_bytes': 20149436416, 'extra_phase_bytes': 14495514624,
                'readonly': 1, 'fixed_slot_map': 1, 'phase_full_readback': 1,
                'original_source_equal': 1, 'gpu_extra_bytes': 0, 'rss_mib': 36000,
                'peak_rss_mib': 36017, 'swap_mib': 0, 'startup_ms': '100000.123456'}))
        elif kind == 'BANKS_COMPLETE':
            rows.append(line('HOST_IMAGES_MEMORY', {
                'generation': gen, 'bytes': 34644951040, 'rss_mib': 36000 - gen,
                'peak_rss_mib': 36017 + gen, 'swap_mib': gen, 'gpu_extra_bytes': 0,
                'owners_joined': 4}))
    return rows


def select(rows, kind, **exact):
    return next(i for i, row in enumerate(rows) if row.startswith(I.PREFIX + kind + ' ') and
                all(f'{key}={value}' in row.split() for key, value in exact.items()))


def parse(rows):
    return I.parse('\n'.join(rows))


class ImmutableImageWitnessTests(unittest.TestCase):
    def test_exact_five_generations_and_stream_events(self):
        rows = ['ordinary stderr'] + fixture(5)
        seen = []
        witness = I.Witness()
        for ordinal, row in enumerate(rows, 1):
            event = witness.feed(row + '\r\n', ordinal * 100)
            if event:
                self.assertEqual(event['at'], ordinal * 100)
                seen.append(event['kind'])
        result = witness.result()
        self.assertEqual(result['implementation'], I.IMPLEMENTATION)
        self.assertEqual(result['host_images']['complete']['bytes'], 34644951040)
        self.assertEqual([x['swap_mib'] for x in result['host_images']['memory']], [1, 2, 3, 4])
        self.assertEqual(list(result['rebind_owners']), [1, 2, 3, 4])
        self.assertTrue(all([x['dev'] for x in owner] == [0, 1, 2, 3]
                            for owner in result['rebind_owners'].values()))
        self.assertEqual((seen.count('bank'), seen.count('rebind_owner')), (200, 16))
        self.assertEqual(seen[:2], ['profile', 'host_admission'])
        self.assertEqual(seen[-4:], ['complete', 'host_memory', 'transition', 'request'])
        self.assertEqual(parse(rows)['host_images']['admission']['at'], 3)

    def test_startup_only_all_memory_sources_and_exact_fit(self):
        for source in ('meminfo', 'cgroup', 'flag'):
            with self.subTest(source=source):
                rows = fixture(1, source=source)
                del rows[select(rows, 'REQUEST')]
                result = parse(rows)
                self.assertEqual(result['host_images']['admission']['memory_source'], source)
                self.assertEqual(result['requests'], [])
                self.assertEqual(result['rebind_owners'], {})

    def test_fresh_image_first_then_sticky_text(self):
        rows = fixture(2)
        del rows[select(rows, 'REQUEST', generation=0)]
        original = select(rows, 'REQUEST', generation=1)
        rows.append(rows[original].replace('images=1 compatible_prefix=0', 'images=0 compatible_prefix=1'))
        result = parse(rows)
        self.assertEqual([x['images'] for x in result['requests']], [1, 0])

    def reject_field(self, kind, before, after, reason, **exact):
        rows = fixture()
        at = select(rows, kind, **exact)
        self.assertIn(before, rows[at].split())
        rows[at] = ' '.join(after if field == before else field for field in rows[at].split())
        with self.assertRaisesRegex(RuntimeError, reason):
            parse(rows)

    def test_predecessor_cannot_pass_by_omitting_host_rows(self):
        old = I.B.Witness()
        for row in protocol():
            old.feed(row)
        self.assertEqual(len(old.result()['complete']), 3)
        with self.assertRaisesRegex(RuntimeError, 'before immutable-image RAM admission'):
            parse(protocol())
        with patch.object(I, 'BASE_WITNESS_SHA256', '0' * 64):
            with self.assertRaisesRegex(RuntimeError, 'frozen base witness SHA-256'):
                I.Witness()

    def test_admission_rejects_bad_values(self):
        rows = fixture()
        at = select(rows, 'HOST_IMAGES_ADMISSION')
        raw = rows[at]
        # One byte short, with the charge equation still internally consistent.
        for key in ('available_bytes', 'limit_bytes'):
            field = next(x for x in raw.split() if x.startswith(f'{key}='))
            raw = raw.replace(field, f'{key}={int(field.split("=")[1]) - 1}')
        rows[at] = raw
        with self.assertRaisesRegex(RuntimeError, 'exceed effective RAM'):
            parse(rows)
        for before, after, reason in (
                ('bytes=34644951040', 'bytes=34644951039', 'payload/alias inventory'),
                ('cgroup_strict=1', 'cgroup_strict=0', 'strict cgroup admission'),
                ('memory_source=cgroup', 'memory_source=meminfo', 'already includes reclaimable'),
                ('memory_source=cgroup', 'memory_source=unknown', 'strict cgroup admission'),
                ('gpu_extra_bytes=0', 'gpu_extra_bytes=1', 'zero extra VRAM'),
                ('baseline_rss_mib=2048', 'baseline_rss_mib=0', 'startup RSS/peak'),
                ('peak_reserve_mib=437', 'peak_reserve_mib=436', 'startup RSS/peak'),
                ('reclaimable_bytes=2147483648', 'reclaimable_bytes=17179869185', 'does not recompute'),
                ('reclaimable_bytes=2147483648', 'reclaimable_bytes=2147483647', 'does not recompute')):
            with self.subTest(field=after):
                self.reject_field('HOST_IMAGES_ADMISSION', before, after, reason)

    def test_seal_requires_actual_readonly_fixed_owned_images(self):
        for field in ('readonly', 'fixed_slot_map', 'phase_full_readback', 'original_source_equal'):
            with self.subTest(field=field):
                self.reject_field('HOST_IMAGES_COMPLETE', field + '=1', field + '=0', 'provenance is incomplete')
        self.reject_field('HOST_IMAGES_COMPLETE', 'extra_phase_bytes=14495514624',
                          'extra_phase_bytes=2818572288', 'identity census')
        self.reject_field('HOST_IMAGES_COMPLETE', 'rss_mib=36000', 'rss_mib=0', 'actual process RSS')
        for value in ('0', '-1', 'NaN', 'inf', 'n/a', '100_000.0'):
            with self.subTest(startup_ms=value):
                self.reject_field('HOST_IMAGES_COMPLETE', 'startup_ms=100000.123456',
                                  f'startup_ms={value}', 'finite positive host duration')

    def test_owner_requires_full_memcmp_and_time_inside_transition(self):
        for field in ('immutable_source', 'cached_digest_proven_by_memcmp', 'full_byte_readback'):
            with self.subTest(field=field):
                self.reject_field('REBIND_OWNER', field + '=1', field + '=0', 'actual full memcmp')
        self.reject_field('REBIND_OWNER', 'generation=1', 'generation=0', 'outside a fresh transition')
        self.reject_field('REBIND_OWNER', 'dev=0', 'dev=1', 'canonical ten')
        self.reject_field('REBIND_OWNER', 'experts=2560', 'experts=2559', 'canonical ten')
        self.reject_field('REBIND_OWNER', f'leaf={I.ORIGINAL}', f'leaf={I.PHASE}', 'canonical ten')
        self.reject_field('REBIND_OWNER', 'host_ms=9.123456', 'host_ms=12.500001', 'duration omits')
        self.reject_field('REBIND_OWNER', 'host_ms=9.123456', 'host_ms=inf', 'finite positive host duration')

    def test_memory_requires_join_and_consistent_process_samples(self):
        for before, after, reason in (
                ('owners_joined=4', 'owners_joined=3', 'memory/owner join'),
                ('generation=1', 'generation=0', 'memory/owner join'),
                ('peak_rss_mib=36018', 'peak_rss_mib=36016', 'process peak RSS regressed'),
                ('peak_rss_mib=36018', 'peak_rss_mib=35998', 'actual process RSS'),
                ('gpu_extra_bytes=0', 'gpu_extra_bytes=1', 'added GPU allocation'),
                ('swap_mib=1', 'swap_mib=-1', 'noncanonical unsigned'),
                ('swap_mib=1', 'swap_mib=18446744073709551616', 'unsigned 64-bit')):
            with self.subTest(field=after):
                self.reject_field('HOST_IMAGES_MEMORY', before, after, reason, generation=1)

    def test_missing_and_duplicate_rows(self):
        for kind, reason, keys in (
                ('HOST_IMAGES_ADMISSION', 'before immutable-image RAM admission', {}),
                ('HOST_IMAGES_COMPLETE', 'before immutable host image sealing', {}),
                ('REBIND_OWNER', 'prior joined-owner proof', {'generation': 1, 'dev': 0}),
                ('REBIND_OWNER', 'footer precedes four', {'generation': 1, 'dev': 3}),
                ('HOST_IMAGES_MEMORY', 'lacks exact host-memory', {'generation': 1}),
                ('REQUEST', 'triggering request', {'generation': 2})):
            with self.subTest(missing=kind, **keys):
                rows = fixture()
                del rows[select(rows, kind, **keys)]
                with self.assertRaisesRegex(RuntimeError, reason):
                    parse(rows)
        for kind in ('HOST_IMAGES_ADMISSION', 'HOST_IMAGES_COMPLETE', 'REBIND_OWNER', 'HOST_IMAGES_MEMORY'):
            with self.subTest(duplicate=kind):
                rows = fixture()
                at = select(rows, kind)
                rows.insert(at, rows[at])
                with self.assertRaises(RuntimeError):
                    parse(rows)

    def test_rejects_malformed_and_unknown_host_records(self):
        for extra, reason in ((' readonly=1', 'additional or duplicate field'),
                              (' extra=0', 'additional or duplicate field'),
                              (' readonly==1', 'malformed field')):
            with self.subTest(extra=extra):
                rows = fixture()
                rows[select(rows, 'HOST_IMAGES_COMPLETE')] += extra
                with self.assertRaisesRegex(RuntimeError, reason):
                    parse(rows)
        with self.assertRaisesRegex(RuntimeError, 'unknown record'):
            parse(fixture() + [I.PREFIX + 'HOST_IMAGES_EXTRA fake=1'])

    def test_move_rows_out_of_order(self):
        for kind, earlier, reason in (
                ('HOST_IMAGES_ADMISSION', 'PROFILE', 'before policy declaration'),
                ('HOST_IMAGES_COMPLETE', 'BANKS_COMPLETE', 'before full initial phase bank'),
                ('REBIND_OWNER', 'BANK', 'canonical ten'),
                ('HOST_IMAGES_MEMORY', 'BANKS_COMPLETE', 'memory/owner join'),
                ('REQUEST', 'TRANSITION', 'request generation/identity')):
            with self.subTest(kind=kind):
                rows = fixture()
                if kind in ('REBIND_OWNER', 'HOST_IMAGES_MEMORY', 'REQUEST'):
                    moved = rows.pop(select(rows, kind, generation=1))
                    at = select(rows, earlier, generation=1)
                else:
                    moved = rows.pop(select(rows, kind))
                    at = select(rows, earlier)
                rows.insert(at, moved)
                with self.assertRaisesRegex(RuntimeError, reason):
                    parse(rows)
        rows = fixture()
        del rows[select(rows, 'REQUEST', generation=1)]
        with self.assertRaisesRegex(RuntimeError, 'before prior host seal/transition/request'):
            parse(rows)

    def test_retains_frozen_bank_and_trigger_contracts(self):
        self.reject_field('BANK', 'full_payload_fnv=0000000000000008',
                          'full_payload_fnv=000000000000000a', 'repeated leaf', generation=2, layer=8)
        self.reject_field('TRANSITION', 'ms=12.5', 'ms=bad', 'malformed base record number')
        self.reject_field('REQUEST', 'compatible_prefix=0', 'compatible_prefix=1',
                          'triggering image/prefix decision', generation=2)
        rows = fixture()
        at = select(rows, 'REQUEST', generation=1)
        rows[at] = rows[at].replace('images=1 compatible_prefix=0', 'images=0 compatible_prefix=1')
        with self.assertRaisesRegex(RuntimeError, 'triggering image/prefix decision'):
            parse(rows)

    def test_cli_outputs_json_or_nonzero_without_partial_json(self):
        command = [sys.executable, str(Path(I.__file__).resolve()), '-']
        for rows, succeeds in ((fixture(2), True), (protocol(2), False)):
            proc = subprocess.run(command, input='\n'.join(rows), text=True, capture_output=True, check=False)
            if succeeds:
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(json.loads(proc.stdout)['implementation'], I.IMPLEMENTATION)
            else:
                self.assertEqual(proc.returncode, 1)
                self.assertEqual(proc.stdout, '')
                self.assertIn('before immutable-image RAM admission', proc.stderr)


if __name__ == '__main__':
    unittest.main()
