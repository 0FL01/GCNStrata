#!/usr/bin/env python3
"""CPU-only failure and protocol tests. No subprocess, Docker or GPU jobs."""
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('canonical_driver_tested', HERE / 'cross_split_driver.py')
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)
c, q = d.c, d.q
REAL_NATIVE = d.Native


def h(value):
    return hashlib.sha256(str(value).encode()).hexdigest()[:16]


def record(prefix, values):
    return prefix + ' '.join(f'{key}={value}' for key, value in values.items())


def protocol(ids, cap=32, case='cold/32768', split=c.OLD_SPLIT, canonical=True,
             reused=0, generated=None, stop=None, reverse=False, events=()):
    n = len(ids)
    generated = (0 if stop == 'prefill' else 12 if stop == 'decode' else min(cap, 16)) if generated is None else generated
    tokens = [100 + i for i in range(generated)]
    frontier = n - 1 + generated
    read_n = 512 if stop == 'prefill' else n - reused
    signature = (c.ids_sha(ids), frontier)
    lines = list(events)
    if reused:
        lines.append(f'RESUME {reused}')
    if stop == 'prefill':
        lines.append('PP 512 65536')
    lines.extend('T ' + str(x) for x in tokens)
    if stop != 'prefill':
        for owner in c.owner_map(split):
            physical = int(owner['owner'])
            local = [r['layer'] for r in c.gdn_records(split) if r['owner'] == owner['owner']]
            owner = {**owner, 'block_pos': h(('block', physical, signature)),
                     'residual': h(('residual', physical, signature, split if physical == 2 else 'same'))}
            state = {key: h((key, physical, signature)) for key in c.COMMITTED + c.RAW_STATE}
            state.update(L=str(frontier), gdn=h(('gdn', local, signature)), ple_prev='101,102',
                         mtp=c.SEED if physical < 3 else h(('mtp-full', signature)))
            lines += [record(c.OWNER_PREFIX, owner), record(c.STATE_PREFIX, state)]
            if canonical:
                lines += [record(c.LAYER_PREFIX, {**r, 'L': str(frontier), 'hash': h(('gdn-layer', r['layer'], signature))})
                          for r in c.gdn_records(split) if r['owner'] == owner['owner']]
        if canonical:
            lines.append(record(c.COMPLETE_PREFIX, {'version': '1', 'owners': '4', 'rows': '30', 'L': str(frontier)}))
    finish = 'cancel' if stop else 'length' if generated == cap else 'stop'
    accepted, offered = (0, 0) if not generated else (generated // 2, generated + 2)
    done = (f'DONE {generated} {n} 100.0 50.0 {finish} {accepted} {offered} {reused} '
            f'{generated * 80} {generated * 80} 0 0 0.0 {read_n} 0 chunk={min(n, 4096)} experts_streamed=0')
    read_text = f'{read_n} of {n - reused}' if stop == 'prefill' else str(read_n)
    summary = f'strata serve: prompt {n} tokens = {reused} reused + {read_text} read in 100 ms'
    lines += [summary, done] if reverse else [done, summary]
    return lines


def read(lines, ids, cap=32, case='cold/32768', split=c.OLD_SPLIT, canonical=True, stop=None):
    it = iter(lines)
    clock = 1000000000
    sent = []
    def take():
        nonlocal clock
        clock += 1000000
        try:
            return clock, next(it)
        except StopIteration:
            raise RuntimeError('native EOF before completion') from None
    result = c.receive(take, sent.append, ids, cap, case, split, canonical, stop=stop, started=1000000000)
    return result, sent


def parsed(ids=None, **kwargs):
    ids = list(range(256)) if ids is None else ids
    return read(protocol(ids, **kwargs), ids, **{key: value for key, value in kwargs.items()
                  if key in ('cap', 'case', 'split', 'canonical', 'stop')})[0]


def startup(split=c.OLD_SPLIT):
    info = {'context': '350000', 'kv': 'int8', 'expert_slots': '10240', 'prefill_stages': '4',
            'prefill_cap': '4096', 'prefill_pipe': '512', 'expert_slots_primary': '2560',
            'spec': '4', 'lookup': '0', 'kv_resident': '0', 'pcie_frac': '0.00'}
    lines = [record('INFO ', info), 'READY 350000 stop',
             'strata generate: expert cache 2560 slots, 4.41 GiB of VRAM; policy is',
             'strata generate: pre-filled 2560 of 2560 slots from the profile in 2.2 s (2130 MB/s); slot 0 verified']
    for owner in c.owner_map(split)[1:]:
        low, high = map(int, owner['layers'].split(':'))
        slots = (high - low) * 256
        lines.append(f"strata generate: layer split: CUDA{owner['owner']} runs layers {low}-{high - 1}, "
                     f'expert cache {slots} slots (4.53 GiB), {slots} of its {slots} profiled pairs; slot 0 verified')
    return lines


def read_startup(lines, split=c.OLD_SPLIT):
    native = object.__new__(REAL_NATIVE)
    native.info = {}
    iterator = iter(lines)
    def take(until):
        try:
            return 1, next(iterator)
        except StopIteration:
            raise RuntimeError('native EOF before READY coverage') from None
    native.take = take
    return native.ready_declared(split)


def snapshot(split, reused):
    lines = []
    for owner in c.owner_map(split):
        lines.append(record('strata serve: PP4_SNAPSHOT_VERIFY ', {'layers': owner['layers'], 'tokens': str(reused),
                            'readback': 'ok', 'draft': '1' if owner['owner'] == '3' else '0'}))
    lines.append(record('strata serve: SNAPSHOT_VERIFY ', {'draft': h('draft-page-image'), 'cells': str((reused + 3) // 4 * 4),
                        'mode': '0', 'source': 'ram', 'resident': '65536'}))
    return lines


class ProtocolTests(unittest.TestCase):
    def test_full_mapping_and_cross_split_parity(self):
        self.assertEqual(c.qsa_sets(c.OLD_SPLIT), [[3, 7], [11, 15, 19], [23, 27], [31, 35, 39]])
        self.assertEqual(c.qsa_sets(c.OLD_SPLIT), c.qsa_sets(c.NEW_SPLIT))
        for split in c.SPLITS:
            rows = c.gdn_records(split)
            self.assertEqual([int(row['ordinal']) for row in rows], list(range(30)))
            self.assertEqual(sum(int(row['bytes']) for row in rows), 65863680)
        old, new = parsed(), parsed(split=c.NEW_SPLIT)
        self.assertNotEqual(old['states'][2]['state']['gdn'], new['states'][2]['state']['gdn'])
        self.assertTrue(c.compare(old, new)['canonical_gdn_compared'])
        q.check_states(old, True)
        with self.assertRaisesRegex(RuntimeError, 'PP4 layer map'):
            q.check_states(new, True)
        for bad in ('10,20,32', '9,20,30', '10,20', '', None):
            with self.subTest(bad=bad), self.assertRaises(RuntimeError):
                c.owner_map(bad)

    def test_both_stream_completion_orders_and_observer_neutrality(self):
        for split in c.SPLITS:
            for canonical in (False, True):
                a = parsed(split=split, canonical=canonical)
                b = parsed(split=split, canonical=canonical, reverse=True)
                self.assertTrue(c.compare(a, b)['logical_state_compared'])
            self.assertTrue(c.compare(parsed(split=split, canonical=False), parsed(split=split))['raw_mtp_compared'])

    def test_reject_incomplete_malformed_or_out_of_order_protocol(self):
        ids = list(range(256))
        good = protocol(ids)
        candidates = []
        for prefix in ('DONE ', 'strata serve: prompt ', c.OWNER_PREFIX, c.STATE_PREFIX, c.LAYER_PREFIX, c.COMPLETE_PREFIX):
            at = next(i for i, line in enumerate(good) if line.startswith(prefix))
            candidates.append((f'missing {prefix}', good[:at] + good[at + 1:]))
        at = next(i for i, line in enumerate(good) if line.startswith(c.LAYER_PREFIX))
        for name, replacement in (('wrong ordinal', 'ordinal=1'), ('wrong bytes', 'bytes=2195455'),
                                  ('wrong layer', 'layer=1'), ('wrong owner', 'owner=2'), ('wrong frontier', 'L=1')):
            key = replacement.split('=')[0]
            line = ' '.join(replacement if token.startswith(key + '=') else token for token in good[at].split())
            candidates.append((name, good[:at] + [line] + good[at + 1:]))
        candidates += [('duplicate row', good[:at] + [good[at]] + good[at:]),
                       ('duplicate field', good[:at] + [good[at] + ' bytes=2195456'] + good[at + 1:]),
                       ('short hash', [line.replace('hash=' + line.split('hash=')[-1], 'hash=1234')
                                       if line.startswith(c.LAYER_PREFIX) else line for line in good]),
                       ('early complete', [good[-3]] + good),
                       ('state after summary', [good[-1]] + good[:-1]),
                       ('copy failure', ['ERR state hash readback failed'] + good),
                       ('truncated DONE', [line.rsplit(' ', 1)[0] if line.startswith('DONE ') else line for line in good]),
                       ('nonfinite timing', [line.replace('100.0', 'nan') if line.startswith('DONE ') else line for line in good]),
                       ('foreign summary', [line.replace('prompt 256 tokens', 'prompt 255 tokens') for line in good])]
        for name, lines in candidates:
            with self.subTest(name=name), self.assertRaises((RuntimeError, ValueError)):
                read(lines, ids)

    def test_every_logical_family_and_raw_mtp_is_gated(self):
        old, new = parsed(), parsed(split=c.NEW_SPLIT)
        for owner in range(4):
            for key in c.LOGICAL_NON_GDN + ('mtp',):
                bad = copy.deepcopy(new)
                bad['states'][owner]['state'][key] = '1' if key == 'L' else '3,4' if key == 'ple_prev' else 'f' * 16
                with self.subTest(owner=owner, field=key), self.assertRaises(RuntimeError):
                    c.compare(old, bad)
        for owner in (0, 1):
            bad = copy.deepcopy(new); bad['states'][owner]['state']['gdn'] = 'f' * 16
            with self.assertRaises(RuntimeError):
                c.compare(old, bad)
        for ordinal in range(30):
            bad = copy.deepcopy(new); bad['gdn_layers'][ordinal]['hash'] = 'f' * 16
            with self.subTest(ordinal=ordinal), self.assertRaises(RuntimeError):
                c.compare(old, bad)
        for key in ('accept', 'offered', 'hits', 'lookups', 'read_n', 'reused'):
            bad = copy.deepcopy(new); bad[key] += 1
            with self.subTest(counter=key), self.assertRaises(RuntimeError):
                c.compare(old, bad)
        bad = copy.deepcopy(new); bad['tokens'][0] += 1
        with self.assertRaisesRegex(RuntimeError, 'digest'):
            c.compare(old, bad)
        with self.assertRaisesRegex(RuntimeError, 'canonical witnesses'):
            c.compare(parsed(canonical=False), parsed(split=c.NEW_SPLIT, canonical=False))

    def test_only_documented_raw_observations_can_differ(self):
        old, new = parsed(), parsed(split=c.NEW_SPLIT)
        for owner in range(4):
            for scope, fields in (('owner', c.RAW_OWNER), ('state', ('stale', 'pooled_full'))):
                for field in fields:
                    new['states'][owner][scope][field] = 'f' * 16
        result = c.compare(old, new)
        self.assertEqual(len(result['raw_observation_differences']), 16)
        self.assertTrue(result['raw_mtp_compared'])

    def test_stop_scope_is_conditional_and_never_a_false_state_pass(self):
        ids = list(range(2048))
        old = parsed(ids, cap=4096, case='stop/decode', stop='decode')
        same = parsed(ids, cap=4096, case='stop/decode', stop='decode', split=c.NEW_SPLIT)
        self.assertTrue(c.compare(old, same)['logical_state_compared'])
        other = parsed(ids, cap=4096, case='stop/decode', stop='decode', generated=16, split=c.NEW_SPLIT)
        result = c.compare(old, other)
        self.assertFalse(result['logical_state_compared'])
        self.assertFalse(result['raw_mtp_compared'])
        bad = copy.deepcopy(other); bad['tokens'][0] += 1; bad['output_sha256'] = c.ids_sha(bad['tokens'])
        with self.assertRaisesRegex(RuntimeError, 'common token prefix'):
            c.compare(old, bad)
        long_ids = [1] * 65536
        a, sent = read(protocol(long_ids, cap=64, stop='prefill'), long_ids, cap=64, stop='prefill')
        b = parsed(long_ids, cap=64, stop='prefill', split=c.NEW_SPLIT)
        self.assertEqual(sent, ['STOP'])
        self.assertFalse(c.compare(a, b)['logical_state_compared'])
        bad = copy.deepcopy(a); bad['states'] = old['states']
        with self.assertRaisesRegex(RuntimeError, 'prefill STOP'):
            c.validate_state(bad, c.OLD_SPLIT, True)

    def test_actual_decode_stop_summary_keeps_completed_read_frontier(self):
        ids = list(range(2048))
        lines = protocol(ids, cap=4096, stop='decode', generated=8)
        # Exact stderr framing retained from the failed hardware gate. The
        # native DONE and complete state records are independently validated.
        lines[-1] = ('strata serve: prompt 2048 tokens = 0 reused + 2048 read in 1690 ms '
                     '(1211.7 tok/s), 8 generated in 128 ms (62.6 tok/s), '
                     'drafts accepted 4 of 9, 0 checkpoints')
        row, sent = read(lines, ids, cap=4096, case='stop/decode', stop='decode')
        self.assertEqual((row['finish'], row['read_n'], row['generated']), ('cancel', 2048, 8))
        self.assertEqual(sent, ['STOP'])
        for bad in (lines[-1].replace('2048 read', '2048 of 2048 read'),
                    lines[-1].replace('0 reused', '1 reused'),
                    lines[-1].replace('2048 read', '2047 read')):
            with self.assertRaisesRegex(RuntimeError, 'request frontier'):
                read(lines[:-1] + [bad], ids, cap=4096, case='stop/decode', stop='decode')

    def test_snapshot_readback_all_owners_and_mtp_required(self):
        for split in c.SPLITS:
            row = {'reused': 259, 'events': snapshot(split, 259)}
            self.assertEqual(len(c.snapshot_readbacks(row, split)['owners']), 4)
            variants = [row['events'][:-1], row['events'][1:], row['events'] + [row['events'][0]],
                        [line.replace('readback=ok', 'readback=failed') for line in row['events']],
                        [line.replace('tokens=259', 'tokens=258') for line in row['events']],
                        [line.replace('draft=1', 'draft=0') for line in row['events']],
                        [line.replace('cells=260', 'cells=259') for line in row['events']],
                        [line.replace('source=ram', 'source=file') for line in row['events']]]
            for events in variants:
                with self.subTest(split=split, events=events), self.assertRaises(RuntimeError):
                    c.snapshot_readbacks({'reused': 259, 'events': events}, split)


class HistoryScopeTests(unittest.TestCase):
    def recovery(self, family='follow', phase='decode', different=True):
        control = parsed(case=family + '/control')
        recovered = parsed(case=family + '/after-' + phase)
        if different:
            recovered['states'][3]['state']['mtp'] = 'f' * 16
        return control, recovered

    def history(self, different_stop=False, different_raw=False):
        prefix = parsed(case='cold/256')
        stop = parsed(list(range(2048)), cap=4096, case='stop/decode', stop='decode', generated=8)
        other_stop = parsed(list(range(2048)), cap=4096, case='stop/decode', stop='decode',
                            generated=12 if different_stop else 8)
        after = parsed(case='reset/after-decode')
        other_after = copy.deepcopy(after)
        if different_raw:
            other_after['states'][3]['state']['mtp'] = 'f' * 16
        return [prefix, stop, after], [copy.deepcopy(prefix), other_stop, other_after]

    def test_self_recovery_has_observations_even_when_raw_hashes_happen_to_match(self):
        for family in ('reset', 'follow'):
            for phase in ('decode', 'prefill'):
                for different in (False, True):
                    a, b = self.recovery(family, phase, different)
                    result = c.compare_reset_recovery(a, b)
                    self.assertTrue(result['logical_state_compared'])
                    self.assertFalse(result['raw_mtp_compared'])
                    self.assertEqual(result['raw_mtp_scope'], 'different_reset_history')
                    self.assertEqual(result['raw_mtp_observations'][-1]['equal'], not different)
                    self.assertEqual(result['case'], b['case'])

    def test_recovery_scope_cannot_relax_output_counters_or_any_committed_family(self):
        a, b = self.recovery()
        for owner in range(4):
            for key in c.COMMITTED:
                bad = copy.deepcopy(b)
                bad['states'][owner]['state'][key] = '1' if key == 'L' else '3,4' if key == 'ple_prev' else 'f' * 16
                with self.subTest(owner=owner, key=key), self.assertRaises(RuntimeError):
                    c.compare_reset_recovery(a, bad)
        for key in ('accept', 'offered', 'hits', 'lookups', 'read_n', 'reused'):
            bad = copy.deepcopy(b); bad[key] += 1
            with self.subTest(counter=key), self.assertRaises(RuntimeError):
                c.compare_reset_recovery(a, bad)
        bad = copy.deepcopy(b); bad['tokens'][0] += 1; bad['output_sha256'] = c.ids_sha(bad['tokens'])
        with self.assertRaises(RuntimeError): c.compare_reset_recovery(a, bad)
        for name in ('cold/256', 'follow/control', 'reset/after-decode', 'follow/after-other'):
            bad = copy.deepcopy(b); bad['case'] = name
            with self.subTest(case=name), self.assertRaises(RuntimeError): c.compare_reset_recovery(a, bad)
        bad = parsed(case='follow/after-decode', split=c.NEW_SPLIT)
        with self.assertRaisesRegex(RuntimeError, 'one arm'): c.compare_reset_recovery(a, bad)
        with self.assertRaises(TypeError): c.compare(a, a, ignore_mtp=True)

    def test_same_history_raw_mutation_fails_before_and_after_equal_decode_stop(self):
        a, b = self.history(different_raw=True)
        with self.assertRaisesRegex(RuntimeError, 'raw MTP'): c.compare_histories(a, b)
        a, b = self.history(different_stop=True)
        b[0]['states'][3]['state']['mtp'] = 'f' * 16
        with self.assertRaisesRegex(RuntimeError, 'raw MTP'): c.compare_histories(a, b)
        a, b = self.history()
        result = c.compare_histories(a, b)
        self.assertTrue(all(row['raw_mtp_compared'] for row in result))

    def test_different_stop_frontier_taints_only_declared_recovery_suffix(self):
        a, b = self.history(different_stop=True, different_raw=True)
        result = c.compare_histories(a, b)
        self.assertTrue(result[0]['raw_mtp_compared'])
        self.assertFalse(result[1]['logical_state_compared'])
        self.assertTrue(result[2]['logical_state_compared'])
        self.assertFalse(result[2]['raw_mtp_compared'])
        self.assertEqual(result[2]['raw_history_unproven_at']['case'], 'stop/decode')
        self.assertFalse(result[2]['raw_mtp_observations'][-1]['equal'])
        b[2]['states'][1]['state']['kv'] = 'f' * 16
        with self.assertRaisesRegex(RuntimeError, 'committed'): c.compare_histories(a, b)
        a, b = self.history(different_stop=True)
        a[2]['case'] = b[2]['case'] = 'cold/unrelated'
        with self.assertRaisesRegex(RuntimeError, 'recovery suffix'): c.compare_histories(a, b)

    def test_equal_prefill_stop_without_state_cannot_prove_subsequent_raw_history(self):
        stop = parsed([1] * 65536, case='stop/prefill', cap=64, stop='prefill')
        after = parsed(case='reset/after-prefill')
        rows = [parsed(case='cold/256'), stop, after]
        result = c.compare_histories(rows, copy.deepcopy(rows))
        self.assertFalse(result[1]['raw_mtp_compared'])
        self.assertFalse(result[2]['raw_mtp_compared'])
        self.assertTrue(result[2]['logical_state_compared'])
        self.assertTrue(all(x['equal'] for x in result[2]['raw_mtp_observations']))

    def test_missing_duplicate_reordered_or_changed_input_history_is_rejected(self):
        a, b = self.history()
        for bad in (b[:-1], b + [b[-1]], list(reversed(b))):
            with self.assertRaisesRegex(RuntimeError, 'histories differ'): c.compare_histories(a, bad)
        b[1]['input_sha256'] = 'f' * 64
        with self.assertRaisesRegex(RuntimeError, 'identity'): c.compare_histories(a, b)


def matrix_rows(arm):
    cases = [(f'cold/{n}', n, 32, None) for n in (256, 32768, 65536)]
    cases += [(f'agentops/task-{task}/turn-{turn}', 256, 32, None)
              for task in ('a', 'b') for turn in (0, 1)]
    cases += [(name, 256, 32, None) for name in ('park/seed', 'park/live-append', 'park/detour', 'park/remount')]
    cases += [('reset/control', 256, 64, None), ('follow/control', 320, 32, None),
              ('stop/decode-control', 2048, 64, None), ('stop/decode', 2048, 4096, 'decode'),
              ('reset/after-decode', 256, 64, None), ('follow/after-decode', 320, 32, None),
              ('stop/prefill', 65536, 64, 'prefill'), ('reset/after-prefill', 256, 64, None),
              ('follow/after-prefill', 320, 32, None)]
    return [parsed(list(range(n)), case=case, cap=cap, stop=stop, split=arm['split'], canonical=arm['canonical'])
            for case, n, cap, stop in cases]


class Packet:
    def __init__(self, root, mode='same_split'):
        self.root = root
        self.model = root / 'model'; self.model.mkdir()
        self.values = {}
        config = {'model': 'cpu-fixture-only', 'env': {'STRATA_QWEN4_MTP_PREFILL8': '1'}, 'args': [
            '--prompt-cache', '0', '--prefill-pipe', '512', '--max-context', '350000', '--kv', 'int8',
            '--prefill', '4096', '--spec', '4', '--adapt-every', '0', '--pipeline-windows', '0',
            '--layer-split', c.OLD_SPLIT, '--mtp', str(self.model / 'mtp')]}
        self.write('config', config); self.write('render_config', config)
        fixtures = {str(n): {'ids': list(range(n)), 'sha256': c.ids_sha(list(range(n)))} for n in (256, 2048, 32768, 65536)}
        self.write('fixtures', fixtures)
        cases = []
        for task in ('task-a', 'task-b'):
            for turn in (0, 1):
                ids = list(range(300 + turn * 2))
                cases.append({'id': f'{task}/turn-{turn}', 'ids': ids, 'input_sha256': c.ids_sha(ids)})
        self.write('agentops', {'manifest': {'config_sha256': self.sha('render_config'),
                    'renderer_files': {p: q.sha(d.ROOT / p) for p in q.SOURCE_FILES}}, 'cases': cases})
        controls = {key: '0' for key in d.CONTROLS}
        self.write('plan', {'schema': d.SCHEMA, 'mode': mode, 'cold': [256, 32768, 65536], 'cap': 32,
                           'agentops_cap': 32, 'agentops': [row['id'] for row in cases], 'reference_env': controls,
                           'candidate_env': dict(controls) if mode == 'split' else {key: '1' for key in controls}})
        self.path('binary').write_bytes(b'\x7fELF CPU fixture, never executed')
        self.write('build_receipt', {'status': 'RUNTIME_BUILD_PASS', 'source_commit': 'a' * 40, 'source_tree': 'b' * 40,
                   'source_archive_sha256': 'c' * 64, 'verified_source_files': 1,
                   'elfs': {'strata-test': {'sha256': self.sha('binary'), 'bytes': self.path('binary').stat().st_size}}})

    def path(self, key):
        return self.root / (key + '.private')

    def sha(self, key):
        return q.sha(self.path(key))

    def write(self, key, value):
        self.values[key] = copy.deepcopy(value)
        self.path(key).write_text(json.dumps(value, sort_keys=True))

    def args(self, out='out'):
        value = {'source_commit': 'a' * 40, 'elf_key': 'strata-test', 'mount': [str(self.model)], 'out': str(self.root / out)}
        for key in ('config', 'render_config', 'fixtures', 'agentops', 'plan', 'binary', 'build_receipt'):
            value[key] = str(self.path(key)); value[key + '_sha256'] = self.sha(key)
        return SimpleNamespace(**value)


class DriverTests(unittest.TestCase):
    def test_frozen_inputs_rendering_build_and_plan_bindings(self):
        with tempfile.TemporaryDirectory() as temporary:
            packet = Packet(Path(temporary))
            args = packet.args()
            bound = d.bind_inputs(args)
            self.assertEqual(len(bound['arms']), 4)
            self.assertIsNone(bound['identity']['per_request_pipe'])
            self.assertFalse(bound['out'].exists())
            for key in ('config', 'render_config', 'fixtures', 'agentops', 'plan', 'binary', 'build_receipt'):
                before = packet.path(key).read_bytes()
                packet.path(key).write_bytes(before + b' ')
                with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, 'input identity'):
                    d.bind_inputs(args)
                packet.path(key).write_bytes(before)
            for field in ('source_commit', 'source_tree', 'source_archive_sha256', 'verified_source_files'):
                value = copy.deepcopy(packet.values['build_receipt']); value[field] = ''
                packet.write('build_receipt', value)
                with self.subTest(field=field), self.assertRaises(RuntimeError):
                    d.bind_inputs(packet.args())
                value[field] = {'source_commit': 'a' * 40, 'source_tree': 'b' * 40,
                                'source_archive_sha256': 'c' * 64, 'verified_source_files': 1}[field]
                packet.write('build_receipt', value)
            value = copy.deepcopy(packet.values['build_receipt']); value['elfs']['strata-test']['bytes'] += 1
            packet.write('build_receipt', value)
            with self.assertRaisesRegex(RuntimeError, 'bind this ELF'):
                d.bind_inputs(packet.args())

    def test_renderer_agentops_and_native_policy_negatives(self):
        with tempfile.TemporaryDirectory() as temporary:
            packet = Packet(Path(temporary))
            original = copy.deepcopy(packet.values['config'])
            variants = []
            for flag, bad in (('--prefill-pipe', '0'), ('--prefill', '2560'), ('--max-context', '349000'),
                              ('--kv', 'f16'), ('--pipeline-windows', '2'), ('--layer-split', c.NEW_SPLIT)):
                cfg = copy.deepcopy(original); cfg['args'][cfg['args'].index(flag) + 1] = bad; variants.append(cfg)
            cfg = copy.deepcopy(original); cfg['args'] += ['--prefill-pipe', '512']; variants.append(cfg)
            cfg = copy.deepcopy(original); cfg['env'][d.FULL] = '0'; variants.append(cfg)
            cfg = copy.deepcopy(original); cfg['model'] = 'changed-renderer'; variants.append(cfg)
            for cfg in variants:
                packet.write('config', cfg)
                with self.subTest(cfg=cfg), self.assertRaises(RuntimeError):
                    d.bind_inputs(packet.args())
            packet.write('config', original)
            original_bundle = copy.deepcopy(packet.values['agentops'])
            for kind in ('render', 'source', 'ids', 'order', 'duplicate'):
                bundle = copy.deepcopy(original_bundle)
                if kind == 'render': bundle['manifest']['config_sha256'] = 'f' * 64
                if kind == 'source': bundle['manifest']['renderer_files'][q.SOURCE_FILES[0]] = 'f' * 64
                if kind == 'ids': bundle['cases'][0]['ids'][0] = 999
                if kind == 'order': bundle['cases'].reverse()
                if kind == 'duplicate': bundle['cases'].append(bundle['cases'][0])
                packet.write('agentops', bundle)
                with self.subTest(kind=kind), self.assertRaises(RuntimeError):
                    d.bind_inputs(packet.args())

    def test_only_two_explicit_modes_and_controls(self):
        with tempfile.TemporaryDirectory() as temporary:
            packet = Packet(Path(temporary), 'split')
            plan = packet.values['plan']
            self.assertEqual(d.plan_arms(plan)[-1]['split'], c.NEW_SPLIT)
            variants = []
            for key, value in (('split', c.NEW_SPLIT), ('mode', 'arbitrary'), ('cap', True), ('cold', [256, 32768])):
                bad = copy.deepcopy(plan); bad[key] = value; variants.append(bad)
            for value in ('2', 1, True):
                bad = copy.deepcopy(plan); bad['candidate_env'][d.CONTROLS[0]] = value; variants.append(bad)
            bad = copy.deepcopy(plan); bad['candidate_env'][d.CONTROLS[0]] = '1'; variants.append(bad)
            for bad in variants:
                with self.subTest(plan=bad), self.assertRaises(RuntimeError):
                    d.plan_arms(bad)

    def test_ready_requires_actual_full_residency_and_capacity(self):
        for split in c.SPLITS:
            good = startup(split)
            proof = read_startup(good, split)
            self.assertEqual(proof['primary_filled_pairs'] + sum(x['filled_pairs'] for x in proof['stages']), 10240)
            variants = [good[:3] + good[4:], good[:-1],
                        [line.replace('context=350000', 'context=349000') for line in good],
                        [line.replace('prefill_pipe=512', 'prefill_pipe=0') for line in good],
                        [line.replace('pre-filled 2560 of 2560', 'pre-filled 2559 of 2560') for line in good],
                        [line.replace('CUDA2 runs layers 20-', 'CUDA2 runs layers 21-') for line in good],
                        [line.replace('pcie_frac=0.00', 'pcie_frac=0.01') for line in good]]
            for lines in variants:
                with self.subTest(split=split), self.assertRaises(RuntimeError):
                    read_startup(lines, split)

    def test_matrix_rejects_failed_unclosed_misbound_and_duplicate_arms(self):
        with tempfile.TemporaryDirectory() as temporary:
            packet = Packet(Path(temporary))
            arms = d.plan_arms(packet.values['plan'])
            results = {}
            for arm in arms:
                rows = matrix_rows(arm)
                results[arm['name']] = {'arm': arm, 'status': 'ARM_COMPLETE_PROCESS_EXIT_ZERO', 'process_exit': 0, 'rows': rows}
            self.assertEqual(len(d.matrix_comparisons(results, arms)), 3)
            for case in ('cold/32768', 'follow/after-decode'):
                bad = copy.deepcopy(results)
                row = next(row for row in bad[d.ARMS[-1]]['rows'] if row['case'] == case)
                row['states'][3]['state']['mtp'] = 'f' * 16
                with self.subTest(raw_mtp_case=case), self.assertRaisesRegex(RuntimeError, 'raw MTP'):
                    d.matrix_comparisons(bad, arms)
            incomplete = copy.deepcopy(results)
            for arm in incomplete.values(): arm['rows'] = arm['rows'][1:]
            with self.assertRaisesRegex(RuntimeError, 'strict pre-STOP'):
                d.matrix_comparisons(incomplete, arms)
            for field, bad_value in (('status', 'FAILED'), ('process_exit', 1), ('process_exit', None)):
                bad = copy.deepcopy(results); bad[d.ARMS[-1]][field] = bad_value
                with self.subTest(field=field, value=bad_value), self.assertRaises(RuntimeError):
                    d.matrix_comparisons(bad, arms)
            for kind in ('metadata', 'row_scope', 'duplicate'):
                bad = copy.deepcopy(results)
                if kind == 'metadata': bad[d.ARMS[-1]]['arm']['controls'][d.CONTROLS[0]] = '0'
                if kind == 'row_scope': bad[d.ARMS[-1]]['rows'][0]['declared_split'] = c.NEW_SPLIT
                if kind == 'duplicate': bad[d.ARMS[-1]]['rows'].append(bad[d.ARMS[-1]]['rows'][0])
                with self.subTest(kind=kind), self.assertRaises(RuntimeError):
                    d.matrix_comparisons(bad, arms)


class MockNative:
    instances = []
    fail_close = None
    corrupt_arm = None
    divergent_stop_arm = None
    post_stop_raw_arm = None

    def __init__(self, cmd, name, owner, log, timeout):
        self.cmd, self.name, self.owner = cmd, name, owner
        self.arm_name = Path(log).parent.name
        self.log = Path(log); self.log.write_text('CPU mock native process; no execution\n')
        self.p = SimpleNamespace(returncode=None)
        self.info = {}
        self.requests = []
        self.seen = set()
        self.instances.append(self)

    def ready_declared(self, split):
        self.split = split
        self.info = q.fields(startup(split)[0])
        return read_startup(startup(split), split)

    def declared_request(self, ids, cap, ckpt, case, arm, stop=None):
        self.requests.append((case, c.ids_sha(ids), cap, ckpt))
        task = case.split('/')[1] if case.startswith('agentops/') else None
        reused = 1 if task in self.seen else 0
        if task: self.seen.add(task)
        if case in ('park/live-append', 'park/remount'): reused = len(ids) - 1
        events = ['strata serve: conversation cache: parked fixture'] if case == 'park/detour' else []
        if case == 'park/remount':
            events = ['strata serve: conversation cache: restored fixture'] + snapshot(arm['split'], reused)
        generated = {'generated': 16} if self.divergent_stop_arm == self.arm_name and stop == 'decode' else {}
        row = parsed(ids, cap=cap, case=case, split=arm['split'], canonical=arm['canonical'], reused=reused,
                     stop=stop, events=events, **generated)
        if self.post_stop_raw_arm == self.arm_name and case in c.AFTER_STOP_CASES:
            row['states'][3]['state']['mtp'] = 'f' * 16
        if arm['split'] == c.OLD_SPLIT: q.check_states(row, True)
        if self.corrupt_arm == self.arm_name and case == 'cold/32768':
            row['gdn_layers'][0]['hash'] = 'f' * 16
        return row

    def refusal(self, command, path):
        return 'SERR invalid 0 session files do not support --layer-split'

    def close(self, successful):
        self.closed_successfully = successful
        self.p.returncode = 9 if self.fail_close == self.arm_name else 0
        if successful and self.p.returncode:
            raise RuntimeError('native nonzero exit')


class EndToEndMockTests(unittest.TestCase):
    def setUp(self):
        MockNative.instances = []
        MockNative.fail_close = MockNative.corrupt_arm = None
        MockNative.divergent_stop_arm = MockNative.post_stop_raw_arm = None

    def run_mock(self, packet):
        with patch.object(d, 'Native', MockNative), patch.dict(os.environ, {'QWEN4_LAB_NAME': 'qwen4-prefill-frontier-123'}), contextlib.redirect_stdout(io.StringIO()):
            d.run(packet.args())

    def test_four_fresh_histories_both_modes_and_single_writable_bind(self):
        for mode in ('same_split', 'split'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                packet = Packet(Path(temporary), mode)
                MockNative.instances = []
                self.run_mock(packet)
                summary = json.loads((packet.root / 'out/summary.private.json').read_text())
                self.assertEqual(summary['status'], 'CANONICAL_LOGICAL_STATE_PASS')
                self.assertFalse(summary['runtime_dispatch_claim'])
                self.assertFalse(summary['clean_performance_claim'])
                self.assertEqual(len(MockNative.instances), 4)
                self.assertEqual(len({p.owner for p in MockNative.instances}), 4)
                first = MockNative.instances[0].requests
                self.assertEqual(len(first), 20)
                for native in MockNative.instances:
                    self.assertEqual(native.requests, first)
                    self.assertTrue(native.closed_successfully)
                    binds = [native.cmd[i + 1] for i, value in enumerate(native.cmd) if value == '-v']
                    self.assertEqual(sum(value.endswith(':rw') for value in binds), 1)
                    self.assertTrue(next(value for value in binds if value.endswith(':rw')).endswith(':/evidence:rw'))
                    self.assertEqual(native.cmd[native.cmd.index('--entrypoint') + 2], q.IMAGE)
                for checks in summary['comparisons'].values():
                    final = next(row for row in checks if row['case'] == 'follow/after-prefill')
                    self.assertTrue(final['logical_state_compared'])
                    self.assertFalse(final['raw_mtp_compared'])
                    self.assertEqual(final['raw_history_unproven_at']['case'], 'stop/prefill')
                    self.assertTrue(all(row['raw_mtp_compared'] for row in checks[:14]))
                with self.assertRaisesRegex(RuntimeError, 'fresh output'):
                    self.run_mock(packet)

    def test_live_driver_uses_history_scope_before_arm_close_and_in_final_matrix(self):
        with tempfile.TemporaryDirectory() as temporary:
            packet = Packet(Path(temporary))
            MockNative.divergent_stop_arm = MockNative.post_stop_raw_arm = 'CANDIDATE_CANONICAL'
            self.run_mock(packet)
            summary = json.loads((packet.root / 'out/summary.private.json').read_text())
            for key in ('candidate_observer_neutrality', 'canonical_logical_state'):
                rows = summary['comparisons'][key]
                self.assertTrue(all(row['raw_mtp_compared'] for row in rows[:14]))
                after = next(row for row in rows if row['case'] == 'follow/after-decode')
                self.assertTrue(after['logical_state_compared'])
                self.assertFalse(after['raw_mtp_compared'])
                self.assertEqual(after['raw_history_unproven_at']['case'], 'stop/decode')
            after = next(row for row in summary['comparisons']['reference_observer_neutrality']
                         if row['case'] == 'follow/after-decode')
            self.assertTrue(after['raw_mtp_compared'])

    def test_live_driver_rejects_post_stop_raw_fault_when_history_matched(self):
        with tempfile.TemporaryDirectory() as temporary:
            packet = Packet(Path(temporary))
            MockNative.post_stop_raw_arm = 'CANDIDATE_CANONICAL'
            with self.assertRaisesRegex(RuntimeError, 'raw MTP'):
                self.run_mock(packet)
            self.assertFalse((packet.root / 'out/summary.private.json').exists())
            self.assertFalse((packet.root / 'out/CANDIDATE_CANONICAL/completed.private.json').exists())

    def test_nonzero_close_and_canonical_corruption_never_publish_pass(self):
        for fault in ('exit', 'state'):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as temporary:
                packet = Packet(Path(temporary))
                MockNative.instances = []
                MockNative.fail_close = 'CANDIDATE_LEGACY' if fault == 'exit' else None
                MockNative.corrupt_arm = 'CANDIDATE_CANONICAL' if fault == 'state' else None
                with self.assertRaises(RuntimeError):
                    self.run_mock(packet)
                self.assertFalse((packet.root / 'out/summary.private.json').exists())
                failure = json.loads((packet.root / 'out/failure.private.json').read_text())
                self.assertEqual(failure['status'], 'FAILED')
                self.assertEqual(len(failure['completed_arms']), 2 if fault == 'exit' else 3)
                self.assertFalse((packet.root / 'out' / MockNative.instances[-1].arm_name / 'completed.private.json').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
