#!/usr/bin/env python3
"""Host-only negative admission tests. Generated frames are not performance evidence."""
import copy
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

import run_ep_window as w


SOURCE, ELF = '1' * 40, '2' * 64


def frame(path, layer, window, *, flags=65536, token=None, t=1):
    n, k = 2048, 8
    header = [1, layer // 10, layer // 10 * 10, (layer // 10 + 1) * 10,
              layer, t, n, k, window, 100 + window, t, 1, flags, 256, 512, 7, 1]
    data = b'Q4MOCAP1' + struct.pack('<17q', *header)
    x = [float(layer + window)] * (t*n)
    ids = list(range(k)) * t
    weights = [0.125] * (t*k)
    shared = [0.25] * (t*n)
    result = [float(2 * layer + window)] * (t*n)
    for fmt, values in [('f', x), ('i', ids), ('f', weights), ('f', shared), ('f', [1.] * t), ('f', result),
                        ('i', [window if token is None else token] * t)]:
        data += struct.pack('<' + str(len(values)) + fmt, *values)
    path.write_bytes(data)
    parsed = w.read_capture(path)
    return {'path': str(path), 'sha256': parsed['sha256'], **parsed['meta'], 'corpus_index': 2, 'request_sha256': '3' * 64}


class ActualWindowAdmission(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='ep-window-host-')
        self.root = Path(self.tmp.name)
        captures = self.root / 'capture'
        captures.mkdir()
        self.summary = {'status': 'PASS_NATIVE_DIAGNOSTIC', 'identity': {
            'mode': 'capture', 'source_commit': SOURCE, 'elf_sha256': ELF, 'expected_pipeline_windows': 0,
            'expected_drafter': 'none', 'expected_spec': 2,
            'indices': [2], 'corpus_sha256': '4' * 64, 'runtime_config_sha256': '5' * 64,
            'cmd': ['strata', '--native', '/models/target.gguf', '--native-dense-gguf', '/models/target.gguf']}}
        self.index = {'frames': [frame(captures / ('l%d-w%d.bin' % (l, q)), l, q) for q in (9, 10) for l in range(40)]}
        self.save()

    def tearDown(self):
        self.tmp.cleanup()

    def save(self):
        w.dump(self.root / 'summary.private.json', self.summary)
        w.dump(self.root / 'capture-index.private.json', self.index)

    def load(self):
        self.save()
        return w.load_windows(str(self.root), SOURCE, ELF, 1)

    def replace(self, index, **kw):
        old = self.index['frames'][index]
        self.index['frames'][index] = frame(Path(old['path']), old['layer'], old['window'], **kw)

    def test_complete_actual_structure(self):
        origin, windows = self.load()
        self.assertEqual(origin['corpus_index'], 2)
        self.assertEqual((origin['drafter'], origin['spec']), ('none', 2))
        self.assertEqual([len(x) for x in windows], [40, 40])
        self.assertEqual([x[0]['meta']['window'] for x in windows], [9, 10])

    def test_adaptive_dflash_intermediate_width(self):
        # Admission-only generated T3 frames: no throughput or route evidence.
        for i in range(80):
            self.replace(i, t=3)
        self.summary['identity'].update(expected_drafter='dflash2', expected_spec=8)
        self.save()
        origin, windows = w.load_windows(str(self.root), SOURCE, ELF, 3)
        self.assertEqual((origin['T'], origin['drafter'], origin['spec']), (3, 'dflash2', 8))
        self.assertEqual([len(x) for x in windows], [40, 40])
        self.assertTrue(all(len(f['arrays']['ids']) == 24 and len(f['arrays']['tokens']) == 3
                            for window in windows for f in window))
        with self.assertRaises(RuntimeError):
            w.load_windows(str(self.root), SOURCE, ELF, 4)

    def test_missing_layer(self):
        self.index['frames'].pop()
        with self.assertRaises(RuntimeError): self.load()

    def test_duplicate_path(self):
        self.index['frames'][-1] = self.index['frames'][-2]
        with self.assertRaises(RuntimeError): self.load()

    def test_duplicate_layer_distinct_file(self):
        row = self.index['frames'][-1]
        self.index['frames'][-1] = frame(Path(row['path']), 38, 10)
        with self.assertRaises(RuntimeError): self.load()

    def test_wrong_hash(self):
        self.index['frames'][1]['sha256'] = '0' * 64
        with self.assertRaises(RuntimeError): self.load()

    def test_wrong_metadata(self):
        self.index['frames'][1]['pos'] += 1
        with self.assertRaises(RuntimeError): self.load()

    def test_foreign_path(self):
        path = self.root / 'foreign.bin'
        self.index['frames'][1] = frame(path, 1, 9)
        with self.assertRaises(RuntimeError): self.load()

    def test_missing_capture_completion(self):
        self.summary['status'] = 'RUNNING'
        with self.assertRaises(RuntimeError): self.load()

    def test_wrong_source(self):
        self.summary['identity']['source_commit'] = '0' * 40
        with self.assertRaises(RuntimeError): self.load()

    def test_wrong_elf(self):
        self.summary['identity']['elf_sha256'] = '0' * 64
        with self.assertRaises(RuntimeError): self.load()

    def test_pipeline_overlap_rejected(self):
        self.summary['identity']['expected_pipeline_windows'] = 2
        with self.assertRaises(RuntimeError): self.load()

    def test_mixed_requests(self):
        self.index['frames'][40]['request_sha256'] = '6' * 64
        with self.assertRaises(RuntimeError): self.load()

    def test_mixed_tokens(self):
        self.replace(1, token=100)
        with self.assertRaises(RuntimeError): self.load()

    def test_second_window_must_be_distinct(self):
        for i in range(40, 80):
            row = self.index['frames'][i]
            self.index['frames'][i] = frame(Path(row['path']), row['layer'], 9)
        with self.assertRaises(RuntimeError): self.load()

    def test_second_window_stale_activation(self):
        row = self.index['frames'][40]
        path = Path(row['path'])
        data = bytearray(path.read_bytes())
        first = Path(self.index['frames'][0]['path']).read_bytes()
        data[144:144 + 2048 * 4] = first[144:144 + 2048 * 4]
        path.write_bytes(data)
        row['sha256'] = w.sha(path)
        with self.assertRaises(RuntimeError): self.load()

    def test_second_window_combine_branch(self):
        self.replace(40, flags=65537)
        with self.assertRaises(RuntimeError): self.load()

    def test_resident_required(self):
        self.replace(0, flags=0)
        with self.assertRaises(RuntimeError): self.load()

    def test_target_mismatch(self):
        self.summary['identity']['cmd'][-1] = '/other/target.gguf'
        with self.assertRaises(RuntimeError): self.load()

    def test_route_payload_model(self):
        _, windows = self.load()
        ep2 = w.route_model(windows[0], 'ep2pp4', 'dma')
        self.assertEqual(ep2['input_payload_bytes'], 93440)
        self.assertEqual(ep2['actual_return_bytes'], 1310720)
        self.assertEqual(ep2['transferred_return_bytes'], 2693120)
        self.assertEqual(ep2['ideal_unique_weight_ratio'], 2.)
        ep4 = w.route_model(windows[0], 'ep4', 'scatter')
        self.assertEqual(ep4['actual_return_bytes'], 1966080)
        self.assertEqual(ep4['actual_return_bytes'], ep4['transferred_return_bytes'])
        self.assertEqual(ep4['ideal_unique_weight_ratio'], 4.)

    def test_target_pin_checks_current_inode_stat(self):
        target = self.root / 'target.gguf'
        target.write_bytes(b'GGUF' + b'x' * 100)
        pin = self.root / 'pin.json'
        w.dump(pin, {'status': 'FULL_TARGET_SHA256_PINNED', **w.stat_identity(target), 'sha256': w.sha(target),
                     'lease_name': 'current-lease', 'lease_plan_sha256': 'f' * 64, 'lease_binding_sha256': 'd' * 64})
        self.assertEqual(w.read_target_pin(pin, target, 'current-lease', 'f' * 64, 'd' * 64)['witness']['sha256'], w.sha(target))
        with self.assertRaises(RuntimeError): w.read_target_pin(pin, target, 'another-lease', 'f' * 64, 'd' * 64)
        with self.assertRaises(RuntimeError): w.read_target_pin(pin, target, 'current-lease', 'e' * 64, 'd' * 64)
        with self.assertRaises(RuntimeError): w.read_target_pin(pin, target, 'current-lease', 'f' * 64, 'c' * 64)
        target.write_bytes(b'GGUF' + b'y' * 104)
        with self.assertRaises(RuntimeError): w.read_target_pin(pin, target, 'current-lease', 'f' * 64, 'd' * 64)

    def test_arms_bounds(self):
        self.assertEqual(w.arms_arg('ep2pp4:dma,ep4:scatter'), [('ep2pp4', 'dma'), ('ep4', 'scatter')])
        for bad in ('', 'ep8:dma', 'ep4:peer_async', 'ep4:dma,ep4:dma'):
            with self.assertRaises(RuntimeError): w.arms_arg(bad)


class LeaseAdmission(unittest.TestCase):
    def test_empty_kfd_directory(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            self.assertEqual(w.kfd_pids(root), [])
            (root / '123').mkdir()
            self.assertEqual(w.kfd_pids(root), ['123'])

    def test_missing_kfd_observer_is_error(self):
        with tempfile.TemporaryDirectory() as name:
            with self.assertRaises(FileNotFoundError): w.kfd_pids(Path(name) / 'missing')

    def test_unknown_kfd_entry_is_error(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / 'unexpected').mkdir()
            with self.assertRaises(RuntimeError): w.kfd_pids(root)

    def test_nonempty_kfd_prevents_launch(self):
        with mock.patch.object(w, 'kfd_pids', return_value=['123']):
            with self.assertRaises(RuntimeError): w.require_kfd_empty()

    def test_kfd_drain_is_bounded(self):
        with mock.patch.object(w, 'kfd_pids', return_value=['123']):
            with self.assertRaises(RuntimeError): w.wait_kfd_empty(timeout=0)

    def test_kfd_drain_observes_empty(self):
        with mock.patch.object(w, 'kfd_pids', side_effect=[['123'], []]), mock.patch.object(w.time, 'sleep'):
            self.assertEqual(w.wait_kfd_empty()['drained_pids'], ['123'])

    def test_target_symlink_is_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / 'target').write_bytes(b'GGUF')
            (root / 'link').symlink_to(root / 'target')
            with self.assertRaises(RuntimeError): w.stat_identity(root / 'link')
            self.assertIn('ctime_ns', w.stat_identity(root / 'target'))


class NativeReceiptAdmission(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='ep-window-native-parser-')
        self.path = Path(self.tmp.name) / 'native.log'
        model = {'mode': 'ep2pp4', 'transport': 'dma', 'input_payload_bytes': 93440,
                 'actual_return_bytes': 1310720, 'transferred_return_bytes': 2693120}
        self.index = {'origin': {'T': 1}, 'windows': [{'position': 109}, {'position': 110}], 'model': [model]}
        self.rows = [{'kind': 'scope', 'T': 1, 'position': 109, 'context350000_qualified': False}]
        for arm in ('reference_pp4', 'ep2pp4_dma'):
            self.rows.append({'kind': 'chain', 'arm': arm, 'host_launches_per_window': 4,
                              'host_launches_per_layer': 0, 'layers': 40, **{k: model[k] for k in
                              ('input_payload_bytes', 'actual_return_bytes', 'transferred_return_bytes')}})
            for epoch, position in [(1, 109), (2, 110), (3, 109), (48, 109)]:
                self.rows.append({'kind': 'parity', 'arm': arm, 'position': position, 'epoch': epoch,
                                  'runtime_output_exact': True, 'guards': True, 'contributions_reference_exact': arm != 'reference_pp4',
                                  'output_words': 40 * 2048, 'contribution_words': 40 * 8 * 2048})
            for round in range(4):
                self.rows.append({'kind': 'timing', 'arm': arm, 'round': round, 'iterations': 10,
                                  'first': (round in (0, 3)) == (arm == 'reference_pp4'),
                                  'gpu_median_us': 100., 'wall_median_us': 110., 'gpu_min_us': 90., 'gpu_max_us': 120.})
        for point in ('before', 'after'):
            for d in range(4):
                self.rows.append({'kind': 'capacity', 'point': point, 'device': d, 'free_bytes': 1 << 30,
                                  'total_bytes': 16 << 30, 'context350000_qualified': False})
        self.rows.append({'kind': 'epoch_transition', 'status': 'PASS', 'same_graphs_allocations': True,
                          'restored_before_timing': True, 'distinct_actual_layers': 40})
        self.rows.append({'kind': 'closure', 'status': 'PASS', 'actual_layers': 40, 'canonical_contributions': True,
                          'whole_window_device_coordination': True, 'distinct_actual_window_transition': True})

    def tearDown(self):
        self.tmp.cleanup()

    def parse(self):
        self.path.write_text('\n'.join(json.dumps(row) for row in self.rows) + '\n')
        return w.parse_native(self.path, 'ep2pp4', 'dma', 10, self.index)

    def test_complete_receipt(self):
        self.assertEqual(self.parse()['gpu_component_ratio'], 1.)

    def test_missing_final_closure(self):
        self.rows.pop()
        with self.assertRaises(RuntimeError): self.parse()

    def test_repeated_input_not_epoch_gate(self):
        next(r for r in self.rows if r['kind'] == 'parity' and r['epoch'] == 2)['position'] = 109
        with self.assertRaises(RuntimeError): self.parse()

    def test_per_layer_host_calls_rejected(self):
        next(r for r in self.rows if r['kind'] == 'chain')['host_launches_per_layer'] = 40
        with self.assertRaises(RuntimeError): self.parse()

    def test_unmodeled_transfer_bytes_rejected(self):
        next(r for r in self.rows if r['kind'] == 'chain' and r['arm'] == 'ep2pp4_dma')['transferred_return_bytes'] -= 1
        with self.assertRaises(RuntimeError): self.parse()

    def test_capacity_reserve_required(self):
        next(r for r in self.rows if r['kind'] == 'capacity')['free_bytes'] = 128 << 20
        with self.assertRaises(RuntimeError): self.parse()

    def test_nan_timing_rejected(self):
        next(r for r in self.rows if r['kind'] == 'timing')['gpu_median_us'] = float('nan')
        with self.assertRaises(RuntimeError): self.parse()

    def test_abba_order_required(self):
        next(r for r in self.rows if r['kind'] == 'timing')['first'] = False
        with self.assertRaises(RuntimeError): self.parse()


if __name__ == '__main__':
    unittest.main()
