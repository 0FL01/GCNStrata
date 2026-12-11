"""CPU-only capture admission, ownership boundary and evidence-binding tests."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import stat
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


p = load('profile_capture_driver', 'profile_native.py')
exporter = load('capture_export_helper', 'mtp_capture_export.py')


def cfg():
    return {'env': {'STRATA_QWEN4_MTP_PREFILL8': '1'},
            'args': ['--prefill-pipe', '512', '--prompt-cache', '0']}


def arm():
    return {'state': True, 'mtp_hidden_capture': True, 'env': {'STRATA_MTP_PREFILL_PROFILE': 'first'}}


def sample_fixture(prompt=32768):
    rows = prompt - 1
    first = prompt - 32768 - 64
    profile = {'v': 1, 'seq': 1, 'device': 3, 'cell0': 0, 'rows': rows, 'first_needed': first,
               'group': 8, 'per_group_sync': 0, 'groups': rows // 8 + (rows % 8 + 3) // 4,
               'full_groups': rows // 8, 'written_rows': rows, 'skipped_rows': 0,
               'sample_policy': 'first', 'sample_cell': 0, 'sample_rows': 8, 'sample_valid': 1,
               'span_valid': 1, 'host_total_ms': 1., 'gpu_stream_ms': .0055,
               'gpu_front_ms': .004, 'stamps_ns': [1000, 2000, 3000, 4000, 5000, 500, 6000]}
    profile.update({f'host_{key}_ms': 0. for key in p.phase.HOST})
    profile.update({f'gpu_{key}_ms': .001 for key in p.phase.PHASES})
    sample = {'sample': 0, 'profile_seq': 1, 'cell0': 0, 'callback_rows': rows, 'prompt_rows': prompt,
              'window': 32768, 'first_needed': first, 'sample_cell': 0, 'sample_rows': 8,
              'written_rows': rows, 'skipped_rows': 0, 'per_group_sync': 0}
    index = {'manifest': {'sample_policy': 'first', 'device': 3}, 'samples': [sample], 'sample_count': 1}
    row = {'case': 'cold/' + str(prompt), 'input_sha256': 'a' * 64, 'prompt': prompt,
           'stderr_summary': f'strata serve: prompt {prompt} tokens = diagnostic\n'}
    log = ('strata mtp hidden capture: armed T8 HC4 N2048\n'
           'strata mtp hidden capture: sample=0 profile_seq=1 cell=0 rows=8 bytes_per_tensor=262144\n' +
           p.phase.PREFIX + json.dumps(profile) + '\nDONE unrelated stdout frame\n' + row['stderr_summary'])
    return index, row, log


class Admission(unittest.TestCase):
    def test_default_and_explicit_false_are_identical(self):
        self.assertEqual(p.resolve_arm(cfg(), {}), p.resolve_arm(cfg(), {'mtp_hidden_capture': False}))
        env, args, state = p.resolve_arm(cfg(), {})
        self.assertNotIn(p.CAPTURE_ENV, env)
        self.assertEqual(args, cfg()['args'])
        self.assertFalse(state)

    def test_capture_requires_boolean_state_and_named_profile(self):
        p.resolve_arm(cfg(), arm())
        for delta in ({'mtp_hidden_capture': 'true'}, {'mtp_hidden_capture': 1}, {'state': False},
                      {'env': {}}, {'env': {'STRATA_MTP_PREFILL_PROFILE': '1'}},
                      {'env': {'STRATA_MTP_PREFILL_PROFILE': 'middle', 'STRATA_STATE_HASH': '0'}}):
            with self.subTest(delta=delta), self.assertRaises(RuntimeError):
                p.resolve_arm(cfg(), dict(arm(), **delta))

    def test_direct_capture_env_and_env_key_injection_are_rejected(self):
        for value in ('0', '/arbitrary'):
            config = cfg()
            config['env'][p.CAPTURE_ENV] = value
            with self.assertRaisesRegex(RuntimeError, 'Caller-supplied'):
                p.resolve_arm(config, arm())
            candidate = arm()
            candidate['env'][p.CAPTURE_ENV] = value
            with self.assertRaisesRegex(RuntimeError, 'Caller-supplied'):
                p.resolve_arm(cfg(), candidate)
        with self.assertRaisesRegex(RuntimeError, 'variable name'):
            p.resolve_arm(cfg(), {'env': {p.CAPTURE_ENV + '=/elsewhere': ''}})

    def test_capture_needs_prior_non_capture_state_control(self):
        p.validate_capture_plan(cfg(), {'arms': [{'state': True}, arm()]})
        for arms in ([arm(), {'state': True}], [{}, arm()], [arm(), arm()]):
            with self.subTest(arms=arms), self.assertRaisesRegex(RuntimeError, 'independent'):
                p.validate_capture_plan(cfg(), {'arms': arms})


class OwnedExport(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='capture-export-test-')
        self.armout = Path(self.temp.name)
        self.binding = p.prepare_capture_bind(self.armout)
        self.root = Path(self.binding['root'])
        self.leaf = self.root / 'capture'
        self.leaf.mkdir(mode=0o700)
        (self.leaf / 'manifest.json').write_text('{}\n')
        self.binary = self.armout / 'native'
        self.binary.write_bytes(b'frozen executable fixture')
        self.cid, self.name, self.owner = 'd' * 64, 'qwen4-prefill-frontier-123', 'e' * 32

    def tearDown(self):
        self.temp.cleanup()

    def container(self):
        return [{'Id': self.cid, 'Name': '/' + self.name, 'Image': p.q.IMAGE,
                 'State': {'Running': True},
                 'Config': {'Image': p.q.IMAGE, 'User': '', 'Entrypoint': ['/qualified-strata'],
                            'Env': [p.CAPTURE_ENV + '=' + p.CAPTURE_LEAF],
                            'Labels': {'qwen4.prefill.frontier': 'owned', 'qwen4.qualification.owner': self.owner}},
                 'Mounts': [{'Type': 'bind', 'Source': self.binding['root'], 'Destination': p.CAPTURE_ROOT, 'RW': True},
                            {'Type': 'bind', 'Source': str(self.binary), 'Destination': '/qualified-strata', 'RW': False}]}]

    def test_fixed_leaf_export_and_permissions(self):
        before = (self.leaf / 'manifest.json').read_bytes()
        result = exporter.export_owned_capture(self.root, os.getuid(), os.getgid(), writer_uid=os.getuid())
        self.assertEqual(result['root_inode'], self.binding['root_inode'])
        self.assertEqual(result['regular_files'], 1)
        self.assertEqual((self.leaf / 'manifest.json').read_bytes(), before)
        self.assertEqual(stat.S_IMODE((self.leaf / 'manifest.json').stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(self.leaf.stat().st_mode), 0o700)

    def test_links_or_foreign_entries_fail_before_any_chown(self):
        outside = self.armout / 'outside'
        outside.write_bytes(b'untouched')
        for kind in ('symlink', 'hardlink', 'foreign_name', 'subdirectory', 'foreign_sibling'):
            target = self.leaf / ('other' if kind == 'foreign_name' else 'sample-0000.hn.f32')
            if kind == 'symlink': target.symlink_to(outside)
            elif kind == 'hardlink': os.link(outside, target)
            elif kind == 'subdirectory': target.mkdir()
            elif kind == 'foreign_sibling':
                target = self.root / 'other'
                target.write_bytes(b'foreign')
            else: target.write_bytes(b'foreign')
            with self.subTest(kind=kind), mock.patch.object(exporter.os, 'fchown') as chown:
                with self.assertRaises((RuntimeError, OSError)):
                    exporter.export_owned_capture(self.root, os.getuid(), os.getgid(), writer_uid=os.getuid())
                chown.assert_not_called()
            if target.is_dir(): target.rmdir()
            else: target.unlink()
            self.assertEqual(outside.read_bytes(), b'untouched')

    def test_wrong_writer_owner_refuses_without_mutation(self):
        with mock.patch.object(exporter.os, 'fchown') as chown:
            with self.assertRaisesRegex(RuntimeError, 'ownership'):
                exporter.export_owned_capture(self.root, os.getuid(), os.getgid(), writer_uid=os.getuid() + 1)
            chown.assert_not_called()

    def test_inspect_rejects_wrong_owner_image_mount_and_capture_path(self):
        self.assertEqual(p.verify_capture_container(self.container(), self.name, self.owner, self.binding, self.binary), self.cid)
        candidates = []
        c = self.container(); c[0]['Config']['Labels']['qwen4.qualification.owner'] = 'foreign'; candidates.append(c)
        c = self.container(); c[0]['Image'] = 'other'; candidates.append(c)
        c = self.container(); c[0]['State']['Running'] = False; candidates.append(c)
        c = self.container(); c[0]['Mounts'][0]['Source'] = str(self.armout); candidates.append(c)
        c = self.container(); c[0]['Mounts'][1]['RW'] = True; candidates.append(c)
        c = self.container(); c[0]['Mounts'].append({'Type': 'bind', 'Source': str(self.armout),
                                                  'Destination': p.CAPTURE_LEAF, 'RW': False}); candidates.append(c)
        c = self.container(); c[0]['Config']['Env'] = [p.CAPTURE_ENV + '=/foreign']; candidates.append(c)
        for c in candidates:
            with self.subTest(container=c), self.assertRaises(RuntimeError):
                p.verify_capture_container(c, self.name, self.owner, self.binding, self.binary)

    def test_export_exec_uses_verified_immutable_id_and_only_numeric_ids(self):
        inspect_result = SimpleNamespace(returncode=0, stdout=json.dumps(self.container()), stderr='')
        expected = {'status': 'OWNED_CAPTURE_EXPORTED', 'uid': os.getuid(), 'gid': os.getgid(),
                    'root_device': self.binding['root_device'], 'root_inode': self.binding['root_inode'],
                    'leaf_inode': self.leaf.stat().st_ino}
        exec_result = SimpleNamespace(returncode=0, stdout=json.dumps(expected), stderr='')
        native = SimpleNamespace(name=self.name, owner=self.owner)
        with mock.patch.object(p.subprocess, 'run', side_effect=[inspect_result, exec_result]) as command:
            result = p.export_capture(native, self.binding, self.binary)
        args = command.call_args_list[1].args[0]
        self.assertEqual(args[:7], ['docker', 'exec', '--user', '0:0', self.cid, 'python3', '-c'])
        self.assertEqual(args[-2:], [str(os.getuid()), str(os.getgid())])
        self.assertEqual(len(args), 10)
        self.assertEqual(result['container_id'], self.cid)
        bad = self.container(); bad[0]['Config']['Labels']['qwen4.qualification.owner'] = 'foreign'
        with mock.patch.object(p.subprocess, 'run', return_value=SimpleNamespace(returncode=0, stdout=json.dumps(bad))) as command:
            with self.assertRaises(RuntimeError):
                p.export_capture(native, self.binding, self.binary)
            self.assertEqual(command.call_count, 1)


class LogBinding(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='capture-log-test-')
        self.log = Path(self.temp.name) / 'native.log'
        self.index, self.row, self.text = sample_fixture()
        self.log.write_text(self.text)

    def tearDown(self):
        self.temp.cleanup()

    def test_exact_profile_completion_request_match(self):
        matches = p.match_capture_log(self.index, [self.row], self.log, 'first')
        self.assertEqual(matches, [{'sample': 0, 'profile_seq': 1, 'case': 'cold/32768',
                                   'input_sha256': 'a' * 64, 'prompt_rows': 32768, 'sample_cell': 0, 'sample_rows': 8}])

    def test_missing_marker_summary_or_profile_and_bad_framing_fail(self):
        cases = [self.text.replace('strata mtp hidden capture: sample=0', 'lost sample=0'),
                 self.text.replace(self.row['stderr_summary'], ''),
                 self.text.replace(p.phase.PREFIX, 'missing profile: '),
                 self.text.replace(p.phase.PREFIX, 'PP interleaved ' + p.phase.PREFIX)]
        for text in cases:
            self.log.write_text(text)
            with self.subTest(text=text[:80]), self.assertRaises((RuntimeError, ValueError)):
                p.match_capture_log(self.index, [self.row], self.log, 'first')

    def test_mismatched_sample_prompt_frontier_and_unbound_index_fail(self):
        for key, value in (('sample_cell', 8), ('prompt_rows', 65536), ('first_needed', 0), ('profile_seq', 2)):
            candidate = copy.deepcopy(self.index)
            candidate['samples'][0][key] = value
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                p.match_capture_log(candidate, [self.row], self.log, 'first')
        candidate = copy.deepcopy(self.index)
        candidate['samples'].append(dict(candidate['samples'][0], profile_seq=2, sample=1))
        with self.assertRaisesRegex(RuntimeError, 'exactly one'):
            p.match_capture_log(candidate, [self.row], self.log, 'first')


class DriverOrdering(unittest.TestCase):
    def test_export_and_index_precede_container_removal_and_all_gates_bind_receipt(self):
        with tempfile.TemporaryDirectory(prefix='capture-driver-test-') as directory:
            root = Path(directory)
            model = root / 'model'; model.mkdir()
            binary = root / 'native'; binary.write_bytes(b'CPU fixture, never executed')
            config = root / 'config.json'; config.write_text(json.dumps(cfg()))
            ids = [7] * 32768
            fixtures = root / 'fixtures.json'; fixtures.write_text(json.dumps({'32768': {'ids': ids, 'sha256': p.q.ids_sha(ids)}}))
            common = {'binary': str(binary), 'elf_sha256': p.q.sha(binary), 'state': True}
            plan = {'cold': [32768], 'arms': [dict(common, name='CONTROL', source_commit='a' * 40),
                    dict(common, **arm(), name='CAPTURE', source_commit='b' * 40)]}
            plan_path = root / 'plan.json'; plan_path.write_text(json.dumps(plan))
            args = SimpleNamespace(out=str(root / 'out'), config=str(config), config_sha256=p.q.sha(config),
                                   plan=str(plan_path), fixtures=str(fixtures), mount=[str(model)])
            events, instances = [], []
            index, template, capture_log = sample_fixture()
            class Native:
                def __init__(self, cmd, name, owner, log, timeout):
                    self.name, self.owner, self.cmd, self.log = name, owner, cmd, Path(log)
                    self.capture = any(p.CAPTURE_ENV + '=' in x for x in cmd)
                    self.info, self.alive = {'prefill_pipe': '512'}, True
                    instances.append(self)
                def ready(self, timeout): pass
                def request(self, received, cap, ckpt, pipe, case, state, timeout):
                    assert received == ids and pipe is None and state is True
                    row = dict(template, input_sha256=p.q.ids_sha(ids), tokens=[1], finish='length',
                               reused=0, read_n=len(ids), accept=1, offered=1, pp_ms=1., generated=1)
                    self.log.write_text(capture_log if self.capture else template['stderr_summary'])
                    return row
                def close(self, ok):
                    events.append(('close', self.capture, ok)); self.alive = False
            class NoTelemetry:
                def __init__(self, out): pass
                def __enter__(self): return self
                def __exit__(self, *args): pass
            def do_export(native, binding, frozen_binary):
                self.assertTrue(native.alive)
                self.assertEqual(frozen_binary, str(binary))
                self.assertFalse(Path(binding['leaf']).exists())
                events.append(('export', True))
                return {'status': 'OWNED_CAPTURE_EXPORTED'}
            def do_index(path):
                self.assertTrue(instances[-1].alive)
                events.append(('index', True))
                if getattr(self, 'index_should_fail', False):
                    raise ValueError('incomplete capture fixture')
                return index
            with mock.patch.dict(os.environ, {'QWEN4_LAB_NAME': 'qwen4-prefill-frontier-123'}), \
                 mock.patch.object(p, 'Telemetry', NoTelemetry), mock.patch.object(p.q, 'Native', Native), \
                 mock.patch.object(p, 'export_capture', side_effect=do_export), \
                 mock.patch.object(p.hidden, 'index_capture', side_effect=do_index), \
                 mock.patch.object(p.q, 'compare', return_value={'committed_state_compared': True}) as owner_gate, \
                 mock.patch.object(p.mtp, 'compare', return_value={'status': 'EXACT'}) as raw_mtp_gate, \
                 mock.patch.object(p.q, 'compact', side_effect=lambda row: {'case': row['case']}):
                p.run(args)
                self.index_should_fail = True
                args.out = str(root / 'failed-out')
                with self.assertRaisesRegex(ValueError, 'incomplete capture'):
                    p.run(args)
            self.assertEqual(events, [('close', False, True), ('export', True), ('index', True), ('close', True, True),
                                      ('close', False, True), ('export', True), ('index', True), ('close', True, False)])
            self.assertEqual(owner_gate.call_count, 1)
            self.assertEqual(raw_mtp_gate.call_count, 1)
            self.assertFalse((root / 'failed-out/summary.private.json').exists())
            self.assertFalse((root / 'failed-out/CAPTURE/capture-bound.private.json').exists())
            control, candidate = instances[:2]
            self.assertFalse(any(p.CAPTURE_ROOT in item for item in control.cmd))
            self.assertEqual(sum(item.endswith(':' + p.CAPTURE_ROOT + ':rw') for item in candidate.cmd), 1)
            receipt = json.loads((root / 'out/CAPTURE/capture-bound.private.json').read_text())
            self.assertEqual(receipt['status'], 'MTP_HIDDEN_CAPTURE_PARITY_PASS')
            self.assertEqual(receipt['source_commit'], 'b' * 40)
            self.assertEqual(receipt['elf_sha256'], p.q.sha(binary))
            self.assertEqual(receipt['samples'][0]['input_sha256'], p.q.ids_sha(ids))
            self.assertEqual(receipt['native_log_sha256'], p.q.sha(root / 'out/CAPTURE/native.private.log'))


if __name__ == '__main__':
    unittest.main()
