#!/usr/bin/env python3
"""Host-only faults for the fresh selected-runtime/frozen-replay boundary."""
import copy
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import agentops_http_selected as S
import agentops_http_window as W
from agentops_http_candidate import encoded, digest, write, sha


class SelectedBoundary(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(); self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name); self.out = self.root / 'result'
        self.identity = {'source_commit': '1' * 40, 'elf_sha256': '2' * 64, 'config_sha256': '3' * 64}
        self.tasks = {name: digest(name.encode()) for name in W.TASKS}
        self.binding = {'implementation_sha256': '4' * 64, 'source_commit': '5' * 40,
                        'image_sha256': 'sha256:' + '6' * 64, 'tasks': self.tasks}
        self.package = {'kind': 'agentops-exact-http-requests', 'rows': [
            {'request_sha256': digest(str(i).encode()), 'expected_usage': {'prompt_tokens': 20 + i}}
            for i in range(28)]}
        self.package_path = self.root / 'previously-frozen.json'; write(self.package_path, self.package, fresh=True)
        self.production = {'source_commit': self.identity['source_commit'], 'binary': {'sha256': self.identity['elf_sha256']},
            'config': {'sha256': self.identity['config_sha256']}, 'model': 'synthetic-model'}
        self.policy = {'context': 350000, 'spec': 4}
        self.state = {'status': 'PASS', 'model': 'synthetic-model', 'container_id': '7' * 64, 'binding': {
            'elf_sha256': self.identity['elf_sha256'], 'config_sha256': self.identity['config_sha256'],
            'loaded': True, 'idle': True, 'auth': True, 'runtime_policy': self.policy, 'pid': 123, 'start_ticks': '45'}}
        witness = {'kind': 'agentops-rendered-input-witness', 'config_sha256': self.identity['config_sha256'],
            'package_sha256': sha(self.package_path), 'renderer': {'scope': 'synthetic'}, 'rows': [
                {'request_sha256': r['request_sha256'], 'token_count': r['expected_usage']['prompt_tokens'],
                 'token_ids_sha256': digest(('tokens' + str(i)).encode())} for i, r in enumerate(self.package['rows'])]}
        self.witness = {'status': 'PASS', 'binding': self.state['binding'], 'witness': witness}
        self.lease = '8' * 64
        self.manifest = {'schema': 1, 'kind': 'agentops-owned-http-packet', 'recipe': {'production': self.production,
            'harness_implementation_sha256': self.binding['implementation_sha256'], 'lease': {'sha256': self.lease}}}
        self.manifest_path = self.root / 'manifest.json'; write(self.manifest_path, self.manifest, fresh=True)
        qualification = {'kind': 'agentops-cpu-qualification', 'status': 'PASS',
            'implementation_sha256': self.binding['implementation_sha256'], 'image_sha256': self.binding['image_sha256'],
            'tasks': [{'task_id': n, 'task_sha256': h, 'initial_fails': True, 'reference_passes': True} for n, h in self.tasks.items()]}
        qualpath = self.root / 'qualification.json'; write(qualpath, qualification, fresh=True)
        self.binding['qualification_sha256'] = sha(qualpath)
        self.plan = {'schema': 1, 'kind': 'agentops-selected-fixed-replay-plan', 'ssh': {'argv': ['ssh'], 'host': 'example'},
            'remote_packet': '/synthetic/packet', 'selected_port': 8080, 'wrapper_source_commit': '9' * 40,
            'manifest': {'path': str(self.manifest_path), 'sha256': sha(self.manifest_path)},
            'harness': {'directory': '/synthetic/harness', 'implementation_sha256': self.binding['implementation_sha256'],
                'source_commit': self.binding['source_commit'], 'qualification': {'path': str(qualpath), 'sha256': sha(qualpath)}},
            'recovery_lease_sha256': self.lease,
            'replay_package': {'path': str(self.package_path), 'sha256': sha(self.package_path)}, 'replay_request_count': 28}
        self.plan_path = self.root / 'plan.json'; write(self.plan_path, self.plan, fresh=True)

    def record(self, mode):
        common = {'identity': self.identity, 'implementation_sha256': self.binding['implementation_sha256'],
            'tasks': self.tasks, 'sampling': W.SAMPLING, 'limits': W.LIMITS, 'runtime_policy': self.policy, 'status': 'PASS'}
        if mode == 'live':
            return {**common, 'kind': 'agentops-live', 'model': 'synthetic-model', 'image_sha256': self.binding['image_sha256'],
                'results': [{'task_id': name, 'status': 'success', 'reason': 'complete', 'totals': {'counts_complete': True}}
                            for name in W.TASKS]}
        return {**common, 'kind': 'agentops-replay', 'package_sha256': sha(self.package_path),
            'input_witness_sha256': digest(encoded(self.witness['witness'])),
            'rows': [{'application_exact': True, 'usage_exact': True, 'counters_exact': True} for _ in range(28)]}

    def run_fake(self, failure=False):
        owner = self
        class Process:
            def __init__(self): self.stdin = io.BytesIO(); self.returncode = None; self.terminated = False
            def poll(self): return self.returncode
            def wait(self, timeout=None): self.returncode = 0; return 0
            def terminate(self): self.terminated = True; self.returncode = 0
            def kill(self): self.returncode = -9
        hold, tunnel = Process(), Process()
        class Output:
            error = None
            thread = mock.Mock()
            def __init__(self, *_): pass
            def message(self, prefix, _):
                if prefix.endswith(b'READY '):
                    return {'status': 'READY', 'before': owner.state, 'both_installed_locks': True, 'recovery_lease_sha256': owner.lease}
                return {'status': 'COMPLETE', 'before': owner.state, 'after': owner.state, 'both_installed_locks': True,
                    'recovery_lease_sha256': owner.lease, 'selected_service_changed': False}
        invocations = []
        def monitored(argv, *_):
            mode = argv[2]; invocations.append(argv)
            if failure: raise RuntimeError('synthetic protocol interruption')
            out = Path(argv[argv.index('--out') + 1]); out.mkdir()
            write(out / 'run.json', self.record(mode), fresh=True)
            if mode == 'live':
                (out / 'private').mkdir(); write(out / 'private/replay.json', {'not_the_frozen_package': True}, fresh=True)
            else:
                self.assertEqual(argv[argv.index('--record') + 1], str(self.package_path))
                witness = S.load(argv[argv.index('--input-witness') + 1])
                self.assertEqual(witness, self.witness['witness'])
            return 0
        def inputs(plan): plan['_manifest'] = self.manifest; return self.manifest, self.package, self.package_path
        with mock.patch.object(S, 'inputs', side_effect=inputs), mock.patch.object(S, 'local_binding', return_value=(object(), self.binding)), \
             mock.patch.object(S.subprocess, 'Popen', return_value=hold), mock.patch.object(W, 'LeaseOutput', Output), \
             mock.patch.object(W, 'remote_json', return_value=self.witness), mock.patch.object(W, 'fetch_credential', return_value='synthetic-key'), \
             mock.patch.object(W, 'open_forward', return_value=tunnel), mock.patch.object(W, 'run_monitored', side_effect=monitored), \
             mock.patch.object(W, 'sandboxes', return_value={'containers': [], 'volumes': []}), mock.patch.object(S.signal, 'signal'):
            code = S.window(self.plan_path, self.out)
        self.assertTrue(tunnel.terminated)
        return code, invocations

    def ref(self):
        return {'harness': self.plan['harness'], 'reference': {'kind': S.KIND, 'directory': str(self.out),
            'files': {name: sha(self.out / name) for name in S.FILES}, 'replay_package': self.plan['replay_package'],
            'supervisor': {'path': S.__file__, 'sha256': sha(S.__file__), 'source_commit': self.plan['wrapper_source_commit']}}}

    def validate(self):
        with mock.patch.object(S, 'source_binding'):
            return W.reference(self.ref())

    def change(self, name, update):
        p = self.out / name; value = S.load(p); update(value); write(p, value)

    def test_fresh_live_uses_explicit_old_replay_and_closed_reference(self):
        code, argv = self.run_fake(); self.assertEqual(code, 0); self.assertEqual(len(argv), 3)
        result = self.validate()
        self.assertEqual(result['scope']['kind'], S.KIND)
        self.assertEqual(result['package_path'], str(self.package_path))
        self.assertEqual(result['identity'], self.identity)

    def test_protocol_failure_is_not_pass_and_still_closes_owner(self):
        code, argv = self.run_fake(failure=True); self.assertEqual(code, 1); self.assertEqual(len(argv), 1)
        receipt = S.load(self.out / 'receipt.private.json')
        self.assertEqual(receipt['qualification'], 'FAIL'); self.assertEqual(receipt['hold_exit'], 0)
        self.assertTrue(receipt['owned_forward_closed']); self.assertEqual(receipt['sandboxes_after'], {'containers': [], 'volumes': []})

    def test_old_harness_and_wrong_identity_never_become_new_reference(self):
        self.run_fake()
        for field, value in [('implementation_sha256', 'a' * 64), ('identity', {**self.identity, 'config_sha256': 'b' * 64})]:
            p = self.out / 'live-r0/run.json'; original = p.read_bytes()
            self.change('live-r0/run.json', lambda x: x.__setitem__(field, value))
            with self.assertRaises(RuntimeError): self.validate()
            p.write_bytes(original)

    def test_incomplete_replay_or_raw_counter_mismatch_rejected(self):
        self.run_fake(); p = self.out / 'replay-r0/run.json'; original = p.read_bytes()
        for update in (lambda x: x['rows'].pop(), lambda x: x['rows'][5].__setitem__('counters_exact', False),
                       lambda x: x.__setitem__('input_witness_sha256', 'c' * 64)):
            self.change('replay-r0/run.json', update)
            with self.assertRaises(RuntimeError): self.validate()
            p.write_bytes(original)

    def test_closure_and_actual_policy_cannot_be_forged(self):
        self.run_fake(); p = self.out / 'receipt.private.json'; original = p.read_bytes()
        for update in (lambda x: x.__setitem__('hold_exit', 1), lambda x: x.__setitem__('owned_forward_closed', False),
                       lambda x: x['production_after']['binding'].__setitem__('pid', 124),
                       lambda x: x['local_binding'].__setitem__('image_sha256', 'sha256:' + 'd' * 64)):
            self.change('receipt.private.json', update)
            with self.assertRaises(RuntimeError): self.validate()
            p.write_bytes(original)
        for name in ('live-r0/run.json', 'live-r1/run.json', 'replay-r0/run.json'):
            self.change(name, lambda x: x.__setitem__('runtime_policy', {'context': 1}))
        with self.assertRaises(RuntimeError): self.validate()


if __name__ == '__main__': unittest.main()
