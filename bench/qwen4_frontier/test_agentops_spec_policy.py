import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'tools' / 'agentops'))
import agentops_spec_policy as s
import harness as h
from protocol import canonical_message


class PolicyTest(unittest.TestCase):
    def configs(self):
        base = {'exe': '/qualified-strata', 'log': '/dev/stderr', 'model': 'target',
                'args': ['--spec', '4', '--pipeline-windows', '0', '--prompt-cache', '0',
                         '--mtp', '/model/mtp', '--mtp-window', '32768', '--native', '/model/trunk.gguf'],
                'env': dict(s.MTP_ENV, STRATA_HC_SPLIT='4')}
        policy = {'kind': s.PROFILE, 'drafter': {'path': '/draft/model-Q4_0.gguf', 'sha256': 'a' * 64},
                  'companions': {key: {'path': '/draft/model-' + key + '.gguf', 'sha256': 'b' * 64}
                                 for key in ('Q8_0', 'BF16')}}
        candidate = copy.deepcopy(base)
        candidate['args'] = ['--spec', '8', '--pipeline-windows', '0', '--prompt-cache', '0', '--native', '/model/trunk.gguf']
        candidate['env'] = {'STRATA_HC_SPLIT': '4', 'STRATA_DFLASH2': '/draft/model-Q4_0.gguf',
                            'STRATA_DFLASH2_TARGET': '/model/trunk.gguf', 'STRATA_DFLASH2_QWEN_HEAD': 'q8',
                            'STRATA_DFLASH2_QWEN_PROFILE': 'mixed', 'STRATA_DFLASH2_QWEN_FAST': '1', 'STRATA_DFLASH2_T': '0'}
        return base, candidate, policy

    def test_exact_transition_only(self):
        base, candidate, policy = self.configs()
        self.assertEqual(len(s.config_transition(base, candidate, policy)), 6)
        for mutate in (lambda c: c['args'].extend(['--mtp', '/other']),
                       lambda c: c['env'].update(STRATA_DFLASH2_T='8'),
                       lambda c: c['env'].update(STRATA_Q4_HC_CHUNK4='1'),
                       lambda c: c.update(model='other')):
            changed = copy.deepcopy(candidate)
            mutate(changed)
            with self.assertRaises(RuntimeError):
                s.config_transition(base, changed, policy)

    def replay(self, root):
        request = {'model': 'target', 'messages': [{'role': 'user', 'content': 'fixture'}]}
        message = {'role': 'assistant', 'content': 'result'}
        usage = {'prompt_tokens': 10, 'completion_tokens': 3, 'total_tokens': 13}
        observation = {'fresh_tokens': 10, 'reused_tokens': 0, 'output_tokens': 3, 'engine_generated': 3,
                       'draft_offered': 3, 'draft_accepted': 1, 'decode_ms': 20.0, 'prefill_ms': 10.0,
                       'http_s': .04, 'ttft_s': .02, 'history': {}}
        frozen = {'task_id': 'fixture', 'index': 1, 'request': request, 'request_sha256': s.digest(s.encoded(request)),
                  'expected_message': message, 'expected_usage': usage,
                  'expected_observation': dict(observation, finish_reason='stop')}
        package = {'kind': 'agentops-exact-http-requests', 'schema': 1, 'rows': [frozen]}
        row = dict(observation, task_id='fixture', index=1, request_sha256=frozen['request_sha256'],
                   input_ids_sha256='b' * 64, application_exact=True, usage_exact=True, counters_exact=True)
        base = {'kind': 'agentops-replay', 'status': 'PASS', 'implementation_sha256': 'i', 'tasks': {},
                'sampling': {}, 'limits': {}, 'package_sha256': s.digest(package), 'rows': [row],
                'runtime_policy': {'spec': 4, 'context': 350000}, 'input_witness_sha256': 'w'}
        base['totals'] = h.aggregate(base['rows'])
        candidate = copy.deepcopy(base)
        candidate.update(status='MISMATCH', runtime_policy={'spec': 8, 'context': 350000})
        candidate['rows'][0].update(draft_offered=14, draft_accepted=5, counters_exact=False)
        candidate['totals'] = h.aggregate(candidate['rows'])
        response = {'request_sha256': frozen['request_sha256'], 'usage': usage, 'message': message,
                    'finish_reason': 'stop', 'model': 'target'}
        (root / 'response-0001.json').write_text(json.dumps(response))
        return base, candidate, package

    def test_only_draft_counter_change_passes_with_raw_mismatch_retained(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a, b, package = self.replay(root)
            result = s.replay_compare(a, b, package, root, canonical_message, h.aggregate)
            self.assertEqual(result['status'], 'EXACT_TARGET_WORK_PASS')
            self.assertEqual(result['raw_harness_status'], 'MISMATCH')
            self.assertEqual(b['status'], 'MISMATCH')
            self.assertEqual(result['candidate_totals']['tg_tps'], 150.0)

    def test_wrong_work_finish_input_or_pooled_total_rejected(self):
        for field in ('work', 'finish', 'input', 'total', 'policy', 'verdict'):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                a, b, package = self.replay(root)
                if field == 'work': b['rows'][0]['engine_generated'] -= 1
                if field == 'input': b['rows'][0]['input_ids_sha256'] = 'c' * 64
                if field == 'total': b['totals']['tg_tps'] += 1
                if field == 'policy': b['runtime_policy']['context'] = 32768
                if field == 'verdict': b['rows'][0]['counters_exact'] = True
                if field == 'finish':
                    path = root / 'response-0001.json'
                    value = json.loads(path.read_text())
                    value['finish_reason'] = 'length'
                    path.write_text(json.dumps(value))
                with self.assertRaises(RuntimeError):
                    s.replay_compare(a, b, package, root, canonical_message, h.aggregate)

    def test_observed_transition_keeps_normalized_profile(self):
        a = {'runtime_policy': {'spec': 4, 'mtp_max': 0}, 'argv_sha256': 'a', 'environment_sha256': 'e'}
        b = {'runtime_policy': {'spec': 8, 'mtp_max': 0}, 'base_argv_sha256': 'a', 'base_environment_sha256': 'e'}
        s.runtime_transition(a, b)
        b['base_argv_sha256'] = 'different'
        with self.assertRaises(RuntimeError): s.runtime_transition(a, b)

    def test_http_candidate_requires_explicit_policy_and_readonly_drafter(self):
        import agentops_http_candidate as c
        from test_agentops_http_candidate import Fixtures
        base, candidate, policy = self.configs()
        delta = s.config_transition(base, candidate, policy)
        c.config_delta(base, candidate, delta, policy)
        with self.assertRaises(RuntimeError): c.config_delta(base, candidate, delta)
        root = Path('/private/new-packet')
        manifest = Fixtures.manifest(root)
        manifest['recipe']['candidate'] = {'speculative_policy': policy}
        compose = c.compose_text(Fixtures.compose(), root, manifest['recipe'], manifest['packet_id'])
        for artifact in s.artifact_closure(policy):
            self.assertIn(c.bind_text(artifact['path'], artifact['path']), compose)
        self.assertEqual(compose.count('create_host_path: false'), 7)

    def test_mixed_dependency_closure_rejects_missing_or_wrong_siblings(self):
        base, candidate, policy = self.configs()
        self.assertEqual(len(s.artifact_closure(policy)), 3)
        for mutation in (lambda p: p.pop('companions'),
                         lambda p: p['companions'].pop('BF16'),
                         lambda p: p['companions']['Q8_0'].update(path='/draft/wrong-Q8_0.gguf'),
                         lambda p: p['drafter'].update(path='/draft/model.gguf'),
                         lambda p: p['companions']['BF16'].update(sha256='not-a-hash')):
            bad = copy.deepcopy(policy);mutation(bad)
            with self.assertRaises(RuntimeError):s.config_transition(base, candidate, bad)


    def test_original_native_policy_requires_its_whole_artifact_directory(self):
        _, _, policy = self.configs()
        original = {'kind': policy['kind'], 'drafter': policy['drafter']}
        self.assertTrue(s.state_policy_matches(policy, policy, []))
        self.assertTrue(s.state_policy_matches(original, policy, ['/model', '/draft']))
        self.assertFalse(s.state_policy_matches(original, policy, []))
        self.assertFalse(s.state_policy_matches(original, policy, ['/draft/model-Q4_0.gguf']))
        self.assertFalse(s.state_policy_matches(original, policy, None))
        bad = copy.deepcopy(original);bad['drafter']['sha256'] = 'f' * 64
        self.assertFalse(s.state_policy_matches(bad, policy, ['/draft']))


if __name__ == '__main__':
    unittest.main()
