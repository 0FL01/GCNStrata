"""A winning kernel cannot inherit source64 MTP gates or a DF-only control."""
import copy
import json
import unittest
from unittest.mock import patch

import agentops_kernel_policy as K
import agentops_mtp_release as R
import test_agentops_mtp_release as fixtures
import promote_decode as P


class KernelAnnex(unittest.TestCase):
    write = fixtures.Release.write

    def setUp(self):
        fixtures.Release.setUp(self)
        self.plan['kind'] = K.PRODUCTION_KIND; del self.plan['head_transition']
        self.plan['kernel_transition'] = {'kind': K.MICRO4_PROFILE, 'environment_delta': {'STRATA_Q4_MICROPIPE': '4'}}
        df = R.load(self.root / 'candidate.json')
        self.plan['before']['config'] = self.write(self.root / 'before.json', df)
        df['env']['STRATA_Q4_MICROPIPE'] = '4'; self.write(self.root / 'candidate.json', df)
        annex = self.plan['alternate_mtp1207']; annex['kind'] = R.KERNEL_KIND
        alt = R.kernel_profile(df, annex['runtime']['path'], self.plan['kernel_transition'])
        annex['profile'].update(self.write(self.root / 'mtp1207.json', alt))
        state = R.load(self.root / 'state.json'); p = state['identity']['plan']['candidate']
        p['config_sha256'] = annex['profile']['sha256']; p['binary'] = '/fixture/new/strata'
        state['identity']['plan']['reference'] = dict(p)
        state['identity']['state_reference'] = {'verifier_capacity': 2, 'actual_window_width': 1, 'drafter': 'none'}
        cases = ('actual/base', 'hot/live-append', 'hot/detour', 'hot/remount', 'reset/control',
                 'stop/decode-control', 'stop/decode', 'stop/prefill',
                 'reset/after-decode', 'reset/after-prefill')
        state['arms'][0]['rows'] = {key: {'accept': 0, 'offered': 0} for key in cases}
        state['arms'][1]['rows'] = {key: {'finish': 'cancel' if key in ('stop/decode', 'stop/prefill') else 'length'} for key in cases}
        checks = state['arms'][1]['checks']; checks['real_draft_coverage'] = {'drafter': 'mtp', 'accepted': 9, 'offered': 11}
        for x in ('decode', 'prefill'):
            checks['own_reset_after_' + x] = {'output_ids_equal': True, 'committed_state_equal': True}
        annex['state_receipt'] = self.write(self.root / 'state.json', state)
        cap = R.load(self.root / 'capacity.json'); cap['identity']['plan'] = copy.deepcopy(state['identity']['plan'])
        cap['arms'][1]['rows'] = copy.deepcopy(cap['arms'][0]['rows'])
        annex['capacity_receipt'] = self.write(self.root / 'mtp-capacity.json', cap)
        annex['capacity_info'] = self.write(self.root / 'mtp-info.json', {
            'context': '350000', 'expert_slots': '10240', 'kv': 'int8', 'spec': '4', 'mtp_max': '0'})
        rows = []
        for i in range(28):
            generated = 400 if i < 27 else 12993 - 27 * 400
            n = 3000 if i < 27 else 90331 - 27 * 3000
            rows.append({'corpus_index': i, 'input_sha256': str(i), 'request_sha256': str(i),
                'n': n, 'read_n': n, 'reused': 0, 'cap': generated, 'tokens': [i] * generated,
                'generated': generated, 'finish': 'length', 'tail': {'experts_streamed': '0'},
                'accept': 9, 'offered': 11, 'tg_ms': 100.0, 'pp_ms': 200.0})
        for field in ('canonical_requests', 'clean_requests'):
            pth = self.root / (field + '.jsonl')
            pth.write_text(''.join(json.dumps(x) + '\n' for x in rows))
            annex[field] = {'path': str(pth), 'sha256': R.sha(pth)}
        guard = patch.object(R, 'KERNEL_CANONICAL_REQUESTS_SHA', annex['canonical_requests']['sha256'])
        guard.start(); self.addCleanup(guard.stop)
        clean = {'status': 'PASS_NATIVE_DIAGNOSTIC', 'identity': dict(self.plan['identity'],
            mode='clean', screen_cap=None, runtime_config_sha256=annex['profile']['sha256'],
            expected_drafter='mtp', expected_spec=4, expected_pipeline_windows=0, indices=list(range(28)), env=alt['env']),
            'metrics': {'requests': 28, 'generated': 12993, 'read_n': 90331, 'accepted': 28*9, 'offered': 28*11,
                        'tg_ms': 2800.0, 'pp_ms': 5600.0, 'pooled_tg_tps': 1000*12993/2800}}
        annex['clean_receipt'] = self.write(self.root / 'mtp-clean.json', clean)

    def test_fresh_kernel_annex_is_inactive_and_installs_actual_bytes(self):
        proof = R.validate_kernel(self.plan, self.root)
        self.assertTrue(proof['fresh_elf_gates']); self.assertFalse(proof['previous_elf_gates_reused'])
        self.assertFalse(proof['micro_pipeline_in_alternate']); self.assertFalse(proof['active_dflash_loads_mtp'])
        R.install(self.plan); self.assertEqual(len(R.verify_installed(self.plan, proof)), 8)

    def test_old_elf_wrong_capacity_and_unmeasured_clean_are_rejected(self):
        cases = [('state_receipt', lambda x: x['identity']['plan']['candidate'].update(elf_sha256='0'*64)),
                 ('capacity_receipt', lambda x: x['identity']['plan']['candidate'].update(source_commit='0'*40)),
                 ('capacity_info', lambda x: x.update(context='32768')),
                 ('capacity_info', lambda x: x.update(expert_slots='512')),
                 ('clean_receipt', lambda x: x['identity'].update(elf_sha256='0'*64)),
                 ('clean_receipt', lambda x: x['identity'].update(screen_cap=128)),
                 ('clean_receipt', lambda x: x['identity']['env'].update(STRATA_Q4_MICROPIPE='4')),
                 ('clean_receipt', lambda x: x['metrics'].update(tg_ms=2700.0))]
        for i, (field, change) in enumerate(cases):
            bad = copy.deepcopy(self.plan); item = bad['alternate_mtp1207'][field]; value = R.load(item['path']); change(value)
            bad['alternate_mtp1207'][field] = self.write(self.root / ('bad' + str(i) + '.json'), value)
            with self.subTest(field=field, case=i), self.assertRaises(RuntimeError): R.validate_kernel(bad, self.root)

    def test_control_survival_wrong_annex_kind_and_canonical_mutation_are_rejected(self):
        bad = copy.deepcopy(self.plan); bad['alternate_mtp1207']['kind'] = R.KIND
        with self.assertRaises(RuntimeError): R.validate_kernel(bad, self.root)
        df = R.load(self.root / 'candidate.json'); alt = R.profile(df, self.plan['alternate_mtp1207']['runtime']['path'])
        bad = copy.deepcopy(self.plan); bad['alternate_mtp1207']['profile'].update(self.write(self.root / 'mtp1207.json', alt))
        with self.assertRaises(RuntimeError): R.validate_kernel(bad, self.root)
        original = R.kernel_profile(df, self.plan['alternate_mtp1207']['runtime']['path'], self.plan['kernel_transition'])
        self.write(self.root / 'mtp1207.json', original)
        bad = copy.deepcopy(self.plan); item = bad['alternate_mtp1207']['clean_requests']; path = self.root / 'bad-rows.jsonl'
        rows = [json.loads(x) for x in R.Path(item['path']).read_text().splitlines()]; rows[0]['tokens'][0] += 1
        path.write_text(''.join(json.dumps(x) + '\n' for x in rows)); item.update(path=str(path), sha256=R.sha(path))
        with self.assertRaises(RuntimeError): R.validate_kernel(bad, self.root)

    def test_unrelated_kernel_transition_never_silently_strips_controls(self):
        df = R.load(self.root / 'candidate.json')
        with self.assertRaises(RuntimeError):
            R.kernel_profile(df, '/fixture/runtime', {'kind': K.TP_PROFILE, 'environment_delta': {'STRATA_Q4_TP_SELECTIVE': '1'}})

    def test_installed_kernel_annex_metadata_does_not_require_a_head_transition(self):
        metadata = P.alternate_release_metadata(self.plan)
        self.assertEqual(metadata, {'release_annex_kind': R.KERNEL_KIND,
                                    'kernel_transition': self.plan['kernel_transition']})
        head = {'kind': 'qwen4-dflash2-head-production-v1', 'head_transition': {'fixture': True}}
        self.assertEqual(P.alternate_release_metadata(head), {'head_transition': head['head_transition'],
                         'canonical_reference_kind': 'qwen4-same-head-t1-reference-v1'})
        original = P.alternate_release_metadata({'kind': 'qwen4-mtp1207-original-head-production-v1'})
        self.assertFalse(original['active_runtime_changed'])
        self.assertNotIn('head_transition', original)
