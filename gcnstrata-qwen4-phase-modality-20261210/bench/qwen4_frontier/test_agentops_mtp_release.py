"""MTP alternate delivery cannot relabel a DF profile or borrow its state gate."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import agentops_mtp_release as R
from agentops_http_candidate import encoded
from test_agentops_head_policy import fixture


class Release(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name); source = self.root / 'runtime'; source.mkdir()
        self.files = {}
        for name in R.M.FILES:
            path = source / name; path.write_text('fixture:' + name)
            self.files[name] = {'sha256': R.sha(path), 'bytes': path.stat().st_size}
        self.write(source / 'manifest.json', {'kind': 'qwen4-native-mtp-runtime', 'block': 40,
                   'expert_type_ids': [13, 13], 'files': self.files})
        _, df, _, head = fixture(); self.write(self.root / 'candidate.json', df)
        cfg = self.write(self.root / 'mtp1207.json', R.profile(df, str(source)))
        runtime = {'path': str(source), 'manifest': str(source / 'manifest.json'),
                   'manifest_sha256': R.sha(source / 'manifest.json')}
        identity = {'source_commit': 'a' * 40, 'elf_sha256': 'b' * 64}
        measured = dict(identity, config_sha256=cfg['sha256'], drafter='mtp', spec=4)
        cases = ('actual/base', 'hot/live-append', 'hot/detour', 'hot/remount', 'reset/control',
                 'reset/after-decode', 'reset/after-prefill')
        state = self.write(self.root / 'state.json', {'status': 'TARGET_STATE_AND_ROLLBACK_PASS',
            'production_selected': False, 'forced_reject_tested': False, 'identity': {'mode': 'state',
            'plan': {'schema': R.M.NATIVE_SCHEMA, 'mtp_weight_transition': {'candidate': runtime}, 'candidate': measured}},
            'arms': [{'arm': 'reference'}, {'arm': 'candidate', 'checks': {c: {
                'committed_state_equal': True, 'output_ids_equal': True} for c in cases}}]})
        self.write(self.root / 'capacity.json', {'status': 'CLEAN_CAPACITY_PASS', 'identity': {'plan': {'reference': measured}},
            'arms': [{'arm': 'reference', 'rows': {'capacity/349000': {'n': 349000, 'read_n': 349000,
                'generated': 16, 'reused': 0, 'tail': {'experts_streamed': '0'}}}}, {'arm': 'candidate',
                'checks': {'capacity/349000': {'output_ids_equal': True}}}]})
        prod = self.root / 'production'; release = prod / 'releases/v1'
        self.plan = {'kind': 'qwen4-dflash2-head-production-v1', 'identity': identity,
            'before': {'project_directory': str(prod)}, 'destinations': {'release': str(release), 'config': str(prod / 'configs/df.json')},
            'head_transition': head, 'installed_mounts': {str(source): [str(release / 'mtp1207'), False]},
            'native_receipts': {'capacity': 'capacity.json'}, 'alternate_mtp1207': {'kind': R.KIND,
            'runtime': runtime, 'profile': dict(cfg, installed_path=str(prod / 'configs/mtp.json'),
                                              container_alias='/src/configs/mtp.json'), 'state_receipt': state}}
        guard = patch.dict(R.M.UPDATED, {k: self.files[k]['sha256'] for k in R.M.UPDATED}); guard.start(); self.addCleanup(guard.stop)

    def write(self, path, value):
        path.write_bytes(encoded(value)); return {'path': str(path), 'sha256': R.sha(path)}

    def test_actual_files_and_profile_are_delivered_as_an_inactive_alternate(self):
        proof = R.validate(self.plan, self.root)
        self.assertFalse(proof['active_dflash_loads_mtp']); self.assertFalse(proof['alternate_selected'])
        R.install(self.plan); self.assertEqual(len(R.verify_installed(self.plan, proof)), 8)
        self.assertEqual(len(R.readback(self.plan, proof)), 7)
        altered = R.destinations(self.plan)[0]; altered.chmod(0o600); altered.write_text('corruption')
        with self.assertRaises(RuntimeError): R.verify_installed(self.plan, proof)
        with self.assertRaises(RuntimeError): R.install(self.plan)

    def test_unqualified_capacity_or_wrong_runtime_mount_is_rejected(self):
        bad = copy.deepcopy(self.plan)
        bad['installed_mounts'][bad['alternate_mtp1207']['runtime']['path']][1] = True
        with self.assertRaises(RuntimeError): R.validate(bad, self.root)
        cap = R.load(self.root / 'capacity.json'); cap['identity']['plan']['reference']['config_sha256'] = '0' * 64
        self.write(self.root / 'capacity.json', cap)
        with self.assertRaises(RuntimeError): R.validate(self.plan, self.root)

    def test_mtp_profile_cannot_keep_dflash_or_use_an_unmeasured_target(self):
        cfg = R.load(self.root / 'mtp1207.json'); cfg['env']['STRATA_DFLASH2'] = '/extra/drafter'
        self.plan['alternate_mtp1207']['profile'].update(self.write(self.root / 'mtp1207.json', cfg))
        with self.assertRaises(RuntimeError): R.validate(self.plan, self.root)
        df = R.load(self.root / 'candidate.json'); df['args'].extend(['--mtp', '/old/mtp'])
        with self.assertRaises(RuntimeError): R.profile(df, '/new/mtp')

    def test_original_head_annex_requires_its_measured_candidate_capacity_arm(self):
        plan = copy.deepcopy(self.plan)
        plan['kind'] = 'qwen4-mtp1207-original-head-production-v1'
        del plan['head_transition']
        with self.assertRaises(RuntimeError): R.validate(plan, self.root)
        with self.assertRaises((RuntimeError, KeyError)): R.validate_original(plan, self.root)
        cap = R.load(self.root / 'capacity.json')
        cap['identity']['plan']['candidate'] = cap['identity']['plan'].pop('reference')
        cap['arms'][1]['rows'] = copy.deepcopy(cap['arms'][0]['rows'])
        self.write(self.root / 'capacity.json', cap)
        proof = R.validate_original(plan, self.root)
        self.assertEqual(proof['capacity_arm'], 'candidate')
        self.assertFalse(proof['alternate_selected'])
        plan['head_transition'] = self.plan['head_transition']
        with self.assertRaises(RuntimeError): R.validate_original(plan, self.root)


if __name__ == '__main__': unittest.main()
