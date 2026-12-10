"""Admission boundaries for a new numerical production target."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agentops_numerical_promotion as P


class NumericalReleaseAdmission(unittest.TestCase):
    def plan(self):
        return {'kind': P.KIND, 'numerical_transition': copy.deepcopy(P.TRANSITION),
                'own_replay_contract': copy.deepcopy(P.N.ADAPTIVE_REPLAY_CONTRACT),
                'thresholds': dict(P.THRESHOLDS)}

    def test_old_profiles_and_incomplete_combinations_cannot_enter(self):
        P.transition(self.plan())
        for field, value in (('kind', 'qwen4-dflash2-kernel-production-v1'),
                             ('numerical_transition', {'kind': P.N.W4A4_G16_PROFILE,
                                'environment_delta': {'STRATA_Q4_W4A4': 'g16'}}),
                             ('own_replay_contract', None),
                             ('thresholds', dict(P.THRESHOLDS, max_prefill_ratio=1.1))):
            value_plan = self.plan(); value_plan[field] = value
            with self.subTest(field=field), self.assertRaises(RuntimeError): P.transition(value_plan)
        for field in ('kernel_transition', 'head_transition', 'alternate_mtp1207'):
            value_plan = self.plan(); value_plan[field] = {}
            with self.subTest(field=field), self.assertRaises(RuntimeError): P.transition(value_plan)

    def test_raw_inventory_rejects_omission_extra_and_symlink(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); (root/'a').write_bytes(b'actual raw evidence')
            expected = {'a': P.sha(root/'a')}
            P.file_set(root, expected)
            (root/'extra').write_bytes(b'unreviewed')
            with self.assertRaises(RuntimeError): P.file_set(root, expected)
            (root/'extra').unlink(); (root/'a').rename(root/'real'); (root/'a').symlink_to(root/'real')
            with self.assertRaises(RuntimeError): P.file_set(root, expected)
            with self.assertRaises(RuntimeError): P.file_set(root, {'../escape': expected['a']})

    def test_closure_requires_exact_independent_review(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            value={'status':'RAW_PASS','original_receipts_unchanged':True}
            (root/'evidence.json').write_text(json.dumps(value))
            review={'status':'REVIEW_PASS','closure_sha256':P.sha(root/'evidence.json'),
                    'gpu_execution':False,'service_actions':False}
            target=root/'evidence-root-review.json';target.write_text(json.dumps(review))
            self.assertEqual(P.reviewed_closure(root,'evidence','RAW_PASS','REVIEW_PASS'),value)
            value['status']='FAIL';(root/'evidence.json').write_text(json.dumps(value))
            with self.assertRaises(RuntimeError):P.reviewed_closure(root,'evidence','RAW_PASS','REVIEW_PASS')

    def test_running_or_foreign_campaign_cannot_promote(self):
        before={'source_commit':'a'*40,'binary':{'sha256':'b'*64},'config':{'sha256':'c'*64}}
        identity={'source_commit':before['source_commit'],'elf_sha256':'b'*64,'config_sha256':'c'*64}
        closed={'status':'CLOSED_RECOVERED_SELECTED_PRODUCTION','campaign':'R13','lease_exit':0,
                'worker':{'error':None,'stopping':False,'stop_reason':None,'pending_jobs':[],
                          'unresolved_jobs':[],'jobs_completed':1},
                'counts':{'unresolved':0,'timed_out':0,'submitted':1},
                'production':{'identity':identity,'healthy_loaded_idle':True,'old_owner_processes_gone':True,
                    'selection_changed':False,'authenticated_smoke_and_unauthenticated_rejection':True},
                'results':[{'cleanup_error':None,'timed_out':False}]}
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'closure.json'
            def check(value):
                path.write_text(json.dumps(value))
                P.campaign_closed({'before':before,'campaign_closure':{'path':str(path),'sha256':P.sha(path)}})
            check(closed)
            changes=[lambda x:x.update(lease_exit=1),lambda x:x['counts'].update(unresolved=1),
                lambda x:x['production'].update(old_owner_processes_gone=False),
                lambda x:x['production'].update(selection_changed=True),
                lambda x:x['production']['identity'].update(elf_sha256='f'*64),
                lambda x:x['results'][0].update(cleanup_error='held GPU allocation')]
            for change in changes:
                bad=copy.deepcopy(closed);change(bad)
                with self.assertRaises(RuntimeError):check(bad)


if __name__ == '__main__': unittest.main()
