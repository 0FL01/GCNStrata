import copy
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import agentops_phase_router_promotion as P


class Admission(unittest.TestCase):
    def test_exact_kind_delta_and_runtime(self):
        plan=dict(kind=P.KIND,numerical_transition=P.TRANSITION,thresholds=P.THRESHOLDS,
            own_replay_contract=P.N.ADAPTIVE_REPLAY_CONTRACT,identity=P.IDENTITY,harness_implementation_sha256=P.HARNESS,
            before=dict(source_commit=P.REFERENCE['source_commit'], binary=dict(sha256=P.REFERENCE['elf_sha256']),config=dict(sha256=P.REFERENCE['config_sha256'])),
            router_evidence=dict(native_closure={},reference_receipt={},candidate_receipt={}))
        P.transition(plan)
        for key,value in [('thresholds',dict(P.THRESHOLDS,min_live_gain=1.0)),('numerical_transition',{'kind':P.N.PHASE_ROUTER_PROFILE,'environment_delta':{'STRATA_Q4_ROUTER_F32':'1'}}),
                          ('kind','qwen4-dflash2-numerical-production-v1'),('identity',P.REFERENCE),('alternate_mtp1207',{}),('router_evidence',{})]:
            with self.subTest(key=key),self.assertRaises(RuntimeError):P.transition(dict(plan,**{key:value}))

    def test_pair_uses_same_actual_workload_and_both_limits(self):
        old=dict(policy={'image_sha256':P.IMAGE},live_pooled={'tg_tps':120.},live_ttcr_s=440.)
        new=dict(old,live_pooled={'tg_tps':126.},live_ttcr_s=439.)
        self.assertEqual(P.paired_cost(old,new),(1.05,439/440))
        for bad in [dict(new,policy={'image_sha256':'old'}),dict(new,live_ttcr_s=441.),dict(new,live_pooled={'tg_tps':125.9}),dict(new,live_pooled={'tg_tps':float('nan')})]:
            with self.assertRaises(RuntimeError):P.paired_cost(old,bad)

    def test_docker_query_is_projected_and_absence_is_fail_closed(self):
        def observed(argv):
            self.assertIn('--format',argv);self.assertNotIn('.Config.Env',argv[-2]);self.assertNotIn('json .Config}}',argv[-2]);return subprocess.CompletedProcess(argv,0,b'{"Id":"owned"}',b'')
        with patch.object(P.C,'run',observed):self.assertEqual(P.inspect_container('strata-api'),{'Id':'owned'})
        for rc,stdout,stderr,absent in [(1,b'',b'Error: No such object: strata-api',True),(1,b'',b'permission denied',False),(1,b'bad',b'Error: No such object: strata-api',False)]:
            with patch.object(P.C,'run',return_value=subprocess.CompletedProcess([],rc,stdout,stderr)):
                if absent:self.assertIsNone(P.inspect_container('strata-api'))
                else:
                    with self.assertRaises(RuntimeError):P.inspect_container('strata-api')

    def test_reparse_cannot_inherit_older_target_or_partial_gate(self):
        for ident,status in [(P.REFERENCE,'PASS_ALL_RAW_GATES'),(P.IDENTITY,'PASS_ONE_RAW_GATE')]:
            with self.assertRaises(RuntimeError):P.native_admission(dict(hardware={},schema='qwen4.phase-router-native-reparse.v1',status=status,identity=ident,plan_sha256='wrong'),{})

if __name__=='__main__':unittest.main()
