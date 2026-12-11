"""Admission and both-consumer evidence for the explicit FP32 router target."""
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_numerical_policy as existing
N = existing.P
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'qwen4_frontier'))
import agentops_http_container as C


def router_log(paths=True):
    rows = [f'QWEN4_ROUTER_PROFILE math={N.ROUTER_PROFILE} experts=256 topk=8 prompt=fp32 decode=fp32 extra_bytes=0']
    if paths:
        rows += [f'QWEN4_ROUTER_ACTIVE path={p} math={N.ROUTER_PROFILE} experts=256 topk=8' for p in ('prefill', 'decode')]
    return '\n'.join(rows) + '\n'


class RouterNumericalPolicy(unittest.TestCase):
    def fixtures(self):
        base, _, policy, _ = existing.NumericalPolicyTest().fixtures()
        candidate = copy.deepcopy(base); candidate['env'][N.ROUTER_CONTROL] = '1'
        declared = {'kind': N.ROUTER_PROFILE, 'environment_delta': {N.ROUTER_CONTROL: '1'}}
        return base, candidate, policy, declared

    def test_exact_standalone_delta(self):
        base, candidate, policy, declared = self.fixtures()
        self.assertEqual(N.config_transition(base, candidate, policy, declared), {N.ROUTER_CONTROL: '1'})
        for change in ({N.ROUTER_CONTROL: '0'}, {N.ROUTER_CONTROL: '2'}, {N.W4A4_CONTROL: 'g16-g32pp'},
                       {N.DENSE_CONTROL: '1'}, {N.CONTROL: 'dot8'}, {'STRATA_Q4_HC_DOT2': '2'}):
            bad = copy.deepcopy(candidate); bad['env'].update(change)
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                N.config_transition(base, bad, policy, declared)
        with self.assertRaises(RuntimeError):
            N.config_transition(base, candidate, policy, dict(declared, kind=N.DENSE_PROFILE))

    def test_t1_and_forced_reject_preserve_router(self):
        _, candidate, _, _ = self.fixtures()
        for transform in (lambda e:e, existing.gate.kernel_policy.state_reference_environment,
                          existing.gate.kernel_policy.forced_reject_environment):
            env = transform(copy.deepcopy(candidate['env']))
            self.assertEqual(N.resolved_implementation(env), 'router-f32')
        for control in (N.W4A4_CONTROL, N.DENSE_CONTROL, N.CONTROL, 'STRATA_Q4_HC_DOT2'):
            with self.assertRaises(RuntimeError): N.resolved_implementation({N.ROUTER_CONTROL:'1',control:'1'})

    def test_startup_does_not_claim_new_weight_readback(self):
        log = router_log(False); witness = N.bank_witness(log, 'router-f32')
        N.require_bank_summary(witness, N.ROUTER_PROFILE)
        self.assertEqual(witness['extra_bytes'], 0)
        self.assertFalse(witness['replacement_bank'])
        self.assertNotIn('full_byte_readback', witness)
        self.assertNotIn('resident_experts', witness)
        self.assertTrue(N.bank_log_ready(log, 'router-f32'))
        for bad in ('', log+log, log.replace('experts=256','experts=512'),
                    log.replace('topk=8','topk=10'), log.replace('extra_bytes=0','extra_bytes=1'),
                    log.replace('prompt=fp32','prompt=fp64'), log.replace(N.ROUTER_PROFILE,N.W4A4_PROFILE)):
            with self.subTest(log=bad), self.assertRaises(RuntimeError): N.bank_witness(bad,'router-f32')

    def test_both_actual_consumer_witnesses_required(self):
        log = router_log(); self.assertEqual(N.runtime_witness(log, 'router-f32')['executed_paths'], ['prefill','decode'])
        for bad in (router_log(False), '\n'.join(log.splitlines()[:-1]), log+log.splitlines()[-1]+'\n',
                    log.replace('path=decode','path=unknown'), log.replace('path=prefill','path=decode'),
                    log.replace('path=decode math='+N.ROUTER_PROFILE,'path=decode math=unknown')):
            with self.subTest(log=bad), self.assertRaises(RuntimeError): N.runtime_witness(bad, 'router-f32')

    def test_http_router_environment(self):
        base={'STRATA_Q4_MICROPIPE':'4','STRATA_DFLASH2_T':'0'};delta={N.ROUTER_CONTROL:'1'}
        self.assertEqual(C.normalize_reference_environment(dict(base,**delta),delta,base,N.ROUTER_PROFILE),base)
        for change in ({N.ROUTER_CONTROL:'0'}, {N.ROUTER_CONTROL:'1',N.W4A4_CONTROL:'g16'},
                       {N.ROUTER_CONTROL:'1',N.DENSE_CONTROL:'1'}, {N.ROUTER_CONTROL:'1','STRATA_Q4_HC_DOT2':'2'}):
            with self.assertRaises(RuntimeError):
                C.normalize_reference_environment(dict(base,**change),change,base,N.ROUTER_PROFILE)

    def test_http_own_state_requires_both_paths_on_every_arm(self):
        prod={'source_commit':'a'*40,'binary':{'sha256':'b'*64},'config':{'sha256':'c'*64}}
        cand={'source_commit':'d'*40,'binary':{'sha256':'e'*64},'config':{'sha256':'f'*64},
              'numerical_transition':{'kind':N.ROUTER_PROFILE,'environment_delta':{N.ROUTER_CONTROL:'1'}}}
        plan={'schema':N.NATIVE_SCHEMA,'numerical_transition':cand['numerical_transition'],'policy':{},'mounts':{}}
        for role,v in (('reference',prod),('candidate',cand)):
            plan[role]={'source_commit':v['source_commit'],'elf_sha256':v['binary']['sha256'],
                        'config_sha256':v['config']['sha256'],'drafter':'dflash2','spec':8}
        checks={'numerical_resident_banks':N.bank_witness(router_log(),'router-f32'),
                'numerical_runtime_witness':N.runtime_witness(router_log(),'router-f32')}
        gate={'status':'NUMERICAL_OWN_TARGET_STATE_AND_ROLLBACK_PASS','production_selected':False,'promotion_qualified':False,
              'identity':{'mode':'state','plan':plan},
              'arms':[{'arm':a,'checks':copy.deepcopy(checks)} for a in ('reference','candidate','forced-reject')]}
        with patch.object(N.S,'state_policy_matches',return_value=True):
            N.http_state_gate(gate,prod,cand,{})
            for index in range(3):
                bad=copy.deepcopy(gate);bad['arms'][index]['checks'].pop('numerical_runtime_witness')
                with self.assertRaises(RuntimeError): N.http_state_gate(bad,prod,cand,{})
            bad=copy.deepcopy(gate);bad['arms'][0]['checks']['numerical_resident_banks']['extra_bytes']=1
            with self.assertRaises(RuntimeError): N.http_state_gate(bad,prod,cand,{})


if __name__ == '__main__': unittest.main()
