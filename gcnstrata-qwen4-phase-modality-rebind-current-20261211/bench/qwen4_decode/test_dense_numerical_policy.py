"""CPU admission tests for explicit dense arithmetic; no hardware claim."""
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


def dense_log():
    rows = [f'DENSE_W4_PROFILE math={N.DENSE_PROFILE} layout={N.DENSE_LAYOUT} layers=40 banks=130 '
            'payload_bytes=879493120 originals_retained=1 prefill=fp16-expansion-each-call decode=w4a8-direct-f32']
    for name, (layer, k, m) in N.dense_shapes().items():
        source, packed = k * m // 32 * 34, k * m // 32 * 22
        rows.append(f'DENSE_W4_BANK dev={layer//10} layer={layer} name={name} K={k} M={m} '
                    f'source_bytes={source} packed_bytes={packed} verified_bytes={packed} full_payload_fnv=0123456789abcdef')
    for dev in range(4):
        owned = [(k, m) for layer, k, m in N.dense_shapes().values() if layer // 10 == dev]
        payload = sum(k*m//32*22 for k, m in owned)
        rows.append(f'DENSE_W4_OWNER_COMPLETE math={N.DENSE_PROFILE} layout={N.DENSE_LAYOUT} dev={dev} '
                    f'first={dev*10} last={dev*10+10} banks={len(owned)} payload_bytes={payload} verified_bytes={payload} '
                    'full_byte_readback=1 fp16_finite=1 originals_retained=1')
    return '\n'.join(rows) + '\n'


class DenseNumericalPolicy(unittest.TestCase):
    def fixtures(self):
        base, _, policy, _ = existing.NumericalPolicyTest().fixtures()
        candidate = copy.deepcopy(base);candidate['env'][N.DENSE_CONTROL] = '1'
        declared = {'kind': N.DENSE_PROFILE, 'environment_delta': {N.DENSE_CONTROL: '1'}}
        return base, candidate, policy, declared

    def test_only_explicit_dense_delta(self):
        base, candidate, policy, declared = self.fixtures()
        self.assertEqual(N.config_transition(base, candidate, policy, declared), {N.DENSE_CONTROL: '1'})
        for mutate in [lambda x:x['env'].pop(N.DENSE_CONTROL), lambda x:x['env'].update({N.DENSE_CONTROL:'0'}),
                       lambda x:x['env'].update({N.W4A4_CONTROL:'1'}), lambda x:x['env'].update({N.CONTROL:'dot8'}),
                       lambda x:x['env'].update(STRATA_Q4_HC_DOT2='2'), lambda x:x['args'].append('--mtp')]:
            bad=copy.deepcopy(candidate);mutate(bad)
            with self.assertRaises(RuntimeError):N.config_transition(base,bad,policy,declared)
        with self.assertRaises(RuntimeError):N.config_transition(base,candidate,policy,dict(declared,kind=N.W4A4_PROFILE))

    def test_state_and_forced_reject_keep_dense_math(self):
        _, candidate, _, _=self.fixtures()
        for transform in [lambda x:x,existing.gate.kernel_policy.state_reference_environment,existing.gate.kernel_policy.forced_reject_environment]:
            env=transform(copy.deepcopy(candidate['env']));self.assertEqual(N.resolved_implementation(env),'dense-w4a8-f16')
        for control in (N.CONTROL,N.W4A4_CONTROL,'STRATA_Q4_HC_DOT2'):
            with self.assertRaises(RuntimeError):N.resolved_implementation({N.DENSE_CONTROL:'1',control:'1'})
        for arm in ('reference','candidate','forced-reject'):self.assertEqual(N.execution_profile_key(arm,'state'),'candidate')
        self.assertEqual(N.execution_profile_key('reference','performance'),'reference')

    def test_complete_dense_bank_readback(self):
        log=dense_log();banks=N.bank_witness(log,'dense-w4a8-f16');N.require_bank_summary(banks,N.DENSE_PROFILE)
        self.assertEqual(banks['resident_dense_banks'],130);self.assertEqual(banks['verified_bytes'],879493120)
        self.assertEqual(len(banks['owners']),4);self.assertNotIn('resident_experts',banks)
        self.assertTrue(N.bank_log_ready(log,'dense-w4a8-f16'))
        self.assertFalse(N.bank_log_ready('\n'.join(log.splitlines()[:-1]),'dense-w4a8-f16'))

    def test_missing_malformed_or_foreign_bank_rejected(self):
        log=dense_log();lines=log.splitlines();bank=next(x for x in lines if x.startswith('DENSE_W4_BANK '))
        bads=[log.replace(bank+'\n','',1),log+bank+'\n',log.replace('dev=0 layer=0','dev=1 layer=0',1),
              log.replace('K=2048 M=8192','K=2048 M=4096',1),log.replace('source_bytes=17825792','source_bytes=17825791',1),
              log.replace('verified_bytes=11534336','verified_bytes=1',1),log.replace('full_payload_fnv=0123456789abcdef','full_payload_fnv=not-a-hash',1),
              log.replace('banks=32 payload_bytes=222035968','banks=31 payload_bytes=222035968',1),
              log.replace('full_byte_readback=1','full_byte_readback=0',1),log.replace('fp16_finite=1','fp16_finite=0',1),
              log.replace('originals_retained=1','originals_retained=0',1),log.replace(N.DENSE_LAYOUT,'other-layout',1),
              log.replace('prefill=fp16-expansion-each-call','prefill=hidden-q8',1),'\n'.join(lines[:-1])+'\n']
        for bad in bads:
            with self.subTest(mutation=bad[:100]),self.assertRaises(RuntimeError):N.bank_witness(bad,'dense-w4a8-f16')

    def test_http_environment_matches_declared_dense_profile(self):
        base={'STRATA_Q4_MICROPIPE':'4','STRATA_DFLASH2_T':'0'};delta={N.DENSE_CONTROL:'1'}
        self.assertEqual(C.normalize_reference_environment(dict(base,**delta),delta,base,N.DENSE_PROFILE),base)
        for change in ({N.DENSE_CONTROL:'0'},{N.DENSE_CONTROL:'1',N.W4A4_CONTROL:'1'},
                       {N.DENSE_CONTROL:'1',N.CONTROL:'dot8'},{N.DENSE_CONTROL:'1','STRATA_Q4_HC_DOT2':'2'}):
            with self.assertRaises(RuntimeError):C.normalize_reference_environment(dict(base,**change),change,base,N.DENSE_PROFILE)

    def test_http_requires_complete_own_dense_state(self):
        prod={'source_commit':'a'*40,'binary':{'sha256':'b'*64},'config':{'sha256':'c'*64}}
        cand={'source_commit':'d'*40,'binary':{'sha256':'e'*64},'config':{'sha256':'f'*64},
              'numerical_transition':{'kind':N.DENSE_PROFILE,'environment_delta':{N.DENSE_CONTROL:'1'}}}
        plan={'schema':N.NATIVE_SCHEMA,'numerical_transition':cand['numerical_transition'],'policy':{},'mounts':{}}
        for role,v in (('reference',prod),('candidate',cand)):
            plan[role]={'source_commit':v['source_commit'],'elf_sha256':v['binary']['sha256'],'config_sha256':v['config']['sha256'],'drafter':'dflash2','spec':8}
        banks=N.bank_witness(dense_log(),'dense-w4a8-f16')
        gate={'status':'NUMERICAL_OWN_TARGET_STATE_AND_ROLLBACK_PASS','production_selected':False,'promotion_qualified':False,
              'identity':{'mode':'state','plan':plan},'arms':[{'arm':a,'checks':{'numerical_resident_banks':copy.deepcopy(banks)}} for a in ('reference','candidate','forced-reject')]}
        with patch.object(N.S,'state_policy_matches',return_value=True):
            N.http_state_gate(gate,prod,cand,{})
            for key,value in [('resident_dense_banks',129),('verified_bytes',1),('full_byte_readback',False),
                              ('finite_prompt_weights',False),('math_identity',N.W4A4_PROFILE),('owners',{})]:
                bad=copy.deepcopy(gate);bad['arms'][0]['checks']['numerical_resident_banks'][key]=value
                with self.assertRaises(RuntimeError):N.http_state_gate(bad,prod,cand,{})
            bad=copy.deepcopy(gate);bad['status']='TARGET_STATE_AND_ROLLBACK_PASS'
            with self.assertRaises(RuntimeError):N.http_state_gate(bad,prod,cand,{})


if __name__=='__main__':unittest.main()
