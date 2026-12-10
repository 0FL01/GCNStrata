"""Closed phase-reference/original-Q8 admission, with no inherited quality."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_composition_numerical_policy as prior
N,C=prior.N,prior.C
import agentops_http_candidate as Candidate


def original_dense_log():
    rows=[]
    for dev in (2,0,3,1):
        owned=[]
        for name,(layer,k,m) in N.dense_shapes().items():
            if layer//10!=dev:continue
            size=k*m//32*34;owned.append(size)
            rows.append(f'DENSE_Q8_ORIGINAL_BANK dev={dev} layer={layer} name={name} K={k} M={m} '
                        f'type=8 source_bytes={size} verified_bytes={size} full_payload_fnv=0123456789abcdef')
        rows.append(f'DENSE_Q8_ORIGINAL_OWNER_COMPLETE math={N.ORIGINAL_DENSE_PROFILE} dev={dev} '
                    f'first={dev*10} last={dev*10+10} banks={len(owned)} source_bytes={sum(owned)} '
                    f'verified_bytes={sum(owned)} full_byte_readback=1 source_equal=1 extra_bytes=0')
    return '\n'.join(rows)+'\n'


def body_log(paths=True):
    return (f'NATIVE_COMPOSITION_PROFILE math={N.ORIGINAL_DENSE_PROFILE} layout={N.ORIGINAL_DENSE_LAYOUT} '
            'experts=phase-g16-g32 hc=bf16-dot2 dense=original-q8 router=fp32 extra_bytes=3494903808 original_head=1\n'+
            prior.expert_log()+prior.hc_log()+original_dense_log()+prior.router_log(paths))


class OriginalDenseNumericalPolicy(unittest.TestCase):
    def fixtures(self):
        base,_,policy,_=prior.CompositionNumericalPolicy().fixtures()
        base['env'][N.W4A4_CONTROL]='g16-g32pp'
        candidate=copy.deepcopy(base);candidate['env'].update(N.ORIGINAL_DENSE_DELTA)
        declared={'kind':N.ORIGINAL_DENSE_PROFILE,'environment_delta':dict(N.ORIGINAL_DENSE_DELTA)}
        return base,candidate,policy,declared

    def test_phase_reference_and_four_new_controls(self):
        base,candidate,policy,declared=self.fixtures()
        self.assertEqual(N.config_transition(base,candidate,policy,declared),N.ORIGINAL_DENSE_DELTA)
        self.assertEqual(len(declared['environment_delta']),4)
        self.assertNotIn(N.W4A4_CONTROL,declared['environment_delta'])
        self.assertEqual({k:candidate['env'][k] for k in N.ORIGINAL_DENSE_CONTROLS},N.ORIGINAL_DENSE_CONTROLS)
        for key in N.ORIGINAL_DENSE_CONTROLS:
            for value in (None,'true','g16','1' if key==N.DENSE_CONTROL else '0'):
                bad=copy.deepcopy(candidate)
                if value is None:bad['env'].pop(key)
                else:bad['env'][key]=value
                with self.subTest(key=key,value=value),self.assertRaises(RuntimeError):
                    N.config_transition(base,bad,policy,declared)
                with self.assertRaises(RuntimeError):N.resolved_implementation(bad['env'])
        with self.assertRaises(RuntimeError):
            N.config_transition(base,candidate,policy,dict(declared,environment_delta=N.ORIGINAL_DENSE_CONTROLS))

    def test_reference_is_selected_phase_not_e12_or_other_numerical(self):
        base,candidate,policy,declared=self.fixtures()
        for key,value in ((N.W4A4_CONTROL,None),(N.W4A4_CONTROL,'g16'),(N.DENSE_CONTROL,'0'),
                          (N.ROUTER_CONTROL,'1'),('STRATA_Q4_HC_DOT2','2'),('STRATA_Q4_HC_HPA_WEIGHTS',None)):
            bad=copy.deepcopy(base)
            if value is None:bad['env'].pop(key)
            else:bad['env'][key]=value
            with self.subTest(key=key,value=value),self.assertRaises(RuntimeError):N.config_transition(bad,candidate,policy,declared)
        bad=copy.deepcopy(candidate);bad['args'][bad['args'].index('--max-context')+1]='32768'
        with self.assertRaises(RuntimeError):N.config_transition(base,bad,policy,declared)
        for profile in N.SUPPORTED_PROFILES:
            if profile!=N.ORIGINAL_DENSE_PROFILE:
                with self.subTest(profile=profile),self.assertRaises(RuntimeError):N.config_transition(base,candidate,policy,dict(declared,kind=profile))

    def test_own_state_preserves_all_five_controls(self):
        _,candidate,_,_=self.fixtures()
        for transform in (lambda x:x,prior.existing.gate.kernel_policy.state_reference_environment,
                          prior.existing.gate.kernel_policy.forced_reject_environment):
            env=transform(copy.deepcopy(candidate['env']))
            self.assertEqual(N.resolved_implementation(env),'native-original-dense')
            self.assertEqual({k:env[k] for k in N.ORIGINAL_DENSE_CONTROLS},N.ORIGINAL_DENSE_CONTROLS)
        bad=copy.deepcopy(candidate['env']);bad.pop('STRATA_Q4_HC_HPA_WEIGHTS')
        with self.assertRaises(RuntimeError):N.resolved_implementation(bad)

    def test_original_typed_full_payload_and_joint_owner_recompute(self):
        banks=N.bank_witness(body_log(),'native-original-dense')
        N.require_bank_summary(banks,N.ORIGINAL_DENSE_PROFILE)
        N.require_bank_summary(json.loads(json.dumps(banks)),N.ORIGINAL_DENSE_PROFILE)
        dense=banks['components']['dense']
        self.assertEqual(dense['verified_bytes'],1359216640);self.assertEqual(dense['extra_bytes'],0)
        self.assertEqual(dense['resident_dense_banks'],130);self.assertTrue(dense['source_equal'])
        self.assertFalse(dense['replacement_bank']);self.assertEqual(banks['extra_bytes'],3494903808)
        self.assertEqual(tuple(banks['owners'][str(i)]['extra_bytes'] for i in range(4)),N.ORIGINAL_DENSE_OWNER_EXTRA)
        self.assertEqual(tuple(dense['owners'][i]['verified_bytes'] for i in range(4)),N.ORIGINAL_DENSE_OWNER_BYTES)
        self.assertTrue(N.bank_log_ready(body_log(),'native-original-dense'))
        with self.assertRaises(RuntimeError):N.require_bank_summary(banks,N.COMPOSITION_PROFILE)
        with self.assertRaises(RuntimeError):N.require_bank_summary(N.bank_witness(prior.composition_log(),'native-composition'),N.ORIGINAL_DENSE_PROFILE)

    def test_original_dense_missing_duplicate_type_source_or_w4_rejected(self):
        log=body_log();bank=next(r for r in log.splitlines() if r.startswith('DENSE_Q8_ORIGINAL_BANK '))
        footer=next(r for r in log.splitlines() if r.startswith('DENSE_Q8_ORIGINAL_OWNER_COMPLETE '))
        for bad in (log.replace(bank+'\n','',1),log+bank+'\n',log.replace('type=8','type=7',1),
                    log.replace('source_equal=1','source_equal=0',1),log.replace('extra_bytes=0','extra_bytes=1',1),
                    log.replace('dev=2 layer=20','dev=1 layer=20',1),log.replace(footer+'\n','',1),
                    log+'DENSE_W4_PROFILE forbidden=1\n',log.replace('dense=original-q8','dense=w4a8-w4f16',1)):
            with self.assertRaises(RuntimeError):N.bank_witness(bad,'native-original-dense')
        self.assertFalse(N.bank_log_ready(log.replace(footer+'\n','',1),'native-original-dense'))

    def test_summary_rejects_false_original_readback_or_extra_payload(self):
        original=N.bank_witness(body_log(),'native-original-dense')
        for key,value in (('source_equal',False),('replacement_bank',True),('extra_bytes',1),('verified_bytes',1)):
            bad=copy.deepcopy(original);bad['components']['dense'][key]=value
            with self.assertRaises(RuntimeError):N.require_bank_summary(bad,N.ORIGINAL_DENSE_PROFILE)
        for key,value in (('type',4),('verified_bytes',1),('runtime_bytes',1),('owner',3)):
            bad=copy.deepcopy(original);bad['components']['dense']['banks']['blk.0.attn_qkv.weight'][key]=value
            with self.assertRaises(RuntimeError):N.require_bank_summary(bad,N.ORIGINAL_DENSE_PROFILE)

    def test_runtime_both_router_consumers_are_required(self):
        witness=N.runtime_witness(body_log(),'native-original-dense')
        self.assertEqual(witness['math_identity'],N.ORIGINAL_DENSE_PROFILE)
        for bad in (body_log(False),body_log().replace('path=decode','path=prefill'),body_log()+prior.router_log()):
            with self.assertRaises(RuntimeError):N.runtime_witness(bad,'native-original-dense')

    def test_http_normalizes_to_actual_phase_and_preserves_old_contract(self):
        base,candidate,_,_=self.fixtures()
        self.assertEqual(C.ORIGINAL_DENSE_DELTA,N.ORIGINAL_DENSE_DELTA)
        self.assertEqual(C.normalize_reference_environment(candidate['env'],N.ORIGINAL_DENSE_DELTA,base['env'],N.ORIGINAL_DENSE_PROFILE),base['env'])
        self.assertEqual(C.normalize_reference_environment(base['env'],{},base['env'],N.ORIGINAL_DENSE_PROFILE),base['env'])
        for delta in (N.ORIGINAL_DENSE_CONTROLS,{},dict(N.ORIGINAL_DENSE_DELTA,STRATA_Q4_DENSE_W4='1')):
            with self.assertRaises(RuntimeError):C.normalize_reference_environment(candidate['env'],delta,base['env'],N.ORIGINAL_DENSE_PROFILE)
        old=copy.deepcopy(base['env']);old.pop(N.W4A4_CONTROL)
        with self.assertRaises(RuntimeError):C.normalize_reference_environment(candidate['env'],N.ORIGINAL_DENSE_DELTA,old,N.ORIGINAL_DENSE_PROFILE)
        with self.assertRaises(RuntimeError):C.normalize_reference_environment(candidate['env'],N.ORIGINAL_DENSE_DELTA,base['env'],N.COMPOSITION_PROFILE)

    def test_all_state_arms_need_new_banks_and_router_witness(self):
        prod={'source_commit':'a'*40,'binary':{'sha256':'b'*64},'config':{'sha256':'c'*64}}
        cand={'source_commit':'d'*40,'binary':{'sha256':'e'*64},'config':{'sha256':'f'*64},
              'numerical_transition':{'kind':N.ORIGINAL_DENSE_PROFILE,'environment_delta':dict(N.ORIGINAL_DENSE_DELTA)}}
        plan={'schema':N.NATIVE_SCHEMA,'numerical_transition':cand['numerical_transition'],'policy':{},'mounts':{}}
        for role,v in (('reference',prod),('candidate',cand)):
            plan[role]={'source_commit':v['source_commit'],'elf_sha256':v['binary']['sha256'],'config_sha256':v['config']['sha256'],'drafter':'dflash2','spec':8}
        checks={'numerical_resident_banks':N.bank_witness(body_log(),'native-original-dense'),
                'numerical_runtime_witness':N.runtime_witness(body_log(),'native-original-dense')}
        gate={'status':'NUMERICAL_OWN_TARGET_STATE_AND_ROLLBACK_PASS','production_selected':False,'promotion_qualified':False,
              'identity':{'mode':'state','plan':plan},'arms':[{'arm':a,'checks':copy.deepcopy(checks)} for a in ('reference','candidate','forced-reject')]}
        with patch.object(N.S,'state_policy_matches',return_value=True):
            N.http_state_gate(gate,prod,cand,{})
            for i in range(3):
                for key in checks:
                    bad=copy.deepcopy(gate);bad['arms'][i]['checks'].pop(key)
                    with self.assertRaises(RuntimeError):N.http_state_gate(bad,prod,cand,{})

    def test_http_completion_has_own_raw_runtime_witness(self):
        old={'status':'COMPLETE','owned_cleanup':True,'production_selected':False}
        closed=dict(old,numerical_runtime_witness=N.runtime_witness(body_log(),'native-original-dense'),numerical_runtime_log_sha256='a'*64)
        N.require_http_closed(closed,N.ORIGINAL_DENSE_PROFILE)
        for wrong in (old,dict(closed,numerical_runtime_witness=N.runtime_witness(prior.composition_log(),'native-composition')),
                      dict(closed,numerical_runtime_log_sha256='bad'),dict(closed,production_selected=True)):
            with self.assertRaises(RuntimeError):N.require_http_closed(wrong,N.ORIGINAL_DENSE_PROFILE)

    def test_owned_http_startup_resolves_full_pinned_config_not_delta(self):
        _,candidate,_,declared=self.fixtures()
        with self.assertRaises(RuntimeError):N.resolved_implementation(declared['environment_delta'])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);config=root/'candidate.json';config.write_text(json.dumps(candidate))
            manifest={'recipe':{'candidate':{'config':{'sha256':Candidate.sha(config)},
                       'numerical_transition':declared,'environment_delta':declared['environment_delta']}}}
            implementation=Candidate.numerical_bank_implementation(root,manifest)
            self.assertEqual(implementation,'native-original-dense')
            self.assertTrue(N.bank_log_ready(body_log(),implementation))
            N.require_bank_summary(N.bank_witness(body_log(),implementation),N.ORIGINAL_DENSE_PROFILE)
            config.write_text(json.dumps(dict(candidate,env=declared['environment_delta'])))
            with self.assertRaises(RuntimeError):Candidate.numerical_bank_implementation(root,manifest)
            manifest['recipe']['candidate']['config']['sha256']=Candidate.sha(config)
            with self.assertRaises(RuntimeError):Candidate.numerical_bank_implementation(root,manifest)

if __name__=='__main__':unittest.main()
