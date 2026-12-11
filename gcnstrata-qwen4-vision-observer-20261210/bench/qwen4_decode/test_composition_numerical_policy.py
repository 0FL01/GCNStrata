"""CPU admission discrimination for joint native math; no quality or GPU claim."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_numerical_policy as existing
from test_dense_numerical_policy import dense_log
from test_router_numerical_policy import router_log
N = existing.P
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'qwen4_frontier'))
import agentops_http_container as C


def hc_log():
    lines = []
    for dev in (2, 0, 3, 1):
        words = changed = verified = 0
        for layer in range(dev * 10, (dev + 1) * 10):
            for half in ('attn', 'ffn'):
                for role, elems in N.HC.ELEMENTS.items():
                    rounded = (layer + len(role)) % 3
                    words += elems; changed += rounded; verified += elems * 2
                    lines.append(f'QWEN4_HC_DOT2_MATRIX dev={dev} name=blk.{layer}.hc_{half}_{role}.weight '
                        f'kind=6 elements={elems} bytes={elems*2} verified_bytes={elems*2} '
                        f'payload_fnv=0123456789abcdef rounded_words={rounded}')
                    lines.append(f'QWEN4_HC_MIXED_BF16_MATRIX dev={dev} name=blk.{layer}.hc_{half}_{role}.weight '
                        f'kind=1 elements={elems} bytes={elems*2} verified_bytes={elems*2} payload_fnv=fedcba9876543210')
        lines.append(f'QWEN4_HC_DOT2_BANKS_COMPLETE math={N.HC.PROFILE} dev={dev} matrices=60 words={words} '
            f'verified_bytes={verified} rounded_words={changed} full_byte_readback=1 extra_vram_bytes={verified}')
        lines.append(f'QWEN4_HC_MIXED_BF16_BANKS_COMPLETE math={N.HC.PROFILE} dev={dev} matrices=60 '
            f'verified_bytes={verified} full_byte_readback=1')
    return '\n'.join(lines) + '\n'


def expert_log():
    log, verified, _ = existing.NumericalPolicyTest().bank_log()
    return (log.replace('runtime_bytes=2424832', 'runtime_bytes=2359296')
        .replace('packed_gu_bytes=1703936', 'packed_gu_bytes=1572864')
        .replace('down_offset=1703936', 'down_offset=1572864')
        .replace('verified_bytes=620756992', 'verified_bytes=603979776')
        .replace('math=' + N.PROFILE, 'math=' + N.W4A4_PHASE_PROFILE).replace(' dot=4 ', ' dot=8 ')
        .replace('extra_bytes=3221225472', 'extra_bytes=2818572288')
        .replace('verified_bytes=' + str(verified), 'verified_bytes=' + str(verified - 402653184)))


def composition_log(paths=True):
    declaration = (f'NATIVE_COMPOSITION_PROFILE math={N.COMPOSITION_PROFILE} layout={N.COMPOSITION_LAYOUT} '
                   'experts=phase-g16-g32 hc=bf16-dot2 dense=w4a8-w4f16 router=fp32 '
                   'extra_bytes=4374396928 original_head=1\n')
    return declaration + expert_log() + hc_log() + dense_log() + router_log(paths)


class CompositionNumericalPolicy(unittest.TestCase):
    def fixtures(self):
        base, _, policy, _ = existing.NumericalPolicyTest().fixtures()
        base['env']['STRATA_Q4_HC_HPA_WEIGHTS'] = '1'
        candidate = copy.deepcopy(base); candidate['env'].update(N.COMPOSITION_DELTA)
        declared = {'kind': N.COMPOSITION_PROFILE, 'environment_delta': dict(N.COMPOSITION_DELTA)}
        return base, candidate, policy, declared

    def test_exact_all_leaf_delta_only(self):
        base, candidate, policy, declared = self.fixtures()
        self.assertEqual(N.config_transition(base, candidate, policy, declared), N.COMPOSITION_DELTA)
        for key in N.COMPOSITION_DELTA:
            for value in (None, '0', 'true'):
                bad = copy.deepcopy(candidate); delta = dict(N.COMPOSITION_DELTA)
                if value is None: bad['env'].pop(key); delta.pop(key)
                else: bad['env'][key] = delta[key] = value
                with self.subTest(key=key,value=value), self.assertRaises(RuntimeError):
                    N.config_transition(base, bad, policy, dict(declared, environment_delta=delta))
                with self.assertRaises(RuntimeError): N.resolved_implementation(bad['env'])
        for key,value in ((N.CONTROL,'dot8'),('STRATA_Q4_HC_HPA_WEIGHTS','0'),('STRATA_DFLASH2_COST_BY_WIDTH','1')):
            bad=copy.deepcopy(candidate);bad['env'][key]=value
            with self.assertRaises(RuntimeError):N.config_transition(base,bad,policy,declared)

    def test_existing_profiles_cannot_admit_joint_target(self):
        base,candidate,policy,declared=self.fixtures()
        for kind in N.SUPPORTED_PROFILES:
            if kind==N.COMPOSITION_PROFILE:continue
            with self.subTest(kind=kind),self.assertRaises(RuntimeError):
                N.config_transition(base,candidate,policy,dict(declared,kind=kind))
        for kind in (N.W4A4_PHASE_PROFILE,N.DENSE_PROFILE,N.ROUTER_PROFILE):
            with self.assertRaises(RuntimeError):N.require_bank_summary(N.bank_witness(composition_log(),'native-composition'),kind)

    def test_original_e12_reference_and_hpa_are_explicit(self):
        base,candidate,policy,declared=self.fixtures()
        for value in (None,'0','true'):
            bad=copy.deepcopy(base)
            if value is None:bad['env'].pop('STRATA_Q4_HC_HPA_WEIGHTS')
            else:bad['env']['STRATA_Q4_HC_HPA_WEIGHTS']=value
            with self.assertRaises(RuntimeError):N.config_transition(bad,candidate,policy,declared)
        for key,value in N.COMPOSITION_DELTA.items():
            bad=copy.deepcopy(base);bad['env'][key]=value
            with self.assertRaises(RuntimeError):N.config_transition(bad,candidate,policy,declared)
        bad=copy.deepcopy(candidate);bad['args'][bad['args'].index('--max-context')+1]='32768'
        with self.assertRaises(RuntimeError):N.config_transition(base,bad,policy,declared)

    def test_state_transforms_keep_every_leaf_math(self):
        _,candidate,_,_=self.fixtures()
        for transform in (lambda e:e,existing.gate.kernel_policy.state_reference_environment,existing.gate.kernel_policy.forced_reject_environment):
            env=transform(copy.deepcopy(candidate['env']))
            self.assertEqual(N.resolved_implementation(env),'native-composition')
            self.assertEqual({k:env[k] for k in N.COMPOSITION_DELTA},N.COMPOSITION_DELTA)
            self.assertEqual(env['STRATA_Q4_HC_HPA_WEIGHTS'],'1')
        for arm in ('reference','candidate','forced-reject'):
            self.assertEqual(N.execution_profile_key(arm,'state'),'candidate')

    def test_full_joint_payload_recomputes_owner_bytes(self):
        banks=N.bank_witness(composition_log(),'native-composition')
        N.require_bank_summary(banks,N.COMPOSITION_PROFILE)
        N.require_bank_summary(json.loads(json.dumps(banks)),N.COMPOSITION_PROFILE)
        self.assertEqual(banks['extra_bytes'],4374396928)
        self.assertEqual(tuple(banks['owners'][str(i)]['extra_bytes'] for i in range(4)),N.COMPOSITION_OWNER_EXTRA)
        self.assertEqual(banks['hc_primary_verified_bytes'],676331520)
        self.assertFalse(banks['primary_hc_counted_as_extra'])
        self.assertEqual(banks['components']['router']['extra_bytes'],0)
        self.assertEqual(banks['components']['hc']['primary_bf16']['matrix_count'],240)
        self.assertEqual(banks['components']['hc']['matrix_count'],240)
        self.assertEqual(banks['components']['dense']['resident_dense_banks'],130)
        self.assertEqual(banks['components']['experts']['resident_experts'],10240)
        self.assertTrue(N.bank_log_ready(composition_log(),'native-composition'))

    def test_partial_and_malformed_leaf_logs_rejected(self):
        log=composition_log()
        prefixes=('NATIVE_COMPOSITION_PROFILE ','AFFINE_GU_BANK ','AFFINE_GU_BANKS_COMPLETE ',
                  'DENSE_W4_BANK ','DENSE_W4_OWNER_COMPLETE ','QWEN4_HC_DOT2_MATRIX ',
                  'QWEN4_HC_DOT2_BANKS_COMPLETE ','QWEN4_HC_MIXED_BF16_MATRIX ',
                  'QWEN4_HC_MIXED_BF16_BANKS_COMPLETE ','QWEN4_ROUTER_PROFILE ')
        for prefix in prefixes:
            line=next(x for x in log.splitlines() if x.startswith(prefix))
            for bad in (log.replace(line+'\n','',1),log+line+'\n'):
                with self.subTest(prefix=prefix),self.assertRaises(RuntimeError):N.bank_witness(bad,'native-composition')
        for old,new in (('extra_bytes=4374396928','extra_bytes=4374396929'),('original_head=1','original_head=0'),
                        (N.W4A4_PHASE_PROFILE,N.W4A4_G16_PROFILE),('hc=bf16-dot2','hc=dot2'),
                        ('dense=w4a8-w4f16','dense=q8'),('dev=0 layer=0','dev=3 layer=0'),
                        ('kind=1 elements=','kind=6 elements='),('fp16_finite=1','fp16_finite=0')):
            self.assertIn(old,log)
            with self.assertRaises(RuntimeError):N.bank_witness(log.replace(old,new,1),'native-composition')

    def test_joint_stored_witness_recomputed_not_trusted(self):
        original=N.bank_witness(composition_log(),'native-composition')
        changes=[lambda b:b.update(extra_bytes=1),lambda b:b.update(primary_hc_counted_as_extra=True),
          lambda b:b['owners']['0'].update(extra_bytes=1),lambda b:b['components'].pop('router'),
          lambda b:b['components']['hc'].pop('primary_bf16'),lambda b:b['components']['hc']['primary_bf16']['matrices'].pop('0/attn/down'),
          lambda b:b['components']['hc']['matrices']['0/attn/down'].update(owner=1),
          lambda b:b['components']['dense']['owners'][0].update(verified_bytes=1),
          lambda b:b['components']['dense']['banks']['blk.0.attn_qkv.weight'].update(runtime_bytes=1),
          lambda b:b['components']['experts']['layers'][8].update(runtime_bytes=1),
          lambda b:b['components']['experts']['layers'][0].update(owner=1),
          lambda b:b['components']['router'].update(extra_bytes=1)]
        for change in changes:
            bad=copy.deepcopy(original);change(bad)
            with self.assertRaises(RuntimeError):N.require_bank_summary(bad,N.COMPOSITION_PROFILE)

    def test_startup_waits_for_every_component_owner(self):
        log=composition_log();line=next(x for x in log.splitlines() if x.startswith('QWEN4_HC_MIXED_BF16_BANKS_COMPLETE '))
        partial=log.replace(line+'\n','',1);self.assertFalse(N.bank_log_ready(partial,'native-composition'))
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'log';path.write_text(partial)
            class Native:
                end=existing.gate.q.time.monotonic()+1
                taken=0
                def take(self,until):
                    self.taken+=1;self.until=until;path.write_text(log);return 0,line+'\n'
            native=Native();deadline=existing.gate.q.time.monotonic()+.5
            existing.gate.numerical_bank_startup(native,path,'native-composition',deadline)
            self.assertEqual(native.taken,1);self.assertLessEqual(native.until,min(native.end,deadline))

    def test_both_router_consumers_required_under_joint_identity(self):
        witness=N.runtime_witness(composition_log(),'native-composition')
        self.assertEqual(witness['math_identity'],N.COMPOSITION_PROFILE)
        self.assertEqual(witness['router']['executed_paths'],['prefill','decode'])
        for bad in (composition_log(False),composition_log().replace('path=decode','path=prefill'),
                    composition_log()+router_log(),composition_log().replace(N.COMPOSITION_PROFILE,N.ROUTER_PROFILE,1)):
            with self.assertRaises(RuntimeError):N.runtime_witness(bad,'native-composition')

    def test_http_exact_delta_normalization(self):
        base,candidate,_,_=self.fixtures();self.assertEqual(C.COMPOSITION_DELTA,N.COMPOSITION_DELTA)
        self.assertEqual(C.normalize_reference_environment(candidate['env'],N.COMPOSITION_DELTA,base['env'],N.COMPOSITION_PROFILE),base['env'])
        self.assertEqual(C.normalize_reference_environment(base['env'],{},base['env'],N.COMPOSITION_PROFILE),base['env'])
        for key in N.COMPOSITION_DELTA:
            bad=copy.deepcopy(candidate['env']);bad.pop(key)
            with self.assertRaises(RuntimeError):C.normalize_reference_environment(bad,N.COMPOSITION_DELTA,base['env'],N.COMPOSITION_PROFILE)
        for delta in ({N.COMPOSITION_CONTROL:'1'},{N.W4A4_CONTROL:'g16-g32pp'},dict(N.COMPOSITION_DELTA,STRATA_Q4_HC_HPA_WEIGHTS='0')):
            with self.assertRaises(RuntimeError):C.normalize_reference_environment(candidate['env'],delta,base['env'],N.COMPOSITION_PROFILE)

    def test_http_all_three_state_arms_require_joint_readback_and_consumers(self):
        prod={'source_commit':'a'*40,'binary':{'sha256':'b'*64},'config':{'sha256':'c'*64}}
        cand={'source_commit':'d'*40,'binary':{'sha256':'e'*64},'config':{'sha256':'f'*64},
              'numerical_transition':{'kind':N.COMPOSITION_PROFILE,'environment_delta':dict(N.COMPOSITION_DELTA)}}
        plan={'schema':N.NATIVE_SCHEMA,'numerical_transition':cand['numerical_transition'],'policy':{},'mounts':{}}
        for role,v in (('reference',prod),('candidate',cand)):
            plan[role]={'source_commit':v['source_commit'],'elf_sha256':v['binary']['sha256'],'config_sha256':v['config']['sha256'],'drafter':'dflash2','spec':8}
        checks={'numerical_resident_banks':N.bank_witness(composition_log(),'native-composition'),
                'numerical_runtime_witness':N.runtime_witness(composition_log(),'native-composition')}
        gate={'status':'NUMERICAL_OWN_TARGET_STATE_AND_ROLLBACK_PASS','production_selected':False,'promotion_qualified':False,
              'identity':{'mode':'state','plan':plan},'arms':[{'arm':a,'checks':copy.deepcopy(checks)} for a in ('reference','candidate','forced-reject')]}
        with patch.object(N.S,'state_policy_matches',return_value=True):
            N.http_state_gate(gate,prod,cand,{})
            for i in range(3):
                for key in checks:
                    bad=copy.deepcopy(gate);bad['arms'][i]['checks'].pop(key)
                    with self.assertRaises(RuntimeError):N.http_state_gate(bad,prod,cand,{})
            bad=copy.deepcopy(gate);bad['identity']['plan']['numerical_transition']['kind']=N.W4A4_PHASE_PROFILE
            with self.assertRaises(RuntimeError):N.http_state_gate(bad,prod,cand,{})

    def test_http_completion_requires_actual_consumer_log_and_owned_cleanup(self):
        old={'status':'COMPLETE','owned_cleanup':True,'production_selected':False}
        N.require_http_closed(old,N.W4A4_PHASE_PROFILE)
        closed=dict(old,numerical_runtime_witness=N.runtime_witness(composition_log(),'native-composition'),numerical_runtime_log_sha256='a'*64)
        N.require_http_closed(closed,N.COMPOSITION_PROFILE)
        with self.assertRaises(RuntimeError):N.require_http_closed(old,N.COMPOSITION_PROFILE)
        with self.assertRaises(RuntimeError):N.require_http_closed(closed,N.W4A4_PHASE_PROFILE)
        for key,value in (('owned_cleanup',False),('numerical_runtime_log_sha256','bad'),('numerical_runtime_witness',{}),('production_selected',True)):
            with self.assertRaises(RuntimeError):N.require_http_closed(dict(closed,**{key:value}),N.COMPOSITION_PROFILE)


if __name__=='__main__':unittest.main()
