"""Explicit e12 reference context; old phase admission and runtime math stay separate."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_original_dense_numerical_policy as old
N,C,Candidate=old.N,old.C,old.Candidate


class OriginalDenseE12Reference(unittest.TestCase):
    def fixtures(self):
        base,_,policy,_=old.OriginalDenseNumericalPolicy().fixtures()
        base['env'].pop(N.W4A4_CONTROL)
        candidate=copy.deepcopy(base);candidate['env'].update(N.ORIGINAL_DENSE_E12_DELTA)
        declared={'kind':N.ORIGINAL_DENSE_PROFILE,'environment_delta':dict(N.ORIGINAL_DENSE_E12_DELTA),
                  'reference_context':copy.deepcopy(N.ORIGINAL_DENSE_E12_REFERENCE)}
        return base,candidate,policy,declared

    def test_exact_five_controls_with_same_runtime_math(self):
        base,candidate,policy,declared=self.fixtures()
        self.assertEqual(N.config_transition(base,candidate,policy,declared),N.ORIGINAL_DENSE_E12_DELTA)
        self.assertEqual(len(declared['environment_delta']),5)
        self.assertEqual(N.resolved_implementation(candidate['env']),'native-original-dense')
        self.assertEqual(N.runtime_witness(old.body_log(),'native-original-dense')['math_identity'],N.ORIGINAL_DENSE_PROFILE)
        for control in N.ORIGINAL_DENSE_E12_DELTA:
            bad=copy.deepcopy(declared);bad['environment_delta'].pop(control)
            with self.subTest(control=control),self.assertRaises(RuntimeError):N.config_transition(base,candidate,policy,bad)
        bad=copy.deepcopy(declared);bad['environment_delta'][N.DENSE_CONTROL]='1'
        with self.assertRaises(RuntimeError):N.config_transition(base,candidate,policy,bad)

    def test_phase_contract_remains_closed_and_unmodified(self):
        base,candidate,policy,phase=old.OriginalDenseNumericalPolicy().fixtures()
        self.assertEqual(N.config_transition(base,candidate,policy,phase),N.ORIGINAL_DENSE_DELTA)
        self.assertIsNone(N.reference_context(phase))
        _,_,_,e12=self.fixtures()
        with self.assertRaises(RuntimeError):N.config_transition(base,candidate,policy,e12)
        base,candidate,policy,_=self.fixtures()
        with self.assertRaises(RuntimeError):N.config_transition(base,candidate,policy,phase)
        no_context=dict(e12);no_context.pop('reference_context')
        with self.assertRaises(RuntimeError):N.config_transition(base,candidate,policy,no_context)

    def test_context_requires_exact_supported_identity_and_shape(self):
        base,candidate,policy,declared=self.fixtures()
        variants=[None,{},dict(N.ORIGINAL_DENSE_E12_REFERENCE,kind='other')]
        for key in N.ORIGINAL_DENSE_E12_REFERENCE['identity']:
            bad=copy.deepcopy(N.ORIGINAL_DENSE_E12_REFERENCE);bad['identity'][key]='wrong';variants.append(bad)
        for value in variants:
            bad=dict(declared,reference_context=value)
            with self.subTest(value=value),self.assertRaises(RuntimeError):N.config_transition(base,candidate,policy,bad)
        with self.assertRaises(RuntimeError):N.reference_context(dict(declared,unspecified_policy=True))
        for profile in N.SUPPORTED_PROFILES:
            if profile!=N.ORIGINAL_DENSE_PROFILE:
                with self.subTest(profile=profile),self.assertRaises(RuntimeError):N.reference_context(dict(declared,kind=profile))

    def test_reference_cannot_already_contain_any_candidate_leaf(self):
        base,candidate,policy,declared=self.fixtures()
        for key,value in N.ORIGINAL_DENSE_CONTROLS.items():
            bad=copy.deepcopy(base);bad['env'][key]=value
            with self.subTest(key=key),self.assertRaises(RuntimeError):N.config_transition(bad,candidate,policy,declared)
        bad=copy.deepcopy(base);bad['env'].pop('STRATA_Q4_HC_HPA_WEIGHTS')
        with self.assertRaises(RuntimeError):N.config_transition(bad,candidate,policy,declared)

    def test_native_state_plan_binds_actual_reference_source_elf_and_config(self):
        base,candidate,policy,declared=self.fixtures()
        reference=dict(N.ORIGINAL_DENSE_E12_REFERENCE['identity'],drafter='dflash2',spec=8)
        profiles={'reference':reference,'candidate':{'source_commit':'d'*40,'elf_sha256':'e'*64,
                  'config_sha256':'f'*64,'drafter':'dflash2','spec':8}}
        plan={'schema':N.NATIVE_SCHEMA,'policy':policy,'numerical_transition':declared}
        configs={'reference':base,'candidate':candidate}
        self.assertEqual(N.native_transition(plan,profiles,configs),N.ORIGINAL_DENSE_E12_DELTA)
        for key in N.ORIGINAL_DENSE_E12_REFERENCE['identity']:
            bad=copy.deepcopy(profiles);bad['reference'][key]=bad['candidate'][key]
            with self.subTest(key=key),self.assertRaises(RuntimeError):N.native_transition(plan,bad,configs)
        for transform in (old.prior.existing.gate.kernel_policy.state_reference_environment,
                          old.prior.existing.gate.kernel_policy.forced_reject_environment):
            env=transform(copy.deepcopy(candidate['env']))
            self.assertEqual({k:env[k] for k in N.ORIGINAL_DENSE_CONTROLS},N.ORIGINAL_DENSE_CONTROLS)

    def test_http_normalization_requires_context_and_five_deltas(self):
        base,candidate,_,declared=self.fixtures();context=declared['reference_context']
        self.assertEqual(C.ORIGINAL_DENSE_E12_REFERENCE,N.ORIGINAL_DENSE_E12_REFERENCE)
        self.assertEqual(C.ORIGINAL_DENSE_E12_DELTA,N.ORIGINAL_DENSE_E12_DELTA)
        self.assertEqual(C.normalize_reference_environment(candidate['env'],N.ORIGINAL_DENSE_E12_DELTA,
                         base['env'],N.ORIGINAL_DENSE_PROFILE,context),base['env'])
        self.assertEqual(C.normalize_reference_environment(base['env'],{},base['env'],N.ORIGINAL_DENSE_PROFILE,context),base['env'])
        for delta,ctx in ((N.ORIGINAL_DENSE_DELTA,context),(N.ORIGINAL_DENSE_E12_DELTA,None),({},context)):
            with self.subTest(delta=delta,context=ctx),self.assertRaises(RuntimeError):
                C.normalize_reference_environment(candidate['env'],delta,base['env'],N.ORIGINAL_DENSE_PROFILE,ctx)
        with self.assertRaises(RuntimeError):
            C.normalize_reference_environment(candidate['env'],N.ORIGINAL_DENSE_E12_DELTA,base['env'],N.COMPOSITION_PROFILE,context)
        phase_base,phase_candidate,_,_=old.OriginalDenseNumericalPolicy().fixtures()
        self.assertEqual(C.normalize_reference_environment(phase_candidate['env'],N.ORIGINAL_DENSE_DELTA,
                         phase_base['env'],N.ORIGINAL_DENSE_PROFILE),phase_base['env'])
        with self.assertRaises(RuntimeError):
            C.normalize_reference_environment(phase_candidate['env'],N.ORIGINAL_DENSE_DELTA,phase_base['env'],N.ORIGINAL_DENSE_PROFILE,context)

    def test_http_payload_carries_explicit_context_for_both_owned_roles(self):
        base,_,_,declared=self.fixtures();identity=N.ORIGINAL_DENSE_E12_REFERENCE['identity']
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ('render.py','common.py'):(root/name).write_text('# fixture\n')
            (root/'renderer-admission.json').write_text(json.dumps({'renderer':{}}))
            (root/'reference.json').write_text(json.dumps(base))
            production={'source_commit':identity['source_commit'],'binary':{'sha256':identity['elf_sha256']},
                'config':{'sha256':identity['config_sha256'],'path':str(root/'reference.json')},'model':'fixture'}
            candidate={'source_commit':'d'*40,'binary':{'sha256':'e'*64},'config':{'sha256':'f'*64},
                'numerical_transition':declared,'environment_delta':declared['environment_delta']}
            manifest={'recipe':{'production':production,'candidate':candidate},
                'files':{name:Candidate.sha(root/name) for name in ('render.py','common.py')}}
            for role in ('production','candidate'):
                payload=Candidate.helper_payload(root,manifest,'probe',role)
                self.assertEqual(payload['numerical_reference_context'],declared['reference_context'])
                self.assertEqual(payload['architecture_profile'],N.ORIGINAL_DENSE_PROFILE)
                self.assertEqual(payload['environment_delta'],{} if role=='production' else N.ORIGINAL_DENSE_E12_DELTA)
            bad=copy.deepcopy(manifest);bad['recipe']['production']['binary']['sha256']='bad'
            with self.assertRaises(RuntimeError):Candidate.helper_payload(root,bad,'probe','candidate')

    def test_http_reference_probe_rejects_wrong_binary_before_live_access(self):
        base,_,_,declared=self.fixtures();identity=N.ORIGINAL_DENSE_E12_REFERENCE['identity']
        for elf,config in [('bad',identity['config_sha256']),(identity['elf_sha256'],'bad')]:
            with self.subTest(elf=elf,config=config),self.assertRaises(RuntimeError):
                C.probe(None,config,elf,'fixture',{},N.ORIGINAL_DENSE_PROFILE,base,
                        numerical_reference_context=declared['reference_context'])

    def test_live_binding_cannot_drop_context_or_relabel_the_reference(self):
        context=copy.deepcopy(N.ORIGINAL_DENSE_E12_REFERENCE)
        before={'runtime_policy':{},'argv_sha256':'a','environment_sha256':'b',
                'elf_sha256':context['identity']['elf_sha256'],'config_sha256':context['identity']['config_sha256']}
        after={'runtime_policy':{},'argv_sha256':'a','base_environment_sha256':'b',
               'architecture_profile':N.ORIGINAL_DENSE_PROFILE,'numerical_reference_context':context}
        N.http_runtime_transition(before,after,N.ORIGINAL_DENSE_PROFILE,context)
        with self.assertRaises(RuntimeError):N.http_runtime_transition(before,after,N.ORIGINAL_DENSE_PROFILE)
        for field in ('elf_sha256','config_sha256'):
            with self.subTest(field=field),self.assertRaises(RuntimeError):
                N.http_runtime_transition(dict(before,**{field:'bad'}),after,N.ORIGINAL_DENSE_PROFILE,context)
        bad=dict(after);bad.pop('numerical_reference_context')
        with self.assertRaises(RuntimeError):N.http_runtime_transition(before,bad,N.ORIGINAL_DENSE_PROFILE,context)
        N.http_runtime_transition(before,bad,N.ORIGINAL_DENSE_PROFILE)

    def test_http_state_gate_cannot_inherit_phase_reference_receipt(self):
        _,_,_,declared=self.fixtures();identity=N.ORIGINAL_DENSE_E12_REFERENCE['identity']
        production={'source_commit':identity['source_commit'],'binary':{'sha256':identity['elf_sha256']},
                    'config':{'sha256':identity['config_sha256']}}
        candidate={'source_commit':'d'*40,'binary':{'sha256':'e'*64},'config':{'sha256':'f'*64},'numerical_transition':declared}
        plan={'schema':N.NATIVE_SCHEMA,'numerical_transition':declared,'policy':{},'mounts':{}}
        for role,item in (('reference',production),('candidate',candidate)):
            plan[role]={'source_commit':item['source_commit'],'elf_sha256':item['binary']['sha256'],
                        'config_sha256':item['config']['sha256'],'drafter':'dflash2','spec':8}
        checks={'numerical_resident_banks':N.bank_witness(old.body_log(),'native-original-dense'),
                'numerical_runtime_witness':N.runtime_witness(old.body_log(),'native-original-dense')}
        gate={'status':'NUMERICAL_OWN_TARGET_STATE_AND_ROLLBACK_PASS','production_selected':False,
              'promotion_qualified':False,'identity':{'mode':'state','plan':plan},
              'arms':[{'arm':arm,'checks':copy.deepcopy(checks)} for arm in ('reference','candidate','forced-reject')]}
        with patch.object(N.S,'state_policy_matches',return_value=True):
            N.http_state_gate(gate,production,candidate,{})
            bad=copy.deepcopy(gate);bad['identity']['plan']['numerical_transition'].pop('reference_context')
            with self.assertRaises(RuntimeError):N.http_state_gate(bad,production,candidate,{})
            wrong=copy.deepcopy(production);wrong['source_commit']='bad'
            with self.assertRaises(RuntimeError):N.http_state_gate(gate,wrong,candidate,{})


if __name__=='__main__':unittest.main()
