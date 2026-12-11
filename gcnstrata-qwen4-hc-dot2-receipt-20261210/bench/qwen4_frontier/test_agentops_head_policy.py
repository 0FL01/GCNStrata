"""Head revision admission, T1 provenance and target-work rejection checks."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import agentops_head_policy as P
import agentops_http_candidate as C
import agentops_http_container as R
import agentops_http_head_window as W
import agentops_http_window as Owner
import agentops_spec_policy as S


def fixture():
    policy={'kind':S.PROFILE,'drafter':{'path':'/packs/draft-Q4_0.gguf','sha256':'a'*64},
            'companions':{k:{'path':'/packs/draft-'+k+'.gguf','sha256':'b'*64} for k in ('Q8_0','BF16')}}
    declared={'kind':P.PROFILE,'reference_target':'/model/old.gguf','candidate_target':'/model/new.gguf',
              'graft':{'path':'/proof/graft.json','sha256':'c'*64},'proof':{'path':'/proof/bytes.json','sha256':'d'*64}}
    base={'exe':'/qualified-strata','log':'/dev/stderr','tokenizer':'/model/tokenizer','args':[
        '--spec','8','--pipeline-windows','0','--prompt-cache','0','--max-context','350000','--kv','int8',
        '--adapt-every','0','--native','/model/old.gguf','--native-dense-gguf','/model/old.gguf'],
        'env':{'STRATA_DFLASH2':'/packs/draft-Q4_0.gguf','STRATA_DFLASH2_TARGET':'/model/old.gguf',
               'STRATA_DFLASH2_QWEN_HEAD':'q8','STRATA_DFLASH2_QWEN_PROFILE':'mixed','STRATA_DFLASH2_QWEN_FAST':'1',
               'STRATA_DFLASH2_T':'0','STRATA_Q4_Q8_POLICY':'1','STRATA_KEEP':'1'}}
    candidate=copy.deepcopy(base)
    candidate['args']=[declared['candidate_target'] if x==declared['reference_target'] else x for x in base['args']]
    candidate['env']['STRATA_DFLASH2_TARGET']=declared['candidate_target']
    return base,candidate,policy,declared


class Admission(unittest.TestCase):
    def test_build_history_keeps_full_build_gate_and_rejects_unreviewed_incremental(self):
        identity={'source_commit':'a'*40,'elf_sha256':'b'*64}
        build={'status':'COMPILE_LINK_PASS','source_commit':'a'*40,'sha256':{'strata':'b'*64},
               'gpu_execution':False,'source_manifest_sha256':'c'*64,'ggml_tracked_status':'',
               'flags':{'STRATA_GEOMETRY':'q4_lite','CMAKE_HIP_ARCHITECTURES':'gfx906'}}
        Owner.admit_decode_build(build,identity,'d'*64)
        build['flags']['CMAKE_HIP_ARCHITECTURES']='gfx908'
        with self.assertRaises(RuntimeError):Owner.admit_decode_build(build,identity,'d'*64)
        # A caller cannot turn a new incremental receipt into the reviewed Q8 build.
        with self.assertRaises(RuntimeError):
            Owner.admit_decode_build({'status':'CPU_INCREMENTAL_ENGINE_BUILD_PASS'},identity,'d'*64)

    def test_only_explicit_target_addresses_change(self):
        base,candidate,policy,head=fixture();delta=P.transition(head)
        C.config_delta(base,candidate,delta,policy,head_transition=head)
        changes=[lambda x:x.update(tokenizer='/different'),lambda x:x['env'].update(STRATA_Q4_Q8_POLICY='0'),
                 lambda x:x['env'].update(STRATA_DFLASH2_TARGET='/model/old.gguf'),
                 lambda x:x['args'].__setitem__(x['args'].index('--native-dense-gguf')+1,'/model/old.gguf'),
                 lambda x:x['args'].extend(['--native','/model/new.gguf']),
                 lambda x:x['args'].__setitem__(x['args'].index('--max-context')+1,'32768')]
        for change in changes:
            bad=copy.deepcopy(candidate);change(bad)
            with self.assertRaises(RuntimeError):C.config_delta(base,bad,delta,policy,head_transition=head)
        with self.assertRaises(RuntimeError):C.config_delta(base,candidate,delta,policy)
        with self.assertRaises(RuntimeError):C.config_delta(base,candidate,delta,policy,{'kind':'other'},head)

    def test_t1_is_explicit_no_drafter_and_cannot_pass_df_admission(self):
        base,candidate,policy,head=fixture()
        candidate['args'][candidate['args'].index('--spec')+1]='2'
        candidate['env']={k:v for k,v in candidate['env'].items() if not k.startswith('STRATA_DFLASH2')}
        C.config_delta(base,candidate,{},policy,head_transition=head,reference_only=True)
        invalid=copy.deepcopy(candidate);invalid['args'][invalid['args'].index('--spec')+1]='1'
        with self.assertRaises(RuntimeError):C.config_delta(base,invalid,{},policy,head_transition=head,reference_only=True)
        with self.assertRaises(RuntimeError):C.config_delta(base,candidate,{},policy,head_transition=head)
        candidate['args'].extend(['--mtp','/model/mtp'])
        with self.assertRaises(RuntimeError):C.config_delta(base,candidate,{},policy,head_transition=head,reference_only=True)

    def test_probe_normalizes_only_reviewed_addresses_and_mode(self):
        base,candidate,policy,head=fixture()
        self.assertEqual(R.normalize_head(candidate['args'],candidate['env'],base['args'],base['env'],head,False,True),base['env'])
        R.normalize_head(base['args'],base['env'],base['args'],base['env'],head,False,False)
        candidate['args'][candidate['args'].index('--spec')+1]='2'
        candidate['env']={k:v for k,v in candidate['env'].items() if not k.startswith('STRATA_DFLASH2')}
        R.normalize_head(candidate['args'],candidate['env'],base['args'],base['env'],head,True,True)
        with self.assertRaises(RuntimeError):R.normalize_head(candidate['args'],candidate['env'],base['args'],base['env'],head,False,True)
        candidate['env']['STRATA_DFLASH2']='/packs/draft-Q4_0.gguf'
        with self.assertRaises(RuntimeError):R.normalize_head(candidate['args'],candidate['env'],base['args'],base['env'],head,True,True)

    def test_full_regions_and_later_mutation_are_checked(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);old=root/'old.gguf';new=root/'new.gguf';old.write_bytes(b'prefixOLDsuffix');new.write_bytes(b'prefixNEWsuffix')
            digest=lambda b:S.digest(b)
            graft=dict(P.GRAFT,offset=6,bytes=3,gguf_bytes=15,old_head_sha256=digest(b'OLD'),new_head_sha256=digest(b'NEW'),
                       unchanged_bytes={'prefix_sha256':digest(b'prefix'),'suffix_sha256':digest(b'suffix')})
            gp=root/'graft.json';gp.write_bytes(P.encoded(graft));proof=root/'proof.json'
            with patch.object(P,'GRAFT',graft):
                P.verify_graft(str(old),str(new),gp,proof)
                transition={'kind':P.PROFILE,'reference_target':str(old),'candidate_target':str(new),
                            'graft':{'path':str(gp),'sha256':P.sha(gp)},'proof':{'path':str(proof),'sha256':P.sha(proof)}}
                P.validate_files(transition)
                replacement=root/'replacement.gguf';replacement.write_bytes(b'prefixNEWsuffiX');replacement.replace(new)
                with self.assertRaises(RuntimeError):P.validate_files(transition)
                with self.assertRaises(RuntimeError):P.verify_graft(str(old),str(new),gp,root/'second.json')

    def test_qol_requires_matched_controls_and_preserves_legitimate_unicode(self):
        base={'case_sha256':'a'*64,'sampling':{'seed':1234},'mechanical_passes':20,'cases':[
              {'id':str(i),'language':'zh' if i==0 else 'ru','assessment':{'checks':{'nonempty':True,'unicode':True},
               'mechanical_pass':True},'finish_reason':'stop'} for i in range(20)]}
        candidate=copy.deepcopy(base)
        self.assertEqual(W.compare_qol(base,candidate)['status'],'MECHANICAL_NONREGRESSION_PASS')
        candidate['cases'][0]['assessment']['checks']['unicode']=False
        self.assertEqual(W.compare_qol(base,candidate)['status'],'REVIEW_REQUIRED')
        candidate['sampling']['seed']=99
        with self.assertRaises(RuntimeError):W.compare_qol(base,candidate)


class CanonicalReference(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.body={'model':'model','messages':[{'role':'user','content':'hello'}]}
        self.request=S.digest(P.encoded(self.body))
        self.work={'fresh_tokens':2,'reused_tokens':0,'output_tokens':1,'engine_generated':1,
                   'draft_offered':0,'draft_accepted':0,'prefill_ms':2.,'decode_ms':3.,'http_s':.01,'ttft_s':.002,
                   'history':{'ram_blobs':0,'file_blobs':0}}
        row=dict(self.work,task_id='task',index=1,request_sha256=self.request,input_ids_sha256='e'*64,
                 application_exact=False,usage_exact=True,counters_exact=True)
        self.package={'schema':1,'kind':'agentops-exact-http-requests','tasks':{'task':'f'*64},'sampling':{'seed':1},'limits':{},
                      'rows':[{'task_id':'task','index':1,'request':self.body,'request_sha256':self.request,
                               'expected_message':{'content':'old-head'},'expected_usage':{'prompt_tokens':2,'completion_tokens':1},
                               'expected_observation':dict(self.work,finish_reason='stop')}]}
        self.raw={'request_sha256':self.request,'model':'model','message':{'content':'new-head'},'finish_reason':'stop',
                  'usage':{'prompt_tokens':2,'completion_tokens':1}}
        (self.root/'response-0001.json').write_bytes(P.encoded(self.raw))
        self.measurement={'kind':'agentops-replay','status':'MISMATCH','identity':{'source_commit':'a'*40,'elf_sha256':'b'*64,'config_sha256':'c'*64},
                          'package_sha256':S.digest(self.package),'implementation_sha256':'d'*64,'tasks':self.package['tasks'],
                          'sampling':self.package['sampling'],'limits':{},'runtime_policy':{'spec':2,'context':350000},
                          'input_witness_sha256':'e'*64,'rows':[row],'totals':{'generated':1}}

    def tearDown(self):self.tmp.cleanup()
    def aggregate(self,rows):return {'generated':sum(r['engine_generated'] for r in rows)}

    def test_freeze_retains_old_raw_status_and_changes_only_expectations(self):
        original=copy.deepcopy(self.measurement);old_package=copy.deepcopy(self.package)
        frozen,proof=P.freeze_t1(self.package,self.measurement,self.root,lambda x:x,self.aggregate)
        self.assertEqual(self.measurement,original);self.assertEqual(self.package,old_package)
        self.assertEqual(proof['raw_t1_status'],'MISMATCH');self.assertEqual(frozen['rows'][0]['request'],self.body)
        self.assertEqual((proof['actual_window_width'],proof['verifier_capacity']),(1,2))
        self.assertEqual(frozen['rows'][0]['expected_message'],{'content':'new-head'})
        self.assertEqual(frozen['rows'][0]['expected_observation']['finish_reason'],'stop')

    def test_same_head_exact_proof_rejects_output_or_target_work_change(self):
        frozen,_=P.freeze_t1(self.package,self.measurement,self.root,lambda x:x,self.aggregate)
        candidate=copy.deepcopy(self.measurement);candidate['runtime_policy']['spec']=8
        candidate['package_sha256']=S.digest(frozen);candidate['identity']['config_sha256']='f'*64
        candidate['rows'][0].update(application_exact=True,usage_exact=True,draft_offered=2,draft_accepted=0,counters_exact=False)
        result=P.replay_compare(self.measurement,candidate,frozen,self.root,lambda x:x,self.aggregate)
        self.assertEqual(result['status'],'EXACT_SAME_HEAD_T1_TARGET_PASS')
        self.assertFalse(result['old_head_output_equality_claim'])
        for mutate in (lambda x:x['rows'][0].update(engine_generated=2),lambda x:x['rows'][0].update(application_exact=False),
                       lambda x:x['identity'].update(elf_sha256='0'*64),lambda x:x['runtime_policy'].update(context=32768)):
            bad=copy.deepcopy(candidate);mutate(bad)
            with self.assertRaises(RuntimeError):P.replay_compare(self.measurement,bad,frozen,self.root,lambda x:x,self.aggregate)
        self.raw['message']['content']='silently changed'
        (self.root/'response-0001.json').write_bytes(P.encoded(self.raw))
        with self.assertRaises(RuntimeError):P.replay_compare(self.measurement,candidate,frozen,self.root,lambda x:x,self.aggregate)

    def test_reference_with_active_drafter_cannot_be_frozen(self):
        self.measurement['rows'][0]['draft_offered']=1
        with self.assertRaises(RuntimeError):P.freeze_t1(self.package,self.measurement,self.root,lambda x:x,self.aggregate)


if __name__=='__main__':unittest.main()
