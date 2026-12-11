#!/usr/bin/env python3
"""NC-only HC tooling review. Imports pure code; never launches remote/build/HTTP work."""
from pathlib import Path
import argparse,ast,copy,difflib,hashlib,importlib,json,re,subprocess,sys
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
D=A/'t1-hc-release-preparation-v1.draft'
B=A/'t1-pw2-release-preparation-v1'
V=B/'canonical-9b506394674a/build-tools-v2'
PREP=A/'prepare_t1_hc_release_tools_draft_v1.py'
PROOF=A/'t1-hc-release-preparation-v1/root-qualification.json'
PROOF_SHA='7605748f95b0b01f51fcb7c29cf33b3581ddbff6006a795f4440178cc6a6c10e'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def jb(q):return(json.dumps(q,ensure_ascii=False,indent=2,sort_keys=True)+'\n').encode()
def ast_function(p,name):
 nodes=[x for x in ast.walk(ast.parse(Path(p).read_text()))if isinstance(x,ast.FunctionDef)and x.name==name]
 assert len(nodes)==1,(p,name,len(nodes));return ast.dump(nodes[0],include_attributes=False)
def render_only():
 # Stop the preparer before its first output-directory creation. No shell mocks
 # or remote entrypoints are invoked; only its donor reads/string transformations.
 t=ast.parse(PREP.read_text());f=next(x for x in t.body if isinstance(x,ast.FunctionDef)and x.name=='main')
 i=next(i for i,n in enumerate(f.body)if isinstance(n,ast.Expr)and isinstance(n.value,ast.Call)
  and isinstance(n.value.func,ast.Attribute)and isinstance(n.value.func.value,ast.Name)
  and n.value.func.value.id=='D'and n.value.func.attr=='mkdir')
 fields=('cp','review','env','native','donor_pins')
 f.body=f.body[:i]+[ast.Return(ast.Dict(keys=[ast.Constant(k)for k in fields],values=[ast.Name(k,ast.Load())for k in fields]))]
 ast.fix_missing_locations(t);ns={'__name__':'host_render_only','__file__':str(PREP)}
 exec(compile(t,str(PREP),'exec'),ns);ns['D']=A/'hc-host-render-no-files-are-created'
 assert not ns['D'].exists();return ns['main']()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--refresh-metadata',action='store_true');ap.add_argument('--out',required=True)
 v=ap.parse_args();out=Path(v.out);assert out.parent==A and not out.exists()
 assert not sys.flags.optimize;sys.dont_write_bytecode=True
 rendered=render_only()
 for name,text in rendered['cp'].items():
  if name.endswith('.py'):assert(D/name).read_text()==text,('generated executable differs from reproducer',name)
 for name in ('hc_policy','selected_r1'):sys.modules.pop(name,None)
 sys.path.insert(0,str(D));hp=importlib.import_module('hc_policy');c=importlib.import_module('release_contract')
 prod=importlib.import_module('production_common');r1=importlib.import_module('selected_r1')
 contract=dict(status='SCHEMA_ONLY_NOT_A_QUALIFICATION_PROOF',required_status=hp.ROOT_STATUS,
  serving_elf=hp.ELF,base_elf=hp.R1_ELF,build_base_elf=hp.BUILD_BASE_ELF,candidate_sources=hp.RUNTIME_SOURCES,
  inherited_R1_root_proof_sha256=hp.R1_ROOT_PROOF_SHA,inherited_R1_qualification_sha256=hp.R1_QUALIFICATION_SHA,
  qualified_runtime_flags=rendered['env'],qualified_native_args=rendered['native'],root_gate_decisions=hp.DECISIONS,
  required_known_analysis=hp.KNOWN_ANALYSIS,pending_heldout_status=hp.HELDOUT_STATUS,
  completed_heldout_analysis_sha256=hp.HELDOUT_ANALYSIS_SHA,reviewed_large_curated_source_pins=hp.CURATED_SOURCE_PINS,
  production_decision_scope='same-policy stock T1 HC short runtime update',
  gate_entry_fields=['manifest_sha256','run','raw_files','expected_exit','preserved_failure'],
  future_commit=None,build_started=False,production_promoted=False)
 if v.refresh_metadata:
  amendment=A/'t1-hc-release-preparation-v1-draft-amendment.json';assert not amendment.exists()
  prior=read(A/'t1-hc-release-preparation-v1-draft-receipt.json')
  for name in ('README_RU.md','tooling-source-review.json'):(D/name).write_text(rendered['cp'][name])
  (D/'root-proof-contract.json').write_bytes(jb(contract))
  mapping={'release_contract.py':V/'release_contract.py','prepare_source_hc_v5.py':V/'prepare_source_t1_v4.py',
   'build_main_hc_v5_delta.py':V/'build_main_t1_v4_delta.py','production_common.py':B/'production_common.py',
   'verify_selected_hc.py':B/'verify_selected_t1.py','http_smoke_hc.py':B/'http_smoke_t1.py','promote_hc.py':B/'promote_t1.py'}
  for name,p in mapping.items():
   diff=''.join(difflib.unified_diff(p.read_text().splitlines(keepends=True),(D/name).read_text().splitlines(keepends=True),fromfile=str(p),tofile=name))
   (D/'donor-diff'/(name+'.patch')).write_text(diff)
  files={str(p.relative_to(D)):sha(p)for p in sorted(D.rglob('*'))if p.is_file()and p.name!='draft-manifest.json'and '__pycache__'not in p.parts}
  (D/'draft-manifest.json').write_bytes(jb(dict(schema='t1-hc-canonical-release-draft-v1',draft=True,frozen=False,files=files)))
  result=dict(name=D.name,path=str(D),draft_manifest_sha256=sha(D/'draft-manifest.json'),
   source_preparer_sha256=sha(D/'prepare_source_hc_v5.py'),builder_sha256=sha(D/'build_main_hc_v5_delta.py'),
   production_preparer_sha256=sha(D/'prepare_release_hc.py'),preparer_sha256=sha(PREP),
   proof_contract_sha256=sha(D/'root-proof-contract.json'),pinned_inputs_checked=True,
   CPU_build_started=False,GPU_started=False,production_prepared=False,production_selected=False)
  (A/'t1-hc-release-preparation-v1-draft-receipt.json').write_bytes(jb(result))
  amendment.write_bytes(jb(dict(status='UNFROZEN_DRAFT_EXPLICIT_AMENDMENT',prior_receipt=prior,current_receipt=result,
   changes=['Pin actual completed heldout status/hash supplied by root; preserve combined P1 FAIL.',
    'Pin exact large curated canonical Git blob; actual source.diff size check before output creation.',
    'Correct library-provenance comment; all nine actual v5 archives remain required at build.',
    'Refresh generated documentation, schema-only contract and hashes.'],
   preparation_failures_preserved=['Initial apply_patch format reject: no files created.',
    'Preparer attempted absent HTTP native-args.json; failed before draft directory creation; replaced by pinned state-v2 native args.',
    'Draft amendment context mismatch: apply_patch preflight rejected all files; applied with actual one-space indentation.',
    'Transient copied large-blob SHA typo corrected before host review; template/generated equality is required.'],
   no_frozen_packet_G_hardware_build_or_production_mutation=True)))
 assert read(D/'root-proof-contract.json')==json.loads(jb(contract))
 for name,text in rendered['cp'].items():assert(D/name).read_text()==text,name
 m=read(D/'draft-manifest.json');assert m['draft']and not m['frozen']
 actual={str(p.relative_to(D)):sha(p)for p in D.rglob('*')if p.is_file()and p.name!='draft-manifest.json'and '__pycache__'not in p.parts}
 assert actual==m['files']
 compiled=[]
 for p in list(D.glob('*.py'))+[PREP,*sorted((A/'t1_hc_release_tools_draft_v1_src').glob('*.py'))]:
  compile(p.read_bytes(),str(p),'exec',dont_inherit=True);compiled.append(str(p))
 unchanged={}
 for name in ('canonical_entries',):
  assert ast_function(D/'prepare_source_hc_v5.py',name)==ast_function(V/'prepare_source_t1_v4.py',name);unchanged[name]=True
 for name in ('entries_by_path','relative_path','verify_filesystem_tree','read_flat_tar','validate_configure'):
  assert ast_function(D/'release_contract.py',name)==ast_function(V/'release_contract.py',name);unchanged[name]=True
 for name in ('cleanup_owned','call'):
  assert ast_function(D/'build_main_hc_v5_delta.py',name)==ast_function(V/'build_main_t1_v4_delta.py',name);unchanged[name]=True
 assert ast_function(D/'production_common.py','validate_config')==ast_function(B/'production_common.py','validate_config');unchanged['validate_config']=True
 assert ast_function(D/'promote_hc.py','wait_empty')==ast_function(B/'promote_t1.py','wait_empty');unchanged['KFD_fail_closed_wait_empty']=True
 def assigned_ast(p,name):
  x=next(x for x in ast.walk(ast.parse(p.read_text()))if isinstance(x,ast.Assign)and any(isinstance(y,ast.Name)and y.id==name for y in x.targets))
  return ast.dump(x.value,include_attributes=False)
 assert assigned_ast(D/'build_main_hc_v5_delta.py','docker')==assigned_ast(V/'build_main_t1_v4_delta.py','docker');unchanged['CPU_container_resources_RO_mounts_no_devices']=True
 source=(D/'prepare_source_hc_v5.py').read_text();constants=[x.value for x in ast.walk(ast.parse(source))if isinstance(x,ast.Constant)]
 assert '\trefs/heads/main'in constants and '\\trefs/heads/main'not in constants
 assert source.index('actual packet member exceeds reviewed bound before freeze')<source.index('    out.mkdir()')
 assert not any(s in (D/'build_main_hc_v5_delta.py').read_text()for s in ('verify_selected_i15','old_verify(','all_four_libraries_byte_identical_to_I15'))
 assert 'QUALIFIED_I15_RESTORED'not in (D/'promote_hc.py').read_text()
 assert len(hp.ALL_LIBRARIES)==len(hp.BASE_ALL_LIBRARIES)==9
 assert[n for n in hp.ALL_LIBRARIES if hp.ALL_LIBRARIES[n]!=hp.BASE_ALL_LIBRARIES[n]]==['libstrata_prefill.a']
 assert hp.N4_SHA=='191849b285842c17dd3539a8a106e97e25aa9665dc47802daba1625f8fa64c8c'
 original=read(B/'actual-release/config.json');assert sha(B/'actual-release/config.json')==r1.CONFIG_SHA
 assert sha(B/'actual-release/qualification.json')==r1.QUAL_SHA and sha(B/'actual-release/compose.yaml')==r1.COMPOSE_SHA
 assert sha(B/'actual-deployment/deployed.json')==r1.DEPLOYED_SHA
 assert prod.ENV==dict(original['env'],**hp.HC_ENV_DELTA)==c.PRODUCTION_ENV
 http=A/'t1-hc-profile-feedback-heldout-v1'
 assert hp.QUALIFIED_NATIVE_ARGS==['--serve',*read(http/'baseline-http-config.json')['args']]
 httpflags=dict(read(http/'env.json'),STRATA_UD_T1_CPU_ROLE_VIEW='1',**hp.HC_ENV_DELTA)
 assert httpflags.pop('STRATA_DECODE_TIMING')=='1'and httpflags==prod.ENV
 synthetic_release=r1.PROD/'releases/HOST_ONLY_NOT_A_SELECTED_RELEASE';prefix='/src/releases/'+synthetic_release.name
 cfg=copy.deepcopy(original);cfg['args']=[x.replace(prod.BUILD_ASSET_RELEASE,prefix)for x in hp.QUALIFIED_NATIVE_ARGS[1:]]
 cfg['tokenizer']=prefix+'/pack/tokenizer';cfg['env']=dict(prod.ENV);prod.validate_config(cfg,synthetic_release)
 assert{k:v for k,v in cfg['env'].items()if original['env'].get(k)!=v}==hp.HC_ENV_DELTA
 assert all(cfg[k]==v for k,v in original.items()if k not in ('args','env','tokenizer'))
 assert sha(PROOF)==PROOF_SHA;q=read(PROOF);hp.validate_proof(q,prod.ENV)
 rejected=[]
 def reject(label,value):
  try:hp.validate_proof(value,prod.ENV)
  except (RuntimeError,AssertionError,KeyError,TypeError):rejected.append(label)
  else:raise AssertionError(('accepted invalid HC proof',label))
 reject('old R1 proof',read(B/'root-qualification.json'))
 for label,key,value in [('pending status','status','PENDING'),('wrong rollback','base_elf',hp.BUILD_BASE_ELF),
  ('wrong build donor','build_base_elf',hp.R1_ELF),('missing third source','candidate_sources',{'src/program/generate.cpp':hp.RUNTIME_SOURCES['src/program/generate.cpp']}),
  ('default ON','default_OFF',False),('wrong N4','N4_kernel_object_sha256','0'*64),('preclaimed deployment','production_promoted',True)]:
  bad=copy.deepcopy(q);bad[key]=value;reject(label,bad)
 for flag,value in [('STRATA_KNOWN_PP4','1'),('STRATA_IQ_MT_MIN','1'),('STRATA_HC_BF16_N4_SHORT_SHADOW','1'),('STRATA_HC_BF16_N4_SHORT','0')]:
  bad=copy.deepcopy(q);bad['qualified_runtime_flags'][flag]=value;reject(flag,bad)
 bad=copy.deepcopy(q);bad['analysis_sha256']['heldout']='0'*64;reject('unreviewed HTTP analysis',bad)
 bad=copy.deepcopy(q);bad['production_decision']['new_profile_selected']=True;reject('new placement selection',bad)
 bad=copy.deepcopy(q);bad['libraries']['libstrata_prefill.a']=hp.BASE_ALL_LIBRARIES['libstrata_prefill.a'];reject('old prefill library',bad)
 base=read(A/'i15-release-preparation/source-bundle/payload/manifest.json');entries=copy.deepcopy(base['entries']);by={x['path']:x for x in entries}
 for name,digest in hp.RUNTIME_SOURCES.items():
  p=A/'t1-hc-short-i15-runtime-v5'/name;assert sha(p)==digest
  by[name].update(sha256=digest,bytes=p.stat().st_size)
 assert set(c.validate_tree_delta(base,entries))==set(hp.RUNTIME_SOURCES)
 delta_rejected=[]
 for label,mutate in [('unreviewed runtime',lambda es:es.append(dict(path='src/core/UNREVIEWED.cpp',mode='100644',bytes=0,sha256='0'*64))),
  ('deleted tracked path',lambda es:es.pop()),('runtime mode',lambda es:next(x for x in es if x['path']=='src/program/generate.cpp').update(mode='100755')),
  ('wrong candidate source',lambda es:next(x for x in es if x['path']=='src/prefill/prefill.cpp').update(sha256='0'*64))]:
  bad=copy.deepcopy(entries);mutate(bad)
  try:c.validate_tree_delta(base,bad)
  except RuntimeError:delta_rejected.append(label)
  else:raise AssertionError(label)
 log=(A/'t1-hc-profile-feedback-heldout-v1-raw/run/01-N1/engine.log').read_text()
 verifier=ast.parse((D/'verify_selected_hc.py').read_text());patterns=[x.value for x in ast.walk(verifier)if isinstance(x,ast.Constant)and isinstance(x.value,str)and x.value.startswith('(?m)^HC_N4_')]
 assert len(patterns)==2
 assert re.findall(patterns[0],log)==['0','1','2','3']
 assert re.findall(patterns[1],log)==[('0','0:10'),('1','10:23'),('2','23:36'),('3','36:48')]
 control=(A/'t1-hc-profile-feedback-heldout-v1-raw/run/00-C0/engine.log').read_text();assert all(not re.findall(p,control)for p in patterns)
 checked=json.loads(subprocess.check_output([sys.executable,'-B',str(D/'prepare_source_hc_v5.py'),'--check-inputs'],text=True,timeout=60))
 assert checked==read(D/'pinned-input-check.json')and checked['source_bundle_created']is False
 assert not list(D.glob('canonical-*')),'host review must not select a canonical source or build'
 result=dict(status='NC_HC_RELEASE_TOOLING_HOST_REVIEW_PASS',draft_manifest_sha256=sha(D/'draft-manifest.json'),
  root_proof_schema_checked_sha256=PROOF_SHA,root_evidence_independent_review_by_this_script=False,
  executable_files_reproduced_byte_exact=len([n for n in rendered['cp']if n.endswith('.py')]),compiled_files=len(compiled),
  unchanged_donor_AST_functions=unchanged,invalid_proofs_rejected=rejected,invalid_runtime_deltas_rejected=delta_rejected,
  exact_R1_pins_and_three_flag_delta=True,HTTP_native_args_match_state_and_production=True,
  HTTP_only_extra_engine_diagnostic='STRATA_DECODE_TIMING=1; not selected in production',
  selected_HC_startup_regex_replayed_actual_N1=True,default_OFF_control_has_no_HC_prepare=True,
  all_nine_expected_archives_checked_by_builder=True,actual_isolated_nine_archive_inspection_pending_on_root_build=True,
  canonical_full_file_path_mode_size_SHA_algorithm_preserved=True,actual_commit_and_source_diff_size_pending=True,
  reviewed_curated_file_pins=hp.CURATED_SOURCE_PINS,pinned_donors_rechecked=True,
  no_GPU_MI50_HTTP_Docker_build_G_or_production_action=True,source_bundle_created=False,
  before_after_and_rollback='explicit selected T1R1 404b only; I15 is immutable source/assets donor',
  files=m['files'],review_script_sha256=sha(__file__))
 out.write_bytes(jb(result));print(json.dumps(dict(status=result['status'],output=str(out),sha256=sha(out),draft_manifest_sha256=result['draft_manifest_sha256'])))

if __name__=='__main__':main()
