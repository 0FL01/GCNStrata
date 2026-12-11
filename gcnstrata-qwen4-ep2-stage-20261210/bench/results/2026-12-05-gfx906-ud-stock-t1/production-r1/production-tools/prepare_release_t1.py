#!/usr/bin/env python3
"""Prepare immutable stock T1 from published canonical bytes; never select or restart it."""
from pathlib import Path
import argparse, copy, fcntl, json, os, re, shutil, subprocess, sys
import production_common as c

def main():
 ap=argparse.ArgumentParser(description=__doc__)
 for key in ('commit','proof','proof-sha256','build-receipt','build-receipt-sha256'):
  ap.add_argument('--'+key,required=True)
 v=ap.parse_args()
 assert not sys.flags.optimize and os.uname().nodename.split('.')[0]=='amude'
 assert re.fullmatch('[0-9a-f]{40}',v.commit) and v.commit!=c.BASE_COMMIT
 proof_path=Path(v.proof);build_receipt=Path(v.build_receipt)
 assert proof_path.is_absolute() and build_receipt.is_absolute()
 assert c.sha(proof_path)==v.proof_sha256 and c.sha(build_receipt)==v.build_receipt_sha256
 q=c.read(proof_path);b=c.read(build_receipt);B=build_receipt.parent;S=Path(b['source_directory'])
 assert B.parent==c.LAB and S.parent==c.ROOT
 assert q['status']=='STOCK_T1_PW2_RUNTIME_BASELINE_ROOT_VERIFIED'
 assert q['serving_elf']==c.ELF and q['base_elf']==c.BASE_ELF
 assert q['candidate_sources']=={'src/program/generate.cpp':c.SOURCE}
 assert q['qualified_runtime_flags']==c.ENV
 # The v3 draft required perfect additional model semantics; it was never selected.
 # This v4 baseline qualifies the exact host optimization on the same stock policy.
 # Frozen FAILs, model defects and the routing suite's turn-limit stay explicit.
 decisions={
  'unchanged_weights_and_numeric_format':True,
  'same_policy_role_views_exact':True,
  'committed_state_and_MTP_commit_rollback_qualified':True,
  'STOP_drain_reset_remount_and_256K_qualified':True,
  'heldout_frozen_tests_passed_control_and_candidate':True,
  'heldout_complete_model_history_exact_control_and_candidate':True,
  'actual_binary_identity_pinned':True,
  'task_quality_limitations_disclosed':True}
 assert q['root_gate_decisions']==decisions
 assert q['production_decision']['scope']=='same-policy stock T1 runtime baseline'
 assert q['production_decision']['frozen_tests_or_budgets_changed'] is False
 assert q['production_decision']['full_task_correctness_claim'] is False
 assert q['production_decision']['all_AgentOps_tasks_passed_claim'] is False
 assert q['production_decision']['known_stock_model_limitations']
 assert q['production_decision']['diagnostic_feedback_policy']=='frozen-save-subtest-address-and-socketserver-loopback-port-v1'
 assert q['analysis']['state']['status']=='ROOT_T1_DEFAULT_PW2_ROLEVIEW_STATE_FUNCTIONAL_PASS'
 assert q['analysis']['heldout']['status']=='ROOT_T1_DEFAULT_PW2_STABLE_FEEDBACK_RUNTIME_AND_TESTS_PASS'
 assert {'baseline','abba','state','agentops','heldout','routing_quality_limits'}<=set(q['analysis'])
 assert b['status']=='CANONICAL_T1_V4_CPU_BUILD_BYTE_PARITY_PASS'
 assert b['commit']==v.commit and b['ELF']==c.ELF and b['base_ELF']==c.BASE_ELF
 assert b['root_proof_sha256']==v.proof_sha256 and b['isolated_v4_byte_identical']
 assert b['libraries']==c.LIBRARIES and b['all_four_libraries_byte_identical_to_I15']
 assert not b['GPU_devices_passed'] and not b['production_promoted'] and not b['production_mutated']
 assert (B/'build.exit').read_text().strip()=='0'
 assert c.sha(B/'source-receipt.json')==b['source_receipt_sha256']
 sr=c.read(B/'source-receipt.json');assert sr['commit']==v.commit and sr['image']==c.IMAGE
 assert c.sha(B/'source-tree-parity.json')==b['source_tree_sha256']
 assert c.read(B/'source-tree-parity.json')['all_files_identical_to_canonical_git_archive']
 for name,digest in {'strata':c.ELF,**c.LIBRARIES}.items():assert c.sha(B/name)==digest,name
 assert c.sha(S/'src/program/generate.cpp')==c.SOURCE
 assert c.sha(S/'serve/server.py')==c.SERVER and c.sha(S/'serve/frontend.py')==c.FRONTEND
 name='gfx906-ud31-stock-t1-pw2-r1-'+v.commit[:8]+'-20261205'
 release=c.PROD/'releases'/name
 config=c.PROD/'configs'/('qwen38-ud31-stock-t1-pw2-'+v.commit[:8]+'-20261205.json')
 compose=c.ROOT/('qualified-compose-stock-t1-'+v.commit[:8]+'.yaml')
 receipt=c.ROOT/('prepare-stock-t1-'+v.commit[:8]+'-v1')
 assert not any(p.exists() or p.is_symlink() for p in (release,config,compose,receipt))
 with Path('/home/radneon/strata-rd/gpu.lock').open('rb') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  receipt.mkdir();c.old_verify(receipt/'before-identity.json')
  assert c.sha(c.PROD/'compose.yaml')==c.BASE_COMPOSE
  inherited=c.read(c.BASE_RELEASE/'qualification.json');base_config=Path(inherited['config'])
  assert c.sha(c.BASE_RELEASE/'qualification.json')==c.BASE_QUAL
  assert c.sha(base_config)==c.BASE_CONFIG
  assert inherited['commit']==c.BASE_COMMIT and inherited['elf']==c.BASE_ELF
  for key,digest in [('strata',c.BASE_ELF),('server.py',c.SERVER),('frontend.py',c.FRONTEND)]:
   assert c.sha(c.BASE_RELEASE/key)==digest
  for key in ('server','frontend'):
   assert c.sha(c.PROD/'serve'/(key+'.py'))==inherited['host_'+key+'_source_sha256']
  expected_names={'t1-stock-i15-baseline-v2','t1-roleview-i15-abba-v1',
   't1-roleview-i15-state-v1','t1-roleview-i15-agentops-v1',
   't1-pw2-default-roleview-state-v1','t1-pw2-feedback-pipe-heldout-v1',
   't1-pw2-default-agentops-routing-v2'}
  assert set(q['gates'])==expected_names
  expected_failures={'t1-roleview-i15-agentops-v1','t1-pw2-feedback-pipe-heldout-v1',
   't1-pw2-default-agentops-routing-v2'}
  gates={}
  for gate,g in q['gates'].items():
   h=c.ROOT/gate;assert c.sha(h/'manifest.json')==g['manifest_sha256']
   for rel,digest in c.read(h/'manifest.json')['files'].items():
    assert not Path(rel).is_absolute() and '..' not in Path(rel).parts
    assert c.sha(h/rel)==digest,rel
   expected_exit=int(gate in expected_failures)
   assert g['expected_exit']==expected_exit
   assert all((h/n).read_text().strip()==str(expected_exit) for n in ('job.exit','lease.exit'))
   run=Path((h/'last-run').read_text().strip());assert run.parent==c.LAB and str(run)==g['run']
   assert c.BASE_ELF in (run/'restored').read_text()
   assert 'Authenticated text smoke passed' in (run/'restore.log').read_text()
   for rel,digest in g['raw_files'].items():
    assert not Path(rel).is_absolute() and '..' not in Path(rel).parts
    assert c.sha(run/rel)==digest,rel
   if gate=='t1-pw2-default-agentops-routing-v2':
    # This completed trace returns1 for task quality; no Python exception occurred.
    assert not (run/'failure.json').exists()
    outcome=c.read(run/'summary.json');saved=g['preserved_failure']
    assert saved['scope']=='task quality turn limit'
    assert outcome['status']==saved['summary_status']=='ROUTING_COMPLETE_TASK_TESTS_FAIL'
    assert outcome['routing_complete'] is True and outcome['all_tasks_passed'] is False
    tasks=c.read(run/'00-N1/agentops/run.json')['results']
    actual=[{'task_id':t['task_id'],'status':t['status'],'first_tests_pass_wall_s':t['first_tests_pass_wall_s']} for t in tasks]
    assert actual==saved['task_outcomes']
    assert [(t['task_id'],t['status']) for t in actual]==[('parser-hold','passed'),('tokenizer-spans','passed'),('runconfig-atomic','turn_limit')]
    assert actual[-1]['first_tests_pass_wall_s'] is None
   elif expected_exit:
    failure=c.read(run/'failure.json')
    assert failure['error']==g['preserved_failure']['error']
    assert g['preserved_failure']['required_trace_text'] in failure['traceback']
    assert g['preserved_failure']['scope']=='observer assertion'
   else:assert g.get('preserved_failure') is None
   gates[gate]=dict(run=str(run),expected_exit=expected_exit,manifest_sha256=g['manifest_sha256'],
    preserved_failure=g.get('preserved_failure'),qualification_role=g['qualification_role'])
  for directory in (c.BASE_RELEASE,c.BASE_RELEASE/'pack'):
   subprocess.run(['sha256sum','-c','SHA256SUMS'],cwd=directory,check=True,stdout=subprocess.DEVNULL,timeout=300)
  original=c.read(base_config);cfg=copy.deepcopy(original)
  prefix='/src/releases/'+name
  native=q['qualified_native_args'];assert native[0]=='--serve'
  cfg['args']=[x.replace(str(c.BASE_RELEASE),prefix) for x in native[1:]]
  cfg.update(exe='/qualified-strata',tokenizer=prefix+'/pack/tokenizer',model_name=c.MODEL,
             env=dict(c.ENV),backend='hip',idle_unload_s=0)
  c.validate_config(cfg,release)
  assert not any(k in cfg for k in ('slot_save_path','slot-save-path','session_restore','restore_session'))
  # Transport defaults, sampling and compatibility aliases stay as selected by the user.
  for key,value in original.items():
   if key not in ('args','tokenizer','model_name','env','backend','exe'):assert cfg[key]==value,key
  text=(c.PROD/'compose.yaml').read_text();assert text.count(base_config.name)==1
  text=text.replace(base_config.name,config.name)
  for asset,target in [('strata','/qualified-strata'),('server.py','/src/serve/server.py'),('frontend.py','/src/serve/frontend.py')]:
   old=str(c.BASE_RELEASE/asset)+':'+target+':ro';assert text.count(old)==1
   text=text.replace(old,str(release/asset)+':'+target+':ro')
  assert '--slot-save-path' not in text and '--restore' not in text
  release.mkdir();shutil.copy2(B/'strata',release/'strata')
  for asset in ('server.py','frontend.py'):shutil.copy2(S/'serve'/asset,release/asset)
  for asset in ('pack','native-view','expert-profile.bin'):
   (release/asset).symlink_to(Path('..')/c.BASE_RELEASE.name/asset,target_is_directory=(c.BASE_RELEASE/asset).is_dir())
  (release/'SOURCE_COMMIT').open('x').write(v.commit+'\n')
  c.put(config,cfg);compose.open('x').write(text);shutil.copymode(c.PROD/'compose.yaml',compose)
  subprocess.run(['docker','compose','--env-file','/home/radneon/llama/.env','--project-directory',str(c.PROD),'-p','strata','-f',str(compose),'config','-q'],cwd=c.PROD,check=True,timeout=30)
  prepared=dict(status='STOCK_T1_RELEASE_PREPARED_NOT_SELECTED',commit=v.commit,tree=b['tree'],elf=c.ELF,base_elf=c.BASE_ELF,
    config=str(config),config_sha256=c.sha(config),candidate_compose=str(compose),candidate_compose_sha256=c.sha(compose),
    model=c.MODEL,aliases=cfg['aliases'],logical_layers=48,owners=4,loop_adapter=False,loop_passes=1,mtp_width=2,
    configured_capacity=393216,working_context_qualified=262144,physical_expert_slots=[4271,4026,4098,3549],
    image=c.IMAGE,build_receipt=str(build_receipt),build_receipt_sha256=v.build_receipt_sha256,
    source_receipt_sha256=b['source_receipt_sha256'],qualification_bundle_sha256=v.proof_sha256,
    server_source_sha256=c.SERVER,frontend_source_sha256=c.FRONTEND,
    host_server_source_sha256=inherited['host_server_source_sha256'],host_frontend_source_sha256=inherited['host_frontend_source_sha256'],
    host_server_unchanged=True,host_frontend_unchanged=True,static_libraries=c.LIBRARIES,
    inherited_assets_from=str(c.BASE_RELEASE),inherited_I15_qualification_sha256=c.BASE_QUAL,
    base_compose_sha256=c.BASE_COMPOSE,base_config_sha256=c.BASE_CONFIG,
    original_UD_weights_HC194_BF16_INT8_KV_native_MTP=True,reserves_mib=[1600,2300],
    T2_conversation_snapshots_imported=False,new_process_and_empty_T1_conversation_cache=True,
    full_393216_test=False,full_expert_residency=False,sustained_256K_decode_claim=False,
    analysis=q['analysis'],production_decision=q['production_decision'],gates=gates,
    selection_unchanged=c.sha(c.PROD/'compose.yaml')==c.BASE_COMPOSE)
  assert prepared['selection_unchanged'];c.put(release/'qualification.json',prepared)
  files=[release/n for n in ('strata','server.py','frontend.py','SOURCE_COMMIT','expert-profile.bin','pack/SHA256SUMS','qualification.json')]+[config,compose]
  (release/'SHA256SUMS').open('x').write(''.join(c.sha(p)+'  '+str(p)+'\n' for p in files))
  c.old_verify(receipt/'after-identity.json')
  assert c.read(receipt/'before-identity.json')==c.read(receipt/'after-identity.json')
  out=dict(status=prepared['status'],release=str(release),qualification_sha256=c.sha(release/'qualification.json'),config_sha256=c.sha(config),candidate_compose_sha256=c.sha(compose),selection_unchanged=True)
  c.put(receipt/'prepared.json',out);print(json.dumps(out,indent=2))
if __name__=='__main__':main()
