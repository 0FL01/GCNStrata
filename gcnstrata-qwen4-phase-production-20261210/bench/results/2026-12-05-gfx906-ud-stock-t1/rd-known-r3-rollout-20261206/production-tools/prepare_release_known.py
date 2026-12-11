#!/usr/bin/env python3
"""Prepare immutable KNOWN R3 release under selected R2 lock; no stop or selection."""
from pathlib import Path
import argparse,copy,fcntl,json,os,re,shutil,subprocess,sys
import production_common as c,known_policy as kp,selected_r2 as r2
D=Path(__file__).resolve().parent
def main():
 ap=argparse.ArgumentParser(description=__doc__)
 for k in('commit','proof','proof-sha256','build-receipt','build-receipt-sha256','tools-manifest-sha256','release-date'):
  ap.add_argument('--'+k,required=True)
 v=ap.parse_args();assert not sys.flags.optimize and os.uname().nodename.split('.')[0]=='amude'
 assert re.fullmatch('[0-9a-f]{40}',v.commit)and re.fullmatch('[0-9]{8}',v.release_date)
 assert v.commit!=r2.COMMIT
 c.verify_tools(D,v.tools_manifest_sha256,v.commit,v.proof_sha256)
 proof=Path(v.proof);bp=Path(v.build_receipt)
 for p in(proof,bp):assert p.is_absolute()and p.is_file()and not p.is_symlink()
 assert c.sha(proof)==v.proof_sha256==kp.PROOF_SHA and c.sha(bp)==v.build_receipt_sha256
 q=kp.validate_proof(proof);b=c.read(bp);B=bp.parent;S=Path(b['source_directory'])
 assert B.parent==c.LAB and S.parent==c.ROOT
 assert b['status']=='CANONICAL_T1_KNOWN_R3_CPU_BUILD_BYTE_PARITY_PASS'
 assert b['commit']==v.commit and b['ELF']==c.ELF and b['root_proof_sha256']==kp.PROOF_SHA
 assert b['image']==c.IMAGE and b['configure_sha256']=='8d80dc9917a8e2e1cfce12d4d723b76b5fb86d6ce67c8212c4c24b4120e76079'
 assert b['complete_static_libraries']==kp.ALL_LIBRARIES and b['N4_kernel_object_sha256']==kp.N4_SHA
 assert not b['GPU_devices_passed']and not b['production_promoted']and not b['production_mutated']
 assert (B/'build.exit').read_text().strip()=='0'
 assert c.sha(B/'root-proof.json')==kp.PROOF_SHA and c.sha(B/'source-receipt.json')==b['source_receipt_sha256']
 assert c.sha(B/'source-tree-parity.json')==b['source_tree_sha256']
 sr=c.read(B/'source-receipt.json');assert sr['commit']==v.commit and sr['image']==c.IMAGE
 assert {p.name for p in B.glob('libstrata_*.a')}==set(kp.ALL_LIBRARIES)
 for n,h in {'strata':c.ELF,**kp.ALL_LIBRARIES,kp.N4_OBJECT:kp.N4_SHA}.items():assert c.sha(B/n)==h,n
 for n,h in kp.RUNTIME_SOURCES.items():assert c.sha(S/n)==h,n
 assert c.sha(S/'serve/server.py')==c.SERVER and c.sha(S/'serve/frontend.py')==c.FRONTEND
 name='gfx906-ud31-stock-t1-known-r3-'+v.commit[:8]+'-'+v.release_date
 release=c.PROD/'releases'/name;config=c.PROD/'configs'/('qwen38-ud31-stock-t1-known-'+v.commit[:8]+'-'+v.release_date+'.json')
 compose=c.ROOT/('qualified-compose-stock-t1-known-'+v.commit[:8]+'.yaml')
 receipt=c.ROOT/('prepare-stock-t1-known-'+v.commit[:8]+'-v1')
 for p in(release,config,compose,receipt):assert not p.exists()and not p.is_symlink(),str(p)
 assert Path('/proc/sys/vm/compact_unevictable_allowed').read_text().strip()=='0'
 with Path('/home/radneon/strata-rd/gpu.lock').open('rb')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);receipt.mkdir()
  before=r2.verify(receipt/'before-identity.json')
  original=c.read(r2.CONFIG);assert original['env']==kp.R2_ENV
  inherited=c.read(r2.RELEASE/'qualification.json')
  for key in('server','frontend'):assert c.sha(c.PROD/'serve'/(key+'.py'))==inherited['host_'+key+'_source_sha256']
  for directory in(r2.RELEASE,r2.RELEASE/'pack'):
   subprocess.run(['sha256sum','-c','SHA256SUMS'],cwd=directory,check=True,stdout=subprocess.DEVNULL,timeout=300)
  cfg=copy.deepcopy(original);oldprefix='/src/releases/'+r2.RELEASE.name;prefix='/src/releases/'+name
  cfg['args']=[x.replace(oldprefix,prefix)for x in original['args']]
  cfg['tokenizer']=original['tokenizer'].replace(oldprefix,prefix);cfg['env']=dict(kp.ENV)
  c.validate_config(cfg,release)
  assert not any(k in cfg for k in('slot_save_path','slot-save-path','session_restore','restore_session'))
  for key,value in original.items():
   if key not in('args','tokenizer','env'):assert cfg[key]==value,key
  assert {k:v for k,v in cfg['env'].items()if original['env'].get(k)!=v}==kp.KNOWN_ENV_DELTA
  assert set(cfg['env'])==set(original['env'])
  text=(c.PROD/'compose.yaml').read_text();assert text.count(r2.CONFIG.name)==1;text=text.replace(r2.CONFIG.name,config.name)
  for asset,target in [('strata','/qualified-strata'),('server.py','/src/serve/server.py'),('frontend.py','/src/serve/frontend.py')]:
   old=str(r2.RELEASE/asset)+':'+target+':ro';assert text.count(old)==1
   text=text.replace(old,str(release/asset)+':'+target+':ro')
  assert '--slot-save-path'not in text and '--restore'not in text
  release.mkdir();shutil.copy2(B/'strata',release/'strata')
  for asset in('server.py','frontend.py'):shutil.copy2(S/'serve'/asset,release/asset)
  for asset in('pack','native-view','expert-profile.bin'):
   (release/asset).symlink_to(Path('..')/r2.RELEASE.name/asset,target_is_directory=(r2.RELEASE/asset).is_dir())
  (release/'SOURCE_COMMIT').open('x').write(v.commit+'\n')
  shutil.copy2(proof,release/'root-qualification.json')
  c.put(config,cfg);compose.open('x').write(text);shutil.copymode(c.PROD/'compose.yaml',compose)
  subprocess.run(['docker','compose','--env-file','/home/radneon/llama/.env','--project-directory',str(c.PROD),'-p','strata','-f',str(compose),'config','-q'],cwd=c.PROD,check=True,timeout=30)
  prepared=dict(status='STOCK_T1_KNOWN_R3_RELEASE_PREPARED_NOT_SELECTED',commit=v.commit,tree=b['tree'],elf=c.ELF,
   base_elf=r2.ELF,base_commit=r2.COMMIT,config=str(config),config_sha256=c.sha(config),
   candidate_compose=str(compose),candidate_compose_sha256=c.sha(compose),model=c.MODEL,aliases=cfg['aliases'],
   logical_layers=48,owners=4,loop_adapter=False,loop_passes=1,mtp_width=2,configured_capacity=393216,
   working_context_qualified=262144,physical_expert_slots=[4271,4026,4098,3549],image=c.IMAGE,
   build_receipt=str(bp),build_receipt_sha256=v.build_receipt_sha256,source_receipt_sha256=b['source_receipt_sha256'],
   source_manifest_sha256=b['source_manifest_sha256'],qualification_bundle_sha256=kp.PROOF_SHA,
   root_qualification_bundle_sha256=kp.PROOF_SHA,runtime_sources=dict(kp.RUNTIME_SOURCES),runtime_sources_unchanged_from_R2=True,
   server_source_sha256=c.SERVER,frontend_source_sha256=c.FRONTEND,
   host_server_source_sha256=inherited['host_server_source_sha256'],host_frontend_source_sha256=inherited['host_frontend_source_sha256'],
   host_server_unchanged=True,host_frontend_unchanged=True,static_libraries=c.LIBRARIES,
   all_static_libraries=kp.ALL_LIBRARIES,N4_kernel_object_sha256=kp.N4_SHA,
   inherited_assets_from=str(r2.RELEASE),inherited_R2_qualification_sha256=r2.QUAL_SHA,
   selected_R2_deployed_sha256=r2.DEPLOYED_SHA,base_compose_sha256=r2.COMPOSE_SHA,base_config_sha256=r2.CONFIG_SHA,
   original_UD_weights_HC194_BF16_INT8_KV_native_MTP=True,reserves_mib=[1600,2300],
   HC_default_OFF=True,HC_production_opt_in=dict(kp.HC_ENV_DELTA),
   KNOWN_default_OFF=True,KNOWN_production_opt_in=dict(kp.KNOWN_ENV_DELTA),KNOWN_admission_rows=[7,64],
   T2_conversation_snapshots_imported=False,new_process_and_empty_T1_conversation_cache=True,
   full_393216_test=False,full_expert_residency=False,
   analysis=dict(speed=q['speed'],AgentOps=q['AgentOps'],semantic=q['semantic'],limitations=q['limitations']),
   gates=q['gates'],production_decision=q['production_decision'],selection_unchanged=c.sha(c.PROD/'compose.yaml')==r2.COMPOSE_SHA)
  assert prepared['selection_unchanged'];c.put(release/'qualification.json',prepared)
  files=[release/n for n in('strata','server.py','frontend.py','SOURCE_COMMIT','expert-profile.bin','pack/SHA256SUMS','root-qualification.json','qualification.json')]+[config,compose]
  (release/'SHA256SUMS').open('x').write(''.join(c.sha(p)+'  '+str(p)+'\n'for p in files))
  after=r2.verify(receipt/'after-identity.json');assert before==after
  result=dict(status=prepared['status'],release=str(release),qualification_sha256=c.sha(release/'qualification.json'),
   config_sha256=c.sha(config),candidate_compose_sha256=c.sha(compose),selection_unchanged=True,
   rollback_selected_T1R2=True,production_mutated=False,
   before_identity_sha256=c.sha(receipt/'before-identity.json'),after_identity_sha256=c.sha(receipt/'after-identity.json'))
  c.put(receipt/'prepared.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
