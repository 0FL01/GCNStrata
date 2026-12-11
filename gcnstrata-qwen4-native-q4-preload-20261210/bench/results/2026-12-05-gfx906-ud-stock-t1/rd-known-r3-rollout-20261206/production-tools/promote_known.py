#!/usr/bin/env python3
"""Qualified KNOWN R3 cutover, exclusive lease, idle STOP/drain and R2 recovery."""
from pathlib import Path
import argparse,fcntl,json,os,shutil,signal,subprocess,sys,tempfile,time,traceback
import production_common as c,known_policy as kp
D=Path(__file__).resolve().parent
def interrupt(n,_frame):raise SystemExit(128+n)
def wait_empty():
 deadline=time.monotonic()+30
 while list(Path('/sys/class/kfd/kfd/proc').iterdir()):
  if time.monotonic()>=deadline:raise RuntimeError('GPU holder remains after STOP/drain')
  time.sleep(1)
def main():
 ap=argparse.ArgumentParser(description=__doc__)
 for k in('release','qualification-sha256','out','tools-manifest-sha256'):ap.add_argument('--'+k,required=True)
 v=ap.parse_args();assert not sys.flags.optimize and os.uname().nodename.split('.')[0]=='amude'
 release=Path(v.release);out=Path(v.out)
 assert release.parent==c.PROD/'releases'and out.parent==c.ROOT and not out.exists()
 assert c.sha(release/'qualification.json')==v.qualification_sha256
 q=c.read(release/'qualification.json');candidate=Path(q['candidate_compose'])
 assert q['status']=='STOCK_T1_KNOWN_R3_RELEASE_PREPARED_NOT_SELECTED'and q['elf']==c.ELF
 c.verify_tools(D,v.tools_manifest_sha256,q['commit'],q['qualification_bundle_sha256'])
 kp.validate_proof(release/'root-qualification.json')
 assert q['base_elf']==c.BASE_ELF and q['base_compose_sha256']==c.BASE_COMPOSE
 assert q['inherited_R2_qualification_sha256']==c.BASE_QUAL
 assert q['logical_layers']==48 and q['owners']==4 and q['loop_adapter']is False
 assert q['KNOWN_production_opt_in']=={'STRATA_KNOWN_PP4':'1'}and q['KNOWN_admission_rows']==[7,64]
 assert not q['T2_conversation_snapshots_imported']and q['new_process_and_empty_T1_conversation_cache']
 assert c.sha(candidate)==q['candidate_compose_sha256']and c.sha(Path(q['config']))==q['config_sha256']
 c.validate_config(c.read(Path(q['config'])),release)
 assert Path('/proc/sys/vm/compact_unevictable_allowed').read_text().strip()=='0'
 signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
 lock=Path('/home/radneon/strata-rd/gpu.lock').open('rb');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 out.mkdir();phase='preflight';rc=1;temp=None;backup=None
 def command(argv,name,timeout=180):
  with(out/name).open('x')as log:subprocess.run(argv,cwd=c.PROD,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=timeout)
 def select(path):
  nonlocal temp
  fd,name=tempfile.mkstemp(prefix='compose.stock-t1-known.',dir=c.PROD);os.close(fd);temp=Path(name)
  shutil.copy2(path,temp);os.replace(temp,c.PROD/'compose.yaml');temp=None
 def verify_new(label):
  command(['python3','-B',str(D/'verify_selected_known.py'),'--release',str(release),
   '--compose-sha256',q['candidate_compose_sha256'],'--qualification-sha256',v.qualification_sha256,
   '--config-sha256',q['config_sha256'],'--out',str(out/(label+'.json'))],label+'.log',120)
 def stop_candidate_without_interrupting_requests():
  # The pinned operator refuses an active/queued request. No docker force-stop fallback.
  deadline=time.monotonic()+900;attempt=0
  while True:
   attempt+=1
   try:command(['./stratactl','stop'],f'rollback-stop-{attempt:03}.log',200);return
   except subprocess.CalledProcessError:
    if time.monotonic()>=deadline:raise RuntimeError('R2 recovery deferred: candidate did not admit idle STOP; selection retained')
    time.sleep(5)
 try:
  assert subprocess.check_output(['docker','ps','--format','{{.Names}}'],text=True,timeout=15).strip()=='strata-api'
  before=c.verify_previous(out/'before-identity.json')
  for directory in(release,release/'pack'):
   subprocess.run(['sha256sum','-c','SHA256SUMS'],cwd=directory,check=True,stdout=subprocess.DEVNULL,timeout=300)
  command(['docker','compose','--env-file','/home/radneon/llama/.env','--project-directory',str(c.PROD),'-p','strata','-f',str(candidate),'config','-q'],'compose-check.log',30)
  command(['./stratactl','status'],'before-status.log',60);status=(out/'before-status.log').read_text()
  assert 'Running engine SHA256: '+c.BASE_ELF in status and 'health: healthy'in status and 'in flight/queued: 0'in status
  backup=c.PROD/('compose.yaml.before-stock-t1-known-'+q['commit'][:8]+'-'+out.name)
  assert not backup.exists();shutil.copy2(c.PROD/'compose.yaml',backup);assert c.sha(backup)==c.BASE_COMPOSE
  c.put(out/'rollback.json',dict(compose=str(backup),compose_sha256=c.BASE_COMPOSE,release=str(c.BASE_RELEASE),ELF=c.BASE_ELF))
  phase='stopping';command(['./stratactl','stop'],'stop.log',200)
  phase='stopped';wait_empty();select(candidate);phase='selected'
  command(['docker','compose','--env-file','/home/radneon/llama/.env','config','-q'],'selected-compose-check.log',30)
  command(['./stratactl','start'],'start.log',1000)
  assert 'Authenticated text smoke passed'in(out/'start.log').read_text()
  verify_new('selected-before-smoke')
  with(out/'http-smoke.json').open('x')as log:
   subprocess.run(['docker','exec','-i','strata-api','python3','-E','-','/src/configs/'+Path(q['config']).name,c.MODEL],
    input=(D/'http_smoke_known.py').read_text(),text=True,stdout=log,stderr=subprocess.PIPE,check=True,timeout=420)
  assert c.read(out/'http-smoke.json')['status']=='SELECTED_T1_AUTHENTICATED_HTTP_SMOKE_PASS'
  verify_new('selected-after-smoke')
  assert c.read(out/'selected-before-smoke.json')==c.read(out/'selected-after-smoke.json')
  command(['./stratactl','status'],'selected-status.log',60)
  c.put(out/'deployed.json',dict(status='QUALIFIED_STOCK_T1_KNOWN_R3_SELECTED',commit=q['commit'],release=str(release),actual_ELF=c.ELF,
   qualification_sha256=v.qualification_sha256,config_sha256=q['config_sha256'],compose_sha256=q['candidate_compose_sha256'],
   root_qualification_bundle_sha256=kp.PROOF_SHA,production_tools_manifest_sha256=v.tools_manifest_sha256,
   identity_before_smoke_sha256=c.sha(out/'selected-before-smoke.json'),identity_after_smoke_sha256=c.sha(out/'selected-after-smoke.json'),
   authenticated_http_smoke_sha256=c.sha(out/'http-smoke.json'),rollback=c.read(out/'rollback.json'),
   policy_delta=kp.KNOWN_ENV_DELTA,admission_rows=[7,64],clocks_voltage_system_settings_reserves_changed=False,T2_snapshots_imported=False))
  phase='verified';rc=0
 except BaseException as exc:
  traceback.print_exc();rc=exc.code if isinstance(exc,SystemExit)and isinstance(exc.code,int)else 1
  c.put(out/'failure.json',dict(error=repr(exc),traceback=traceback.format_exc(),phase=phase))
 finally:
  if phase not in('preflight','verified'):
   try:
    preserved=False
    if phase=='stopping':
     # A newly arriving user request may cause STOP refusal. Preserve that live R2.
     names=subprocess.check_output(['docker','ps','--format','{{.Names}}'],text=True,timeout=20).splitlines()
     if names==['strata-api']:
      assert c.sha(c.PROD/'compose.yaml')==c.BASE_COMPOSE
      info=json.loads(subprocess.check_output(['docker','inspect','strata-api'],text=True,timeout=20))[0]
      assert info['Id']==before['container_id']and info['State']['Running']
      owners=list(Path('/sys/class/kfd/kfd/proc').iterdir());assert len(owners)==1
      assert subprocess.check_output(['sudo','-n','sha256sum','/proc/'+owners[0].name+'/exe'],text=True,timeout=15).split()[0]==c.BASE_ELF
      preserved=True
      c.put(out/'R2-stop-refusal-preserved.json',dict(selected_R2_unchanged=True,active_requests_not_interrupted=True,compose_sha256=c.BASE_COMPOSE))
    if not preserved:
     if phase=='selected':stop_candidate_without_interrupting_requests()
     wait_empty();assert backup is not None and c.sha(backup)==c.BASE_COMPOSE;select(backup)
     command(['./stratactl','start'],'restore.log',1000)
     assert 'Authenticated text smoke passed'in(out/'restore.log').read_text()
     c.verify_previous(out/'restored-identity.json')
    c.put(out/'recovered.json',dict(status='QUALIFIED_STOCK_T1_R2_PRESERVED_OR_RESTORED',ELF=c.BASE_ELF,selection_sha256=c.sha(c.PROD/'compose.yaml'),STOP_refusal_preserved=preserved))
   except BaseException:
    traceback.print_exc();rc=5
    # Never overwrite selection while a live request prevented safe candidate STOP.
    c.put(out/'recovery-failure.json',dict(traceback=traceback.format_exc(),selected_compose_sha256=c.sha(c.PROD/'compose.yaml'),force_stop_attempted=False))
  if temp is not None and temp.exists():temp.unlink()
  (out/'deploy.exit').write_text(str(rc)+'\n');lock.close()
 print(json.dumps(dict(deploy_exit=rc,phase=phase,receipt=str(out))))
 return rc
if __name__=='__main__':raise SystemExit(main())
