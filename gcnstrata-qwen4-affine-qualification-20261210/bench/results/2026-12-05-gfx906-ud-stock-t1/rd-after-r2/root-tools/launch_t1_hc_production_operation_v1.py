#!/usr/bin/env python3
"""Root-only explicit prepare/promote launcher. Detached operation owns its lock and R1 rollback."""
from pathlib import Path
import argparse,json,sys
import t1_hc_operation_helpers_v1 as h
REMOTE='''from pathlib import Path
import hashlib,json,os,subprocess
s=SETTINGS
assert os.uname().nodename.split('.')[0]=='amude'
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha('/home/radneon/strata/stratactl')==s['operator_sha256']
t=Path(s['tools']);assert sha(t/'production-tools-manifest.json')==s['manifest_sha256']
m=json.loads((t/'production-tools-manifest.json').read_text())
assert m['schema']=='stock-t1-hc-v5-production-tools-v1'and m['commit']==s['commit']and m['root_qualification_sha256']==s['root_proof_sha256']
assert m['selected_R1_deployed_sha256']==s['selected_R1_deployed_sha256']and m['files']==s['tool_files']
for n,digest in m['files'].items():
 assert '/'not in n and(t/n).is_file()and not(t/n).is_symlink()and sha(t/n)==digest,n
for name,digest in s['pins'].items():
 p=Path(name);assert p.is_absolute()and p.is_file()and not p.is_symlink()and sha(p)==digest,name
L=Path(s['launch']);assert L.parent==Path('/home/radneon/strata-rd/ud-loopfast-20261203')and not L.exists()and not L.is_symlink()
L.mkdir();(L/'operation.json').open('x').write(json.dumps(s,indent=2)+chr(10));(L/'command.json').open('x').write(json.dumps(s['argv'],indent=2)+chr(10))
wrapper="from pathlib import Path;import json,subprocess,sys;d=Path(sys.argv[1]);r=subprocess.run(json.loads((d/'command.json').read_text()));(d/'job.exit').write_text(str(r.returncode)+chr(10));raise SystemExit(r.returncode)"
compile(wrapper,'HC-operation-wrapper','exec');env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1');env.pop('PYTHONOPTIMIZE',None)
with(L/'job.log').open('xb')as log:p=subprocess.Popen(['python3','-B','-c',wrapper,str(L)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=env)
(L/'job.pid').open('x').write(str(p.pid)+chr(10))
print(json.dumps(dict(status='PINNED_T1_HC_OPERATION_LAUNCHED',action=s['action'],pid=p.pid,launch_directory=str(L),
 commit=s['commit'],production_tools_manifest_sha256=s['manifest_sha256'],immediate_rollback='selected_T1R1_404b')))
'''
def settings(action,c,build,build_digest,prepared=None):
 assert action in('prepare','promote')and build['status']=='CANONICAL_T1_HC_V5_CPU_BUILD_BYTE_PARITY_PASS'
 assert build['commit']==h.COMMIT and build['ELF']==h.ELF and build['build_directory']==str(h.BUILD)
 assert len(build_digest)==64 and all(x in '0123456789abcdef'for x in build_digest)
 proof=str(h.BUILD_LAUNCH/'root-qualification.json');build_remote=str(h.BUILD/'build-receipt.json')
 pins={proof:h.PROOF_SHA,build_remote:build_digest,
  str(h.PROD/'compose.yaml'):h.R1['compose_sha256'],h.R1['config']:h.R1['config_sha256'],
  str(Path(h.R1['release'])/'qualification.json'):h.R1['qualification_sha256'],
  str(h.R/'deploy-stock-t1-9b506394-v1/deployed.json'):h.R1['deployed_sha256']}
 if action=='prepare':
  assert prepared is None
  argv=['python3','-B',str(h.PROD_TOOLS/'prepare_release_hc.py'),'--commit',h.COMMIT,
   '--proof',proof,'--proof-sha256',h.PROOF_SHA,'--build-receipt',build_remote,'--build-receipt-sha256',build_digest,
   '--tools-manifest-sha256',h.PROD_TOOLS_SHA,'--release-date',h.RELEASE_DATE]
 else:
  q,p=prepared
  assert q['status']==p['status']=='STOCK_T1_HC_RELEASE_PREPARED_NOT_SELECTED'and q['commit']==h.COMMIT
  assert p['release']==str(h.RELEASE)and q['config']==str(h.CONFIG)and q['candidate_compose']==str(h.COMPOSE)
  pins[str(h.RELEASE/'qualification.json')]=p['qualification_sha256'];pins[str(h.CONFIG)]=p['config_sha256'];pins[str(h.COMPOSE)]=p['candidate_compose_sha256']
  argv=['python3','-B',str(h.PROD_TOOLS/'promote_hc.py'),'--release',str(h.RELEASE),
   '--qualification-sha256',p['qualification_sha256'],'--out',str(h.DEPLOY),'--tools-manifest-sha256',h.PROD_TOOLS_SHA]
 launch=h.R/('t1-stock-t1-hc-'+action+'-982eaa89-launch-v1')
 return dict(action=action,argv=argv,pins=pins,tools=str(h.PROD_TOOLS),manifest_sha256=h.PROD_TOOLS_SHA,
  tool_files=c['tool_manifests']['production-tools-manifest.json']['files'],launch=str(launch),commit=h.COMMIT,
  root_proof_sha256=h.PROOF_SHA,selected_R1_deployed_sha256=h.R1['deployed_sha256'],operator_sha256=h.OPERATOR_SHA,
  release_date=h.RELEASE_DATE,selected_before_operation_ELF=h.R1['ELF'],target_ELF=h.ELF,
  immediate_rollback_ELF=h.R1['ELF'],I15_is_build_donor_only=True)
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=('prepare','promote'));v=ap.parse_args()
 assert not sys.flags.optimize
 receipt_path=h.D/('operation-'+v.action+'-launch.json');assert not receipt_path.exists()
 c=h.context();b,readback,_=h.collected_build(c);build_digest=h.sha(h.C/'actual-build-v1/build-receipt.json');prepared=None
 if v.action=='promote':
  r=h.read(h.D/'actual-release-readback.json');assert r['status']=='ROOT_T1_HC_V5_IMMUTABLE_RELEASE_READBACK_PASS_NOT_SELECTED'
  data={n:(h.D/'actual-release'/n).read_bytes()for n in r['files']}
  for name,pin in r['files'].items():assert len(data[name])==pin['bytes']and h.hashlib.sha256(data[name]).hexdigest()==pin['sha256']
  q,cfg,p=h.validate_release(c,r['readback'],data,b);prepared=(q,p)
 s=settings(v.action,c,b,build_digest,prepared);reply=h.run_remote(REMOTE.replace('SETTINGS',repr(s)),40)
 assert reply['status']=='PINNED_T1_HC_OPERATION_LAUNCHED'and reply['action']==v.action and reply['launch_directory']==s['launch']
 assert reply['commit']==h.COMMIT and reply['production_tools_manifest_sha256']==h.PROD_TOOLS_SHA and type(reply['pid'])is int and reply['pid']>1
 reply.update(launcher_sha256=h.sha(__file__),common_helper_sha256=h.sha(h.__file__),build_readback_sha256=h.sha(h.C/'actual-build-readback-v1.json'),
  requested_action=v.action,launch_is_not_completion=True,root_explicit_operation=True)
 h.put_new(receipt_path,reply);print(json.dumps(reply))
if __name__=='__main__':main()
