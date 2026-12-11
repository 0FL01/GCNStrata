#!/usr/bin/env python3
"""Root transport for reviewed R3 tools; each mutation uses its own pinned admission."""
from pathlib import Path
import argparse,hashlib,json,shlex,subprocess,tarfile
A=Path(__file__).resolve().parent
NAME='t1-known-r3-production-tools-d3d6d78c-v1'
CANON='t1-known-r3-canonical-d3d6d78cf139-v1'
COMMIT='d3d6d78cf139495a93c4ebeeaf8a603375d0d8ae'
R=Path('/home/radneon/strata-rd/ud-loopfast-20261203')
D=R/NAME;O=R/'t1-known-r3-production-root-ops-v1'
SSH=shlex.split("ssh -o BatchMode=yes -o ConnectTimeout=8 -i /home/opencode/.ssh/lain -o 'ProxyCommand=ssh -o BatchMode=yes -i /home/opencode/.ssh/lain -p 1109 -W %h:%p lain@193.181.210.172' -p 2222 radneon@127.0.0.1")
def sha(path):
 with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text())
def run(code,stream=None,timeout=140):
 compile(code,'remote production operation','exec')
 p=subprocess.run(SSH+['python3 -B -c '+shlex.quote(code)],stdin=stream,capture_output=True,text=True,timeout=timeout)
 assert p.returncode==0,p.stderr[-6000:]+p.stdout[-3000:]
 return json.loads(p.stdout)
def put(path,value):Path(path).open('x').write(json.dumps(value,indent=2)+'\n')
ap=argparse.ArgumentParser();ap.add_argument('action',choices=['stage','prepare','promote','status','collect-prepare','collect-promote']);v=ap.parse_args()
p=read(A/(NAME+'-input-receipt.json'))
assert p['commit']==COMMIT and p['sha256']=='39088b0ab77d9f9e81f26794ee85b641b29998a5a45e8a96ff7e86729754f3dc'
assert p['tools_manifest_sha256']=='0cafbbfa7e0ddcc4054ad9aa7dcb0c3a4a1e2599e00338dff90403cac2047324'
assert p['root_proof_sha256']=='ccd65704ef446979a86944fae728dbbb32b1a09b211eb0eba4de54b9ff3903c2'
for n,h in p['files'].items():assert sha(A/NAME/n)==h,n
common='''from pathlib import Path
import hashlib,json,os,subprocess,sys
D=Path(DIR);O=Path(OPS);pins=PINS
def sha(path):
 with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text())
def put(path,value):Path(path).open('x').write(json.dumps(value,indent=2)+'\\n')
'''.replace('DIR',repr(str(D))).replace('OPS',repr(str(O))).replace('PINS',repr(p))
if v.action=='stage':
 blob=Path(p['path']);assert sha(blob)==p['sha256']and blob.stat().st_size==p['bytes']
 code=common+'''
import fcntl,io,tarfile
data=sys.stdin.buffer.read();assert len(data)==pins['bytes']and hashlib.sha256(data).hexdigest()==pins['sha256']
assert not D.exists()and not O.exists()
with Path('/home/radneon/strata-rd/gpu.lock').open('rb')as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 D.mkdir();O.mkdir()
 with tarfile.open(fileobj=io.BytesIO(data),mode='r:gz')as t:
  members=t.getmembers();names=[x.name for x in members]
  assert set(names)==set(pins['files'])and len(names)==len(set(names))
  assert all(x.isfile()and Path(x.name).name==x.name for x in members)
  t.extractall(D,filter='data')
 for n,h in pins['files'].items():assert sha(D/n)==h,n
 sys.path.insert(0,str(D));import selected_r2
 identity=selected_r2.verify(O/'stage-R2-identity.json')
 result=dict(status='R3_PRODUCTION_TOOLS_STAGED_R2_UNCHANGED',tools_directory=str(D),manifest_sha256=pins['tools_manifest_sha256'],R2_identity_sha256=sha(O/'stage-R2-identity.json'),production_STOP_requested=False)
 put(O/'stage.json',result)
print(json.dumps(result))
'''
 with blob.open('rb')as stream:result=run(code,stream)
 put(A/'t1-known-r3-production-stage.json',result)
elif v.action in('prepare','promote'):
 action=v.action
 if action=='prepare':
  C=A/(CANON+'-actual/build');b=read(C/'build-receipt.json');r=read(C/'root-readback.json')
  assert r['status']=='ROOT_ACTUAL_CANONICAL_KNOWN_R3_FULL_TREE_AND_BYTE_PARITY_PASS'
  assert r['commit']==b['commit']==COMMIT and r['build_receipt_sha256']==sha(C/'build-receipt.json')
  assert r['canonical_main_configured_and_built']and r['CPU_only_no_GPU_devices']and r['production_before_after_identical']
  argv=['python3','-B',str(D/'prepare_release_known.py'),'--commit',COMMIT,'--proof',str(D/'root-proof.json'),'--proof-sha256',p['root_proof_sha256'],'--build-receipt',b['build_directory']+'/build-receipt.json','--build-receipt-sha256',sha(C/'build-receipt.json'),'--tools-manifest-sha256',p['tools_manifest_sha256'],'--release-date','20261206']
 else:
  C=A/'t1-known-r3-production-prepare-actual';q=read(C/'operation/prepared.json')
  assert q['status']=='STOCK_T1_KNOWN_R3_RELEASE_PREPARED_NOT_SELECTED'and q['selection_unchanged']and not q['production_mutated']
  assert sha(C/'release/qualification.json')==q['qualification_sha256']
  qual=read(C/'release/qualification.json');assert qual['commit']==COMMIT and qual['KNOWN_production_opt_in']=={'STRATA_KNOWN_PP4':'1'}
  assert qual['root_qualification_bundle_sha256']==p['root_proof_sha256']and qual['runtime_sources_unchanged_from_R2']
  argv=['python3','-B',str(D/'promote_known.py'),'--release',q['release'],'--qualification-sha256',q['qualification_sha256'],'--out',str(R/'deploy-stock-t1-known-d3d6d78c-v1'),'--tools-manifest-sha256',p['tools_manifest_sha256']]
 code=common+'''
action=ACTION;argv=ARGV
for n,h in pins['files'].items():assert sha(D/n)==h,n
assert O.is_dir()and not(O/(action+'.pid')).exists()and not(O/(action+'.log')).exists()and not(O/(action+'.exit')).exists()
put(O/(action+'-command.json'),dict(argv=argv,tools_manifest_sha256=pins['tools_manifest_sha256']))
runner="from pathlib import Path;import subprocess,sys;O=Path("+repr(str(O))+");rc=subprocess.call("+repr(argv)+",cwd="+repr(str(D))+");(O/"+repr(action+'.exit')+").write_text(str(rc)+chr(10));sys.exit(rc)"
compile(runner,'detached reviewed production command','exec')
with(O/(action+'.log')).open('xb')as log:
 child=subprocess.Popen(['python3','-B','-c',runner],cwd=D,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
(O/(action+'.pid')).open('x').write(str(child.pid)+'\\n')
print(json.dumps(dict(status='REVIEWED_R3_PRODUCTION_OPERATION_LAUNCHED',action=action,pid=child.pid,command=argv)))
'''.replace('ACTION',repr(action)).replace('ARGV',repr(argv))
 result=run(code);put(A/('t1-known-r3-production-'+action+'-launch.json'),result)
elif v.action=='status':
 result=run(common+'''
result={}
for action in('prepare','promote'):
 result[action]=dict(pid=(O/(action+'.pid')).read_text().strip()if(O/(action+'.pid')).exists()else None,exit=(O/(action+'.exit')).read_text().strip()if(O/(action+'.exit')).exists()else None,log_tail='\\n'.join((O/(action+'.log')).read_text(errors='replace').splitlines()[-12:])if(O/(action+'.log')).exists()else None)
print(json.dumps(result))
''')
else:
 action=v.action.removeprefix('collect-');local=A/('t1-known-r3-production-'+action+'-actual');archive=A/('t1-known-r3-production-'+action+'-receipts.tar.gz')
 assert not local.exists()and not archive.exists()
 code=common+'''
import tarfile
action=ACTION;assert(O/(action+'.exit')).is_file()
root=D.parent;op=root/(('prepare'if action=='prepare'else'deploy')+'-stock-t1-known-d3d6d78c-v1')
release=Path('/home/radneon/strata/releases/gfx906-ud31-stock-t1-known-r3-d3d6d78c-20261206')
archive=root/('t1-known-r3-production-'+action+'-receipts.tar.gz');assert not archive.exists()
files={}
for f in op.iterdir():
 if f.is_file()and not f.is_symlink():files['operation/'+f.name]=f
for n in('qualification.json','root-qualification.json','SOURCE_COMMIT','SHA256SUMS'):
 if(release/n).is_file():files['release/'+n]=release/n
for n in(action+'.log',action+'.exit',action+'-command.json','stage.json','stage-R2-identity.json'):files['launcher/'+n]=O/n
files['release/config.json']=Path('/home/radneon/strata/configs/qwen38-ud31-stock-t1-known-d3d6d78c-20261206.json')
files['release/candidate-compose.yaml']=root/'qualified-compose-stock-t1-known-d3d6d78c.yaml'
files['tools/production-tools-manifest.json']=D/'production-tools-manifest.json'
assert all(x.is_file()and x.stat().st_size<8000000 for x in files.values())
index={n:dict(sha256=sha(f),bytes=f.stat().st_size)for n,f in files.items()}
with tarfile.open(archive,'x:gz')as t:
 for n,f in sorted(files.items()):t.add(f,arcname=n,recursive=False)
result=dict(status='R3_PRODUCTION_OPERATION_RECEIPTS_COLLECTED',action=action,operation_exit=(O/(action+'.exit')).read_text().strip(),archive=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,files=index)
print(json.dumps(result))
'''.replace('ACTION',repr(action))
 result=run(code)
 with archive.open('xb')as out:r=subprocess.run(SSH+['cat '+shlex.quote(result['archive'])],stdout=out,stderr=subprocess.PIPE,timeout=120)
 assert r.returncode==0 and sha(archive)==result['sha256']and archive.stat().st_size==result['bytes']
 local.mkdir()
 with tarfile.open(archive)as t:
  members=t.getmembers();assert set(x.name for x in members)==set(result['files'])
  for x in members:assert x.isfile()and not Path(x.name).is_absolute()and '..'not in Path(x.name).parts
  t.extractall(local,filter='data')
 for n,z in result['files'].items():assert sha(local/n)==z['sha256']and(local/n).stat().st_size==z['bytes'],n
 put(A/('t1-known-r3-production-'+action+'-archive-receipt.json'),result)
print(json.dumps(result,indent=2))
