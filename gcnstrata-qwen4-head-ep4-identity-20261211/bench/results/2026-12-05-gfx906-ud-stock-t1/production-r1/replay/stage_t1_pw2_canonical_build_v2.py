#!/usr/bin/env python3
"""Stage reviewed v2 build observer; reuse unchanged pinned source archive and proof."""
from pathlib import Path
import hashlib,json,shlex,subprocess
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203');D=A/'t1-pw2-release-preparation-v1/canonical-9b506394674a'
i=json.loads((D/'source-inputs-v2.json').read_text());assert i['status']=='CANONICAL_T1_V4_BUILD_V2_TOOLS_PREPARED_NOT_LAUNCHED'
blob=Path(i['tools_archive']).read_bytes();assert hashlib.sha256(blob).hexdigest()==i['tools_archive_sha256']
assert i['build_tools_manifest_sha256']=='de91d3932b378ad19b4d082b0a0cc9bff84ccd2853afc044d51627ac27915eed'
code='''from pathlib import Path
import fcntl,hashlib,io,json,os,subprocess,sys,tarfile
i=INPUTS
assert os.uname().nodename.split('.')[0]=='amude'
R=Path('/home/radneon/strata-rd/ud-loopfast-20261203');old=R/'t1-canonical-v4-9b506394674a-launch-v1'
launch=R/'t1-canonical-v4-9b506394674a-launch-v2';tools=Path(i['remote_tools_directory'])
assert tools==R/'t1-canonical-v4-9b506394674a-tools-v2'
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert(old/'job.exit').read_text().strip()=='1'
assert sha(Path(i['remote_source_archive']))==i['source_archive_sha256']
proof=old/'root-qualification.json';proof_sha='1ea0ea73abec0517a86e0f2bb6bc7f9496594cbbe8d21a083789ccb3f9aa46e2';assert sha(proof)==proof_sha
blob=sys.stdin.buffer.read();assert len(blob)==i['tools_archive_bytes']and hashlib.sha256(blob).hexdigest()==i['tools_archive_sha256']
data={}
with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz')as t:
 for m in t:
  assert m.isfile()and '/'not in m.name and m.name not in ('.','..')and m.name not in data and m.size<1000000
  data[m.name]=t.extractfile(m).read()
assert hashlib.sha256(data['build-tools-manifest.json']).hexdigest()==i['build_tools_manifest_sha256']
manifest=json.loads(data['build-tools-manifest.json']);assert set(data)==set(manifest['files'])|{'build-tools-manifest.json'}
assert manifest['commit']==i['commit']and manifest['source_manifest_sha256']==i['source_manifest_sha256']
for n,h in manifest['files'].items():
 assert hashlib.sha256(data[n]).hexdigest()==h,n
 if n.endswith('.py'):compile(data[n],n,'exec')
assert hashlib.sha256(data['build_main_t1_v4_delta.py']).hexdigest()=='0607269240ff204b03bbeb8a1b9297cf874acbccf7dab6c6c86d1faabece9e0f'
lock=Path('/home/radneon/strata-rd/gpu.lock').open('rb');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert not any(p.exists()or p.is_symlink()for p in (launch,tools))
launch.mkdir();tools.mkdir()
for n,b in data.items():(tools/n).open('xb').write(b)
(launch/'root-qualification.json').write_bytes(proof.read_bytes())
(launch/'staging.json').write_text(json.dumps(i,indent=2)+chr(10))
argv=i['cpu_build_argv_prefix_for_root_review']+['--root-proof',str(launch/'root-qualification.json'),'--root-proof-sha256',proof_sha]
assert argv[:3]==['python3','-B',str(tools/'build_main_t1_v4_delta.py')]and argv[argv.index('--attempt')+1]=='v2'
(launch/'build-command.json').write_text(json.dumps(argv,indent=2)+chr(10))
wrapper="from pathlib import Path;import json,subprocess,sys;d=Path(sys.argv[1]);r=subprocess.run(json.loads((d/'build-command.json').read_text()));(d/'job.exit').write_text(str(r.returncode)+chr(10));raise SystemExit(r.returncode)"
compile(wrapper,'build-wrapper','exec');lock.close()
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1');env.pop('PYTHONOPTIMIZE',None)
with(launch/'job.log').open('xb')as log:p=subprocess.Popen(['python3','-B','-c',wrapper,str(launch)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=env)
(launch/'job.pid').write_text(str(p.pid)+chr(10))
print(json.dumps(dict(status='CANONICAL_T1_V4_CPU_BUILD_V2_LAUNCHED',pid=p.pid,launch_directory=str(launch),tools_directory=str(tools),production_selection_changed=False)))
'''.replace('INPUTS',repr(i));compile(code,'remote-v2-stager','exec')
ssh=shlex.split("ssh -o BatchMode=yes -o ConnectTimeout=8 -i ~/.ssh/lain -o 'ProxyCommand=ssh -o BatchMode=yes -i ~/.ssh/lain -p 1109 -W %h:%p lain@193.181.210.172' -p 2222 radneon@127.0.0.1")
r=subprocess.run(ssh+['python3 -B -c '+shlex.quote(code)],input=blob,capture_output=True,timeout=60)
assert r.returncode==0,r.stderr.decode(errors='replace')[-2500:]
receipt=json.loads(r.stdout);(D/'remote-build-launch-v2.json').open('x').write(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
