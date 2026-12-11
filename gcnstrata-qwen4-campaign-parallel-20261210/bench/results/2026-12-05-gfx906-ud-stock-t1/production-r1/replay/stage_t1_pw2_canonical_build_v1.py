#!/usr/bin/env python3
"""Stage pinned canonical source/tools/proof and launch reviewed CPU-only builder."""
from pathlib import Path
import hashlib,io,json,re,shlex,subprocess,sys,tarfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
commit=sys.argv[1];assert re.fullmatch('[0-9a-f]{40}',commit)
D=A/'t1-pw2-release-preparation-v1'/('canonical-'+commit[:12])
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
inputs=json.loads((D/'source-inputs.json').read_text())
assert inputs['commit']==commit and inputs['status']=='CANONICAL_T1_V4_PACKETS_PREPARED_NOT_BUILT_NOT_QUALIFIED'
assert inputs['expected_ELF']=='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
assert subprocess.check_output(['git','-C','/home/opencode/ai/GCNStrata-ud-loopfast-20261204','rev-parse','refs/remotes/origin/main'],text=True).strip()==commit
proof=A/'t1-pw2-release-preparation-v1/root-qualification.json'
assert sha(proof)=='1ea0ea73abec0517a86e0f2bb6bc7f9496594cbbe8d21a083789ccb3f9aa46e2'
files={'source.tar.gz':Path(inputs['source_archive']),'tools.tar.gz':Path(inputs['tools_archive']),
 'root-qualification.json':proof,'source-inputs.json':D/'source-inputs.json'}
assert sha(files['source.tar.gz'])==inputs['source_archive_sha256']
assert sha(files['tools.tar.gz'])==inputs['tools_archive_sha256']
pins=dict(commit=commit,files={n:dict(sha256=sha(p),bytes=p.stat().st_size)for n,p in files.items()},
 source=inputs['remote_source_archive'],tools=inputs['remote_tools_directory'],
 argv_prefix=inputs['cpu_build_argv_prefix_for_root_review'],
 tools_manifest_sha256=inputs['build_tools_manifest_sha256'],source_manifest_sha256=inputs['source_manifest_sha256'])
buffer=io.BytesIO()
with tarfile.open(fileobj=buffer,mode='w')as t:
 for name,p in files.items():
  info=tarfile.TarInfo(name);info.size=p.stat().st_size;info.mode=0o644;info.mtime=0
  with p.open('rb')as f:t.addfile(info,f)
blob=buffer.getvalue();pins['upload_sha256']=hashlib.sha256(blob).hexdigest();pins['upload_bytes']=len(blob)
SSH=shlex.split("ssh -o BatchMode=yes -o ConnectTimeout=8 -i ~/.ssh/lain -o 'ProxyCommand=ssh -o BatchMode=yes -i ~/.ssh/lain -p 1109 -W %h:%p lain@193.181.210.172' -p 2222 radneon@127.0.0.1")
remote='''from pathlib import Path
import fcntl,hashlib,io,json,os,subprocess,sys,tarfile
pins=PINS
assert os.uname().nodename.split('.')[0]=='amude'
root=Path('/home/radneon/strata-rd/ud-loopfast-20261203');commit=pins['commit']
source=Path(pins['source']);tools=Path(pins['tools']);launch=root/('t1-canonical-v4-'+commit[:12]+'-launch-v1')
assert source==root/('main-t1-roleview-v4-'+commit[:12]+'-delta.tar.gz')
assert tools==root/('t1-canonical-v4-'+commit[:12]+'-tools')
assert pins['argv_prefix'][:3]==['python3','-B',str(tools/'build_main_t1_v4_delta.py')]
blob=sys.stdin.buffer.read();assert len(blob)==pins['upload_bytes'] and hashlib.sha256(blob).hexdigest()==pins['upload_sha256']
payload={}
with tarfile.open(fileobj=io.BytesIO(blob),mode='r:')as t:
 members=t.getmembers();assert len(members)==len(pins['files'])==4
 for m in members:
  assert m.isfile() and m.name in pins['files'] and m.name not in payload
  data=t.extractfile(m).read();meta=pins['files'][m.name]
  assert len(data)==meta['bytes'] and hashlib.sha256(data).hexdigest()==meta['sha256']
  payload[m.name]=data
lock=Path('/home/radneon/strata-rd/gpu.lock').open('rb');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert not any(p.exists() or p.is_symlink()for p in (source,tools,launch))
tool_payload={}
with tarfile.open(fileobj=io.BytesIO(payload['tools.tar.gz']),mode='r:gz')as t:
 for m in t:
  assert m.isfile() and '/'not in m.name and m.name not in tool_payload
  tool_payload[m.name]=t.extractfile(m).read()
manifest=json.loads(tool_payload['build-tools-manifest.json'])
assert hashlib.sha256(tool_payload['build-tools-manifest.json']).hexdigest()==pins['tools_manifest_sha256']
assert set(tool_payload)==set(manifest['files'])|{'build-tools-manifest.json'}
assert manifest['commit']==commit and manifest['source_manifest_sha256']==pins['source_manifest_sha256']
for n,h in manifest['files'].items():assert hashlib.sha256(tool_payload[n]).hexdigest()==h,n
proof=json.loads(payload['root-qualification.json']);assert proof['status']=='STOCK_T1_PW2_RUNTIME_BASELINE_ROOT_VERIFIED'
assert proof['serving_elf']=='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
launch.mkdir();tools.mkdir()
source.open('xb').write(payload['source.tar.gz'])
for n,data in tool_payload.items():(tools/n).open('xb').write(data)
for n in ('root-qualification.json','source-inputs.json'):(launch/n).open('xb').write(payload[n])
(launch/'staging.json').open('x').write(json.dumps(pins,indent=2)+chr(10))
argv=pins['argv_prefix']+['--root-proof',str(launch/'root-qualification.json'),'--root-proof-sha256',pins['files']['root-qualification.json']['sha256']]
(launch/'build-command.json').open('x').write(json.dumps(argv,indent=2)+chr(10))
wrapper="from pathlib import Path;import json,subprocess,sys;d=Path(sys.argv[1]);r=subprocess.run(json.loads((d/'build-command.json').read_text()));(d/'job.exit').write_text(str(r.returncode)+chr(10));raise SystemExit(r.returncode)"
compile(wrapper,'canonical-builder-wrapper','exec')
lock.close()
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1');env.pop('PYTHONOPTIMIZE',None)
with(launch/'job.log').open('xb')as log:
 p=subprocess.Popen(['python3','-B','-c',wrapper,str(launch)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=env)
(launch/'job.pid').write_text(str(p.pid)+chr(10))
print(json.dumps(dict(status='CANONICAL_T1_V4_CPU_BUILD_LAUNCHED',commit=commit,pid=p.pid,launch_directory=str(launch),tools_directory=str(tools),source_archive=str(source),upload_sha256=pins['upload_sha256'],GPU_devices_passed=False,production_selection_changed=False)))
'''.replace('PINS',repr(pins))
compile(remote,'canonical-stager-remote','exec')
r=subprocess.run(SSH+['python3 -B -c '+shlex.quote(remote)],input=blob,capture_output=True,timeout=600)
assert r.returncode==0,r.stderr.decode(errors='replace')[-3500:]+r.stdout.decode(errors='replace')[-3500:]
receipt=json.loads(r.stdout);out=D/'remote-build-launch.json';assert not out.exists();out.write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
