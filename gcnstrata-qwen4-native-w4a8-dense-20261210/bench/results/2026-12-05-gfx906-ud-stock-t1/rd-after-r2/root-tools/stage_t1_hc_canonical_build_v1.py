#!/usr/bin/env python3
"""Stage pinned canonical HC source/build/release tools after the R1 GPU matrix."""
from pathlib import Path
import hashlib,io,json,shlex,subprocess,tarfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
C=A/'t1-hc-release-preparation-v1.draft/canonical-982eaa89ca79';COMMIT='982eaa89ca79150e99f795ac1055e745a0afe242'
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def main():
 assert sha(C/'source-inputs.json')=='4097bc50e99c3e43dba669f8883876e93508f7d59c3418e7a27be6e206df007a'
 i=read(C/'source-inputs.json');assert i['commit']==COMMIT
 assert sha(A/'t1-hc-release-preparation-v1/canonical-source-root-review.json')=='42758f3af86dfd9d1e71acb96c2791cbc10b28cd5695596be2d8004628ec619a'
 assert sha(A/'t1-hc-release-preparation-v1-root-tooling-review.json')=='d1bdee68f14eb269309712120a690789512fa5e6ead931928ef0ffc834f4eb0a'
 previous=read(A/'t1-longcontext-baseline-matrix-v1-archive-receipt.json')
 assert previous['job_exit']==previous['lease_exit']=='0'
 assert sha(A/'t1-longcontext-baseline-matrix-v1-receipts.tar.gz')==previous['sha256']
 files={'source.tar.gz':Path(i['source_archive']),'tools.tar.gz':Path(i['tools_archive']),
  'production-tools.tar.gz':Path(i['production_tools_archive']),
  'root-qualification.json':A/'t1-hc-release-preparation-v1/root-qualification.json','source-inputs.json':C/'source-inputs.json'}
 for name,key in [('source.tar.gz','source_archive_sha256'),('tools.tar.gz','tools_archive_sha256'),('production-tools.tar.gz','production_tools_archive_sha256')]:assert sha(files[name])==i[key]
 assert sha(files['root-qualification.json'])=='7605748f95b0b01f51fcb7c29cf33b3581ddbff6006a795f4440178cc6a6c10e'
 pins=dict(commit=COMMIT,inputs=i,files={n:dict(sha256=sha(p),bytes=p.stat().st_size)for n,p in files.items()},preceding_matrix_archive=previous)
 buffer=io.BytesIO()
 with tarfile.open(fileobj=buffer,mode='w')as t:
  for name,p in files.items():
   m=tarfile.TarInfo(name);m.size=p.stat().st_size;m.mode=0o644;m.mtime=0
   with p.open('rb')as f:t.addfile(m,f)
 blob=buffer.getvalue();pins.update(upload_sha256=hashlib.sha256(blob).hexdigest(),upload_bytes=len(blob))
 remote='''from pathlib import Path
import fcntl,hashlib,io,json,os,subprocess,sys,tarfile
pins=PINS;i=pins['inputs'];commit=pins['commit'];R=Path('/home/radneon/strata-rd/ud-loopfast-20261203')
assert os.uname().nodename.split('.')[0]=='amude'
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
previous=R/'t1-longcontext-baseline-matrix-v1'
assert all((previous/n).read_text().strip()=='0'for n in('job.exit','lease.exit'))
assert sha(previous/'manifest.json')=='d4399671f011a35f188188373ada2e57a1fa414e716963af5e7f4fc8ae5f40ba'
recover=json.loads((previous/'lease-recovery.json').read_text())
assert recover['status']=='SELECTED_T1_VERIFIED_AFTER_EXPERIMENT'and recover['actual_ELF']=='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
assert not recover['automatic_I15_fallback']and recover['experiment_success']
assert sha('/home/radneon/strata/compose.yaml')=='3ca29cf1a5d95379ef5f0d47a01643e7c958bb99f847bc2da8ba023b11ebd763'
lock=Path('/home/radneon/strata-rd/gpu.lock').open('rb');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
source=Path(i['remote_source_archive']);tools=Path(i['remote_tools_directory']);prod=Path(i['remote_production_tools_directory'])
launch=R/('t1-canonical-hc-v5-'+commit[:12]+'-launch-v1')
assert source==R/('main-t1-hc-v5-'+commit[:12]+'-delta.tar.gz')and tools==R/('t1-canonical-hc-v5-'+commit[:12]+'-tools-v1')
assert prod==R/('t1-hc-production-tools-'+commit[:8]+'-v1')
assert not any(p.exists()or p.is_symlink()for p in(source,tools,prod,launch))
blob=sys.stdin.buffer.read();assert len(blob)==pins['upload_bytes']and hashlib.sha256(blob).hexdigest()==pins['upload_sha256']
payload={}
with tarfile.open(fileobj=io.BytesIO(blob),mode='r:')as t:
 for m in t:
  assert m.isfile()and m.name in pins['files']and m.name not in payload and m.size<=256*1024*1024
  data=t.extractfile(m).read();meta=pins['files'][m.name];assert len(data)==meta['bytes']and hashlib.sha256(data).hexdigest()==meta['sha256'];payload[m.name]=data
assert set(payload)==set(pins['files'])and len(payload)==5
sets={}
for key,mname,pinkey,schema in [('tools.tar.gz','build-tools-manifest.json','build_tools_manifest_sha256','canonical-t1-hc-v5-build-tools-v1'),
 ('production-tools.tar.gz','production-tools-manifest.json','production_tools_manifest_sha256','stock-t1-hc-v5-production-tools-v1')]:
 data={}
 with tarfile.open(fileobj=io.BytesIO(payload[key]),mode='r:gz')as t:
  for m in t:
   assert m.isfile()and '/'not in m.name and m.name not in('.', '..')and m.name not in data and m.size<1000000
   data[m.name]=t.extractfile(m).read()
 assert hashlib.sha256(data[mname]).hexdigest()==i[pinkey]
 manifest=json.loads(data[mname]);assert set(data)==set(manifest['files'])|{mname}and manifest['commit']==commit and manifest['schema']==schema
 for n,h in manifest['files'].items():
  assert hashlib.sha256(data[n]).hexdigest()==h,n
  if n.endswith('.py'):compile(data[n],n,'exec')
 if key=='tools.tar.gz':assert manifest['source_manifest_sha256']==i['source_manifest_sha256']
 else:assert manifest['root_qualification_sha256']==pins['files']['root-qualification.json']['sha256']
 sets[key]=data
proof=json.loads(payload['root-qualification.json']);assert proof['status']=='STOCK_T1_HC_SHORT_PW2_RUNTIME_ROOT_VERIFIED'
assert proof['serving_elf']=='322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188'and proof['base_elf']==recover['actual_ELF']
launch.mkdir();tools.mkdir();prod.mkdir();source.open('xb').write(payload['source.tar.gz'])
for directory,key in((tools,'tools.tar.gz'),(prod,'production-tools.tar.gz')):
 for n,b in sets[key].items():(directory/n).open('xb').write(b)
for n in('root-qualification.json','source-inputs.json'):(launch/n).open('xb').write(payload[n])
(launch/'staging.json').open('x').write(json.dumps(pins,indent=2)+chr(10))
argv=i['cpu_build_argv_prefix_for_root_review']+['--root-proof',str(launch/'root-qualification.json'),'--root-proof-sha256',pins['files']['root-qualification.json']['sha256'],'--attempt','v1']
assert argv[:3]==['python3','-B',str(tools/'build_main_hc_v5_delta.py')]
(launch/'build-command.json').open('x').write(json.dumps(argv,indent=2)+chr(10))
wrapper="from pathlib import Path;import json,subprocess,sys;d=Path(sys.argv[1]);r=subprocess.run(json.loads((d/'build-command.json').read_text()));(d/'job.exit').write_text(str(r.returncode)+chr(10));raise SystemExit(r.returncode)"
compile(wrapper,'hc-canonical-builder-wrapper','exec');lock.close();env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1');env.pop('PYTHONOPTIMIZE',None)
with(launch/'job.log').open('xb')as log:p=subprocess.Popen(['python3','-B','-c',wrapper,str(launch)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=env)
(launch/'job.pid').write_text(str(p.pid)+chr(10))
print(json.dumps(dict(status='CANONICAL_T1_HC_CPU_BUILD_LAUNCHED',commit=commit,pid=p.pid,launch_directory=str(launch),tools_directory=str(tools),production_tools_directory=str(prod),source_archive=str(source),upload_sha256=pins['upload_sha256'],GPU_devices_passed=False,production_selection_changed=False)))
'''.replace('PINS',repr(pins));compile(remote,'HC-canonical-stager','exec')
 ssh=shlex.split("ssh -o BatchMode=yes -o ConnectTimeout=8 -i ~/.ssh/lain -o 'ProxyCommand=ssh -o BatchMode=yes -i ~/.ssh/lain -p 1109 -W %h:%p lain@193.181.210.172' -p 2222 radneon@127.0.0.1")
 result=subprocess.run(ssh+['python3 -B -c '+shlex.quote(remote)],input=blob,capture_output=True,timeout=600)
 assert result.returncode==0,result.stderr.decode(errors='replace')[-3500:]
 receipt=json.loads(result.stdout)
 with(C/'remote-build-launch-v1.json').open('x')as f:json.dump(receipt,f,indent=2);f.write('\n')
 print(json.dumps(receipt))
if __name__=='__main__':main()
