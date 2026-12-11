#!/usr/bin/env python3
"""Independent actual ELF/all-library/N4/full-source readback; archive raw CPU receipts."""
from pathlib import Path
import hashlib,json,shlex,subprocess,tarfile
A=Path(__file__).resolve().parent;name='t1-known-r3-canonical-d3d6d78cf139-v1'
p=json.loads((A/(name+'-input-receipt.json')).read_text())
base=json.loads((A/'t1-known-r3-canonical-build-v2.draft/base-build-receipt.json').read_text())
SSH=shlex.split("ssh -o BatchMode=yes -o ConnectTimeout=8 -i /home/opencode/.ssh/lain -o 'ProxyCommand=ssh -o BatchMode=yes -i /home/opencode/.ssh/lain -p 1109 -W %h:%p lain@193.181.210.172' -p 2222 radneon@127.0.0.1")
remote='''from pathlib import Path
import fcntl,hashlib,json,sys,tarfile
p=PINS;expected=LIBS
D=Path(p['remote']);B=Path(p['build_directory']);S=Path(p['source_directory'])
def sha(path):
 with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text())
assert(D/'job.exit').read_text().strip()==(B/'build.exit').read_text().strip()=='0'
lock=Path('/home/radneon/strata-rd/gpu.lock').open('rb');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert sha(D/'manifest.json')==p['tools_manifest_sha256']
for n,h in read(D/'manifest.json')['files'].items():assert sha(D/n)==h,n
assert sha(D/'release_contract.py')=='1773260cc51862c724f33ef58ecfc8254639160b9d045e2f5329937c27426d40'
assert sha(D/'hc_policy.py')=='189857d6b3da8ec9d81d52fed74ac77a8bd88de9f2c636c3480b47fd0730e777'
sys.path.insert(0,str(D));import release_contract as c,hc_policy as hp
manifest=read(B/'canonical-manifest.json');assert sha(B/'canonical-manifest.json')==p['source_manifest_sha256']
assert manifest['commit']==p['commit']and manifest['tree']==p['tree']
tree=c.verify_filesystem_tree(S,manifest['entries'])
actual={n:sha(B/n)for n in expected};assert actual==expected and len(actual)==9
assert {x.name for x in B.glob('libstrata_*.a')}==set(expected)
elf=sha(B/'strata');assert elf=='322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188'
assert sha(B/hp.N4_OBJECT)==hp.N4_SHA
b=read(B/'build-receipt.json');assert b['commit']==p['commit']and b['tree']==p['tree']and b['ELF']==elf
assert b['status']=='CANONICAL_T1_KNOWN_R3_CPU_BUILD_BYTE_PARITY_PASS'
assert b['complete_static_libraries']==actual and b['N4_kernel_object_sha256']==hp.N4_SHA
assert b['root_proof_sha256']==p['root_proof_sha256']==sha(B/'root-proof.json')
assert b['source_receipt_sha256']==sha(B/'source-receipt.json')and b['source_tree_sha256']==sha(B/'source-tree-parity.json')
assert read(B/'production-before.json')==read(B/'production-after.json')
assert read(B/'production-before-container.json')==read(B/'production-after-container.json')
for n,h in hp.RUNTIME_SOURCES.items():assert sha(S/n)==h,n
for i in(1,2):
 argv=read(B/f'build-step-{i}-command.json')['argv']
 assert '--network'in argv and argv[argv.index('--network')+1]=='none'
 assert not any(x=='--privileged'or x.startswith('--device')or '/dev/kfd'in x or '/dev/dri'in x for x in argv)
out=dict(status='ROOT_ACTUAL_CANONICAL_KNOWN_R3_FULL_TREE_AND_BYTE_PARITY_PASS',commit=p['commit'],tree=p['tree'],
 actual_ELF=elf,complete_static_libraries=actual,N4_kernel_object_sha256=hp.N4_SHA,
 source_manifest_sha256=p['source_manifest_sha256'],full_source_parity=tree,
 actual_runtime_sources={n:sha(S/n)for n in hp.RUNTIME_SOURCES},build_receipt_sha256=sha(B/'build-receipt.json'),
 source_receipt_sha256=sha(B/'source-receipt.json'),production_before_after_identical=True,
 canonical_main_configured_and_built=True,CPU_only_no_GPU_devices=True,production_promoted=False,
 build_directory=str(B),source_directory=str(S),elapsed_s=b['elapsed_s'])
c.put(B/'root-readback.json',out)
files=[x for x in B.iterdir()if x.is_file()and(x.suffix in('.json','.log','.exit','.sha256')or x.name=='build.sha256')]
archive=D.parent/(D.name+'-receipts.tar.gz');assert not archive.exists()
failed=D.parent/(D.name+'-launcher-admission-failure-v1')
assert(failed/'job.exit').read_text().strip()=='1'and 'unexpected build packet paths'in(failed/'job.log').read_text()
failure_files=sorted(failed.iterdir());assert all(x.is_file()and not x.is_symlink()for x in failure_files)
with tarfile.open(archive,'x:gz')as t:
 for x in sorted(files):t.add(x,arcname='build/'+x.name,recursive=False)
 for n in('job.log','job.exit','launch-command.json','manifest.json'):t.add(D/n,arcname='launch/'+n,recursive=False)
 for x in failure_files:t.add(x,arcname='launcher-admission-failure/'+x.name,recursive=False)
receipt=dict(path=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,files=len(files)+4+len(failure_files),root_readback_sha256=sha(B/'root-readback.json'),build_receipt_sha256=sha(B/'build-receipt.json'),status=out['status'],launcher_admission_failure_preserved=True)
print(json.dumps(receipt))
'''.replace('PINS',repr(p)).replace('LIBS',repr(base['complete_static_libraries']))
compile(remote,'canonical readback','exec')
r=subprocess.run(SSH+['python3 -B -c '+shlex.quote(remote)],capture_output=True,text=True,timeout=100)
assert r.returncode==0,r.stderr[-6000:]+r.stdout[-3000:];receipt=json.loads(r.stdout)
archive=A/(name+'-receipts.tar.gz');assert not archive.exists()
with archive.open('xb')as out:r=subprocess.run(SSH+['cat '+shlex.quote(receipt['path'])],stdout=out,stderr=subprocess.PIPE,timeout=100)
assert r.returncode==0,r.stderr.decode()[-1000:]
with archive.open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==receipt['sha256']
assert archive.stat().st_size==receipt['bytes']
raw=A/(name+'-actual');assert not raw.exists();raw.mkdir()
with tarfile.open(archive)as t:
 for x in t.getmembers():assert x.isfile()and not Path(x.name).is_absolute()and '..'not in Path(x.name).parts
 t.extractall(raw,filter='data')
(A/(name+'-archive-receipt.json')).open('x').write(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
