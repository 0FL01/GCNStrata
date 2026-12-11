#!/usr/bin/env python3
"""Independent actual T1 memory-tail-v2 binary/object/full-source and selected R3 readback."""
from pathlib import Path
import hashlib,io,json,shlex,subprocess,tarfile
A=Path(__file__).resolve().parent;NAME='t1-memory-tail-runtime-v2';I=A/NAME;O=A/(NAME+'-actual')
ELF='56d81e556cc9e77b65d32c102c8a06ad347d5fc99cccb434d200db4920fe8891'
INPUT='75c93fa5397b247238473ef3fca1eeec6858b553ae9b7632c71f6920fb180456'
DEPLOYED='9009795e3803786dc381f7534e7e861135a614b07a3f06e48386827726e0b43d'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
base=json.loads((I/'base-build-receipt.json').read_text());libs=dict(base['complete_static_libraries']);libs['libstrata_prefill.a']='bea04823e26414597566378d27c6ef888bfff7339156a549fe0d4d18b3881f2f'
assert not O.exists()and sha(I/'manifest.json')==INPUT
remote='''from pathlib import Path
import fcntl,hashlib,io,json,sys,tarfile
name=NAME;expected=LIBS;expected_elf=ELF;input_pin=INPUT;deployed=DEPLOYED
d=Path('/home/radneon/strata-rd/ud-loopfast-20261203')/name
b=Path('/home/radneon/strata-rd/qwen38-looped-20261201')/('ud-'+name+'-build');s=d.parent/(name+'-source')
def sha(path):
 with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text())
assert(d/'job.exit').read_text().strip()==(b/'build.exit').read_text().strip()=='0'
lock=Path('/home/radneon/strata-rd/gpu.lock').open('rb');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert sha(d/'manifest.json')==input_pin
for n,h in read(d/'manifest.json')['files'].items():assert sha(d/n)==h,n
assert sha(d/'release_contract.py')=='1773260cc51862c724f33ef58ecfc8254639160b9d045e2f5329937c27426d40'
assert sha(d/'build.py')=='9de8020e7a3033ef62c423d410c196bddbae6a3988888a1fe5c7b01bf060b343'
sys.path.insert(0,str(d));import release_contract as c,hc_policy as hp,build,selected_recovery
r=read(b/'build-receipt.json');sr=read(b/'source-receipt.json')
assert r['status']=='ISOLATED_T1_MEMORY_TAIL_CPU_BUILD_PASS_NOT_GPU_QUALIFIED'
assert sha(b/'strata')==r['ELF']==expected_elf
actual={n:sha(b/n)for n in expected};assert actual==expected==r['complete_static_libraries']
assert {x.name for x in b.glob('libstrata_*.a')}==set(expected)
assert [n for n in hp.ALL_LIBRARIES if actual[n]!=hp.ALL_LIBRARIES[n]]==['libstrata_prefill.a']
assert sha(b/hp.N4_OBJECT)==hp.N4_SHA==r['N4_kernel_object_sha256']
members=build.archive_members(b/'libstrata_prefill.a');parity=read(b/'prefill-object-parity.json')
objects={n:sha(b/p)for n,p in build.PREFILL_GPU_OBJECTS.items()}
assert objects=={'gemm.cu.o':'82f033e29897e31282960b100e5405ab6596040b08ac6714e0acb9ef222bf358','kernels.cu.o':'d0165cacaa3eb6f65d5e1808d2651b21fa1e437718798d5cd9521675de50ee9f','hc_bf16_n4.cu.o':'191849b285842c17dd3539a8a106e97e25aa9665dc47802daba1625f8fa64c8c','hc_bf16_clone.cu.o':'23cb4aaad861eeeac1c6354c1cdc5e472dfe51964cca24472d06eab668ce783f'}
assert objects==r['prefill_GPU_object_hashes']==parity['GPU_object_hashes']and all(members[n]==h for n,h in objects.items())
assert members==parity['candidate_members']and [n for n,h in parity['baseline_members'].items()if members[n]!=h]==['prefill.cpp.o']
assert len(objects)==4 and sha(b/'prefill-object-parity.json')==r['prefill_object_parity_sha256']
manifest=read(d/'candidate-manifest.json');tree=c.verify_filesystem_tree(s,manifest['entries'])
assert tree==read(b/'source-tree-parity.json')['candidate']and tree['files']==5533
assert sha(d/'candidate-manifest.json')==r['candidate_manifest_sha256']=='1a940db3656d4f6f5bbd65da9d34cc078048dbc9a66e71255647d754bc78b359'
assert sha(s/'src/prefill/prefill.cpp')==r['candidate_source_sha256']=='de56b56959c8dd6e81e338c84715b3f306f0b94d51905a39474c5dd358ef9b62'
assert sha(s/'src/program/generate.cpp')==r['candidate_generate_sha256']=='46dd26613de2528e47c15db4a08f4b75bc0dcb343419e96346379fc3f480158f'
assert sha(b/'CMakeFiles/strata.dir/src/program/generate.cpp.o')==r['program_object_sha256']=='492358be95d78d9a7c651958c70d724766caa2c8424199a6b92b85ce3a16af59'
assert sha(b/'source-receipt.json')==r['source_receipt_sha256']and sha(b/'source-tree-parity.json')==r['source_tree_sha256']
assert r['selected_deployed_sha256']==selected_recovery.DEPLOYED_SHA==deployed
assert read(b/'production-before.json')==read(b/'production-after.json')and read(b/'production-before-container.json')==read(b/'production-after-container.json')
fresh=selected_recovery.verify(b/'root-selected-R3.json');assert fresh==read(b/'production-after-container.json')
rr=dict(actual_ELF=expected_elf,libraries=actual,N4=sha(b/hp.N4_OBJECT),candidate_tree=tree,actual_input_manifest_sha256=input_pin,
 GPU_objects=objects,prefill_archive_members=members,selected_R3_identity_sha256=sha(b/'root-selected-R3.json'),
 selected_deployed_sha256=deployed,actual_selected_R3_rechecked=True,build_receipt_sha256=sha(b/'build-receipt.json'))
files={p.name:p.read_bytes()for p in b.iterdir()if p.is_file()and(p.suffix in('.json','.status')or p.name in('build.exit','build.sha256'))}
files.update({'launch-job.log':(d/'job.log').read_bytes(),'launch-job.exit':(d/'job.exit').read_bytes(),
 'independent-remote-readback.json':(json.dumps(rr,indent=2)+chr(10)).encode()})
assert all(len(data)<10000000 for data in files.values())
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz')as t:
 for n,data in sorted(files.items()):
  m=tarfile.TarInfo(n);m.size=len(data);m.mode=0o644;m.mtime=0;t.addfile(m,io.BytesIO(data))
'''
for key,val in {'NAME':NAME,'LIBS':libs,'ELF':ELF,'INPUT':INPUT,'DEPLOYED':DEPLOYED}.items():
 remote=remote.replace('='+key,'='+repr(val))
compile(remote,'actual T1 memory-tail readback','exec')
SSH=shlex.split("ssh -o BatchMode=yes -o ConnectTimeout=8 -i /home/opencode/.ssh/lain -o 'ProxyCommand=ssh -o BatchMode=yes -i /home/opencode/.ssh/lain -p 1109 -W %h:%p lain@193.181.210.172' -p 2222 radneon@127.0.0.1")
r=subprocess.run(SSH+['python3 -B -c '+shlex.quote(remote)],capture_output=True,timeout=140)
assert r.returncode==0,r.stderr.decode(errors='replace')[-6000:]
O.mkdir();(O/'actual').mkdir();(O/'receipts.tar.gz').open('xb').write(r.stdout)
with tarfile.open(fileobj=io.BytesIO(r.stdout),mode='r:gz')as t:
 members=t.getmembers();assert len({m.name for m in members})==len(members)
 assert all(m.isfile()and'/'not in m.name and m.name not in('.','..')for m in members)
 t.extractall(O/'actual',filter='data')
raw=O/'actual';b=json.loads((raw/'build-receipt.json').read_text());rr=json.loads((raw/'independent-remote-readback.json').read_text())
assert rr['actual_ELF']==b['ELF']==ELF and rr['libraries']==b['complete_static_libraries']==libs
assert rr['build_receipt_sha256']==sha(raw/'build-receipt.json')and rr['actual_input_manifest_sha256']==INPUT
assert rr['selected_deployed_sha256']==DEPLOYED and rr['actual_selected_R3_rechecked']
root={k:b[k]for k in('base_commit','base_ELF','ELF','candidate_source_sha256','candidate_generate_sha256','program_object_sha256','patch_sha256','source_tree_sha256','source_directory','build_directory','complete_static_libraries','N4_kernel_object_sha256','production_before_after_equal','selected_deployed_sha256')}
root.update(status='ROOT_ACTUAL_T1_MEMORY_TAIL_V2_SOURCE_ELF_GPU_OBJECTS_AND_R3_READBACK_PASS',
 build_receipt_sha256=sha(raw/'build-receipt.json'),source_receipt_sha256=sha(raw/'source-receipt.json'),
 raw_files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p))for p in sorted(raw.iterdir())if p.is_file()},
 actual_remote_binary_libraries_four_GPU_objects_and_full_source_rehashed=True,actual_selected_R3_rechecked=True,
 selected_R3_identity_sha256=rr['selected_R3_identity_sha256'],archive_sha256=sha(O/'receipts.tar.gz'),hardware_qualified=False)
(O/'root-readback.json').open('x').write(json.dumps(root,indent=2,sort_keys=True)+'\n')
print(json.dumps(dict(status=root['status'],ELF=ELF,root_sha256=sha(O/'root-readback.json'),raw_files=len(root['raw_files']),build_sha256=root['build_receipt_sha256'],archive_sha256=root['archive_sha256'])))
