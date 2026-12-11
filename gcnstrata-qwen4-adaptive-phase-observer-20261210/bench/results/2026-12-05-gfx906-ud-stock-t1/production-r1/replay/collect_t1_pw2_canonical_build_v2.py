#!/usr/bin/env python3
"""Collect completed canonical CPU build receipts and independently rehash binaries."""
from pathlib import Path
import base64,hashlib,json,shlex,subprocess
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203');D=A/'t1-pw2-release-preparation-v1/canonical-9b506394674a'
inputs=json.loads((D/'source-inputs-v2.json').read_text());commit=inputs['commit'];assert commit=='9b506394674ac6165c06005c78295221365a50fa'
out=D/'actual-build-v2';assert not out.exists()
code='''from pathlib import Path
import base64,hashlib,json
R=Path('/home/radneon/strata-rd/ud-loopfast-20261203');L=R/'t1-canonical-v4-9b506394674a-launch-v2'
B=Path('/home/radneon/strata-rd/qwen38-looped-20261201/ud-t1-roleview-v4-main-9b506394674a-v2-build')
assert (L/'job.exit').read_text().strip()==(B/'build.exit').read_text().strip()=='0'
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
files={}
names=('build.exit','build-receipt.json','source-receipt.json','source-tree-parity.json','build.sha256','production-before.json','production-after.json','production-before-container.json','production-after-container.json','build-step-1-command.json','build-step-2-command.json')
for n in names:
 p=B/n;assert p.is_file()and not p.is_symlink()and p.stat().st_size<10000000
 b=p.read_bytes();files[n]=dict(sha256=sha(p),base64=base64.b64encode(b).decode(),bytes=len(b))
for n in ('job.exit','job.log','staging.json','build-command.json'):
 p=L/n;assert p.is_file()and not p.is_symlink()and p.stat().st_size<20000000
 b=p.read_bytes();files['launch-'+n]=dict(sha256=sha(p),base64=base64.b64encode(b).decode(),bytes=len(b))
receipt=json.loads((B/'build-receipt.json').read_text());S=Path(receipt['source_directory'])
actual={p.name:sha(p)for p in sorted(B.glob('libstrata_*.a'))};actual['strata']=sha(B/'strata')
actual_source={n:sha(S/n)for n in ('src/program/generate.cpp','serve/server.py','serve/frontend.py')}
print(json.dumps(dict(files=files,actual_binaries=actual,actual_source=actual_source,build_directory=str(B))))
'''
ssh=shlex.split("ssh -o BatchMode=yes -o ConnectTimeout=8 -i ~/.ssh/lain -o 'ProxyCommand=ssh -o BatchMode=yes -i ~/.ssh/lain -p 1109 -W %h:%p lain@193.181.210.172' -p 2222 radneon@127.0.0.1")
r=subprocess.run(ssh+['python3 -B -c '+shlex.quote(code)],capture_output=True,timeout=120)
assert r.returncode==0,r.stderr.decode(errors='replace')[-2500:]
d=json.loads(r.stdout);data={}
for n,m in d['files'].items():
 assert '/'not in n and n not in ('.','..')
 b=base64.b64decode(m['base64'],validate=True);assert len(b)==m['bytes']and hashlib.sha256(b).hexdigest()==m['sha256'];data[n]=b
b=json.loads(data['build-receipt.json']);s=json.loads(data['source-receipt.json']);t=json.loads(data['source-tree-parity.json'])
assert b['status']=='CANONICAL_T1_V4_CPU_BUILD_BYTE_PARITY_PASS'and b['commit']==commit
assert b['ELF']==inputs['expected_ELF']and b['libraries']==inputs['expected_libraries']
assert d['actual_binaries']==dict(strata=inputs['expected_ELF'],**inputs['complete_static_libraries'])
assert d['actual_source']=={'src/program/generate.cpp':'5ae295aa2fbb0ed20b69971da9d97aca49dea8df5c48d7d392b3a689afb19934','serve/server.py':'9a591aa20557e524b3a803e9aca4ab11f0cd43a03eec5081426793d5c8697496','serve/frontend.py':'427902685155e23ea65c2a4f9be08ad37892b1697ae6e7a476a3add02b40322d'}
assert b['source_receipt_sha256']==d['files']['source-receipt.json']['sha256']and b['source_tree_sha256']==d['files']['source-tree-parity.json']['sha256']
assert b['source_archive_sha256']==inputs['source_archive_sha256']and b['source_manifest_sha256']==inputs['source_manifest_sha256']
assert b['build_tools_manifest_sha256']==inputs['build_tools_manifest_sha256']
assert b['root_proof_sha256']=='1ea0ea73abec0517a86e0f2bb6bc7f9496594cbbe8d21a083789ccb3f9aa46e2'
assert b['isolated_v4_byte_identical']and b['all_four_libraries_byte_identical_to_I15']and t['all_files_identical_to_canonical_git_archive']
assert b['all_nine_static_libraries_byte_identical_to_I15_and_isolated_v4']and b['complete_static_libraries']==inputs['complete_static_libraries']
assert not b['production_mutated']and not b['production_promoted']and not b['GPU_devices_passed']
assert data['production-before.json']==data['production-after.json']and data['production-before-container.json']==data['production-after-container.json']
out.mkdir()
for n,v in data.items():(out/n).write_bytes(v)
receipt=dict(status='ROOT_CANONICAL_T1_V4_BUILD_READBACK_PASS',commit=commit,ELF=b['ELF'],libraries=b['libraries'],
 elapsed_s=b['elapsed_s'],build_receipt_sha256=d['files']['build-receipt.json']['sha256'],source_receipt_sha256=b['source_receipt_sha256'],
 source_tree_sha256=b['source_tree_sha256'],remote_build_directory=d['build_directory'],actual_source=d['actual_source'],
 files={n:{k:v for k,v in m.items()if k!='base64'}for n,m in d['files'].items()},production_changed=False)
(D/'actual-build-readback-v2.json').open('x').write(json.dumps(receipt,indent=2)+'\n')
print(json.dumps({k:v for k,v in receipt.items()if k!='files'}))
