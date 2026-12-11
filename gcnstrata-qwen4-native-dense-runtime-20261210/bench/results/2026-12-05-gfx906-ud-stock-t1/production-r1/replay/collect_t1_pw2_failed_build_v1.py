#!/usr/bin/env python3
"""Preserve first canonical build observer failure and actual nine-library inventory."""
from pathlib import Path
import base64,hashlib,json,shlex,subprocess
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203');D=A/'t1-pw2-release-preparation-v1/canonical-9b506394674a/failed-build-v1';assert not D.exists()
code='''from pathlib import Path
import base64,hashlib,json
P=Path('/home/radneon/strata-rd/qwen38-looped-20261201');B=P/'ud-t1-roleview-v4-main-9b506394674a-v1-build'
L=Path('/home/radneon/strata-rd/ud-loopfast-20261203/t1-canonical-v4-9b506394674a-launch-v1')
assert(B/'build.exit').read_text().strip()==(L/'job.exit').read_text().strip()=='1'
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
files={}
for path,key in [(B/n,n)for n in ('build.exit','source-receipt.json','source-tree-parity.json','production-before.json','production-after-failure.json','production-before-container.json','production-after-failure-container.json','failure-production-parity.json','build-step-1-command.json','build-step-2-command.json')]+[(L/n,'launch-'+n)for n in ('job.exit','job.log','staging.json','build-command.json')]:
 assert path.is_file()and not path.is_symlink()and path.stat().st_size<20000000
 b=path.read_bytes();files[key]=dict(sha256=sha(path),bytes=len(b),base64=base64.b64encode(b).decode())
inventory={}
for name in ('ud-t1-roleview-v4-main-9b506394674a-v1-build','ud-t1-roleview-i15-runtime-v4-build','ud-loopfast-i15-build'):
 b=P/name;inventory[name]=dict(ELF=sha(b/'strata'),libraries={p.name:dict(sha256=sha(p),bytes=p.stat().st_size)for p in sorted(b.glob('libstrata_*.a'))})
print(json.dumps(dict(files=files,inventory=inventory)))
'''
ssh=shlex.split("ssh -o BatchMode=yes -o ConnectTimeout=8 -i ~/.ssh/lain -o 'ProxyCommand=ssh -o BatchMode=yes -i ~/.ssh/lain -p 1109 -W %h:%p lain@193.181.210.172' -p 2222 radneon@127.0.0.1")
r=subprocess.run(ssh+['python3 -B -c '+shlex.quote(code)],capture_output=True,check=True,timeout=60);d=json.loads(r.stdout);data={}
for n,m in d['files'].items():
 b=base64.b64decode(m['base64'],validate=True);assert len(b)==m['bytes']and hashlib.sha256(b).hexdigest()==m['sha256'];data[n]=b
assert b'static library set differs from four-library I15 contract'in data['launch-job.log']
assert json.loads(data['failure-production-parity.json'])['same_identity_as_before']is True
assert data['production-before.json']==data['production-after-failure.json']and data['production-before-container.json']==data['production-after-failure-container.json']
i=list(d['inventory'].values());assert i[0]['libraries']==i[1]['libraries']==i[2]['libraries']and len(i[0]['libraries'])==9
assert i[0]['ELF']==i[1]['ELF']=='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
D.mkdir()
for n,b in data.items():(D/n).write_bytes(b)
receipt=dict(status='FAILED_CANONICAL_BUILD_V1_PRESERVED_NINE_LIBRARY_INVENTORY_EXACT',failure_scope='observer assumed four archives although actual I15 and isolated v4 both produce nine',
 inventory=d['inventory'],production_unchanged=True,original_exit=1,ELF_and_all_nine_archives_identical_to_isolated_v4=True,
 files={n:{k:v for k,v in m.items()if k!='base64'}for n,m in d['files'].items()})
(D/'root-analysis.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(dict(status=receipt['status'],report_sha256=hashlib.sha256((D/'root-analysis.json').read_bytes()).hexdigest(),library_names=list(i[0]['libraries']),original_exit=1,production_unchanged=True)))
