#!/usr/bin/env python3
"""Collect completed actual cutover and replay live selected identity without inference."""
from pathlib import Path
import base64,hashlib,json,shlex,subprocess
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203');D=A/'t1-pw2-release-preparation-v1';out=D/'actual-deployment';assert not out.exists()
code='''from pathlib import Path
import base64,hashlib,json,subprocess
R=Path('/home/radneon/strata-rd/ud-loopfast-20261203');Q=R/'deploy-stock-t1-9b506394-v1';L=R/'t1-stock-t1-promote-9b506394-launch-v1';T=R/'t1-pw2-production-tools-9b506394-v1'
assert(Q/'deploy.exit').read_text().strip()==(L/'job.exit').read_text().strip()=='0'
assert not(Q/'failure.json').exists()and not(Q/'recovery-failure.json').exists()
d=json.loads((Q/'deployed.json').read_text());assert d['status']=='QUALIFIED_STOCK_T1_SELECTED'
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(T/'production-tools-manifest.json')==d['production_tools_manifest_sha256']=='4ddca5fd9eb8fe2bbfa02cb405aeedd49a91c958772c8cd64df04feba1b847f4'
for n,h in json.loads((T/'production-tools-manifest.json').read_text())['files'].items():assert '/'not in n and sha(T/n)==h
assert not(Q/'root-live-identity.json').exists()
with(Q/'root-live-identity.log').open('x')as log:
 subprocess.run(['python3','-B',str(T/'verify_selected_t1.py'),'--release',d['release'],'--compose-sha256',d['compose_sha256'],'--qualification-sha256',d['qualification_sha256'],'--config-sha256',d['config_sha256'],'--out',str(Q/'root-live-identity.json')],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
assert json.loads((Q/'root-live-identity.json').read_text())==json.loads((Q/'selected-after-smoke.json').read_text())
files={}
paths={p.name:p for p in Q.iterdir()};paths.update({'launch-'+n:L/n for n in ('job.exit','job.log','command.json','operation.json')})
for n,p in paths.items():
 assert p.is_file()and not p.is_symlink()and p.stat().st_size<20000000
 b=p.read_bytes();files[n]=dict(path=str(p),sha256=sha(p),bytes=len(b),base64=base64.b64encode(b).decode())
print(json.dumps(dict(files=files,remote_deployment_directory=str(Q))))
'''
ssh=shlex.split("ssh -o BatchMode=yes -o ConnectTimeout=8 -i ~/.ssh/lain -o 'ProxyCommand=ssh -o BatchMode=yes -i ~/.ssh/lain -p 1109 -W %h:%p lain@193.181.210.172' -p 2222 radneon@127.0.0.1")
r=subprocess.run(ssh+['python3 -B -c '+shlex.quote(code)],capture_output=True,timeout=150)
assert r.returncode==0,r.stderr.decode(errors='replace')[-2500:]
x=json.loads(r.stdout);data={}
for n,m in x['files'].items():
 assert '/'not in n and n not in ('.','..')
 b=base64.b64decode(m['base64'],validate=True);assert len(b)==m['bytes']and hashlib.sha256(b).hexdigest()==m['sha256'];data[n]=b
d=json.loads(data['deployed.json']);q=json.loads((D/'actual-release/qualification.json').read_text());s=json.loads(data['http-smoke.json'])
assert d['status']=='QUALIFIED_STOCK_T1_SELECTED'and d['commit']==q['commit']=='9b506394674ac6165c06005c78295221365a50fa'
assert d['actual_ELF']==q['elf']=='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
assert d['qualification_sha256']==hashlib.sha256((D/'actual-release/qualification.json').read_bytes()).hexdigest()
assert d['config_sha256']==q['config_sha256']and d['compose_sha256']==q['candidate_compose_sha256']
for f,key in [('selected-before-smoke.json','identity_before_smoke_sha256'),('selected-after-smoke.json','identity_after_smoke_sha256'),('http-smoke.json','authenticated_http_smoke_sha256')]:assert x['files'][f]['sha256']==d[key]
assert data['selected-before-smoke.json']==data['selected-after-smoke.json']==data['root-live-identity.json']
assert s['status']=='SELECTED_T1_AUTHENTICATED_HTTP_SMOKE_PASS'and s['unauthenticated_status']==401 and s['idle']
assert not d['T2_snapshots_imported']and not d['clocks_voltage_system_settings_reserves_changed']
assert d['rollback']['ELF']=='de30a73de65a63ce95aed598be750fa5615fc843cd36937e3f8d083eb8494e1a'
out.mkdir()
for n,b in data.items():(out/n).write_bytes(b)
receipt=dict(status='ROOT_SELECTED_STOCK_T1_ACTUAL_DEPLOYMENT_REPLAY_PASS',deployed_sha256=x['files']['deployed.json']['sha256'],
 commit=d['commit'],ELF=d['actual_ELF'],release=d['release'],remote_deployment_directory=x['remote_deployment_directory'],
 qualification_sha256=d['qualification_sha256'],config_sha256=d['config_sha256'],compose_sha256=d['compose_sha256'],
 authenticated_http_smoke=s,rollback=d['rollback'],
 files={n:{k:v for k,v in m.items()if k!='base64'}for n,m in x['files'].items()})
(D/'actual-deployment-readback.json').open('x').write(json.dumps(receipt,indent=2)+'\n')
print(json.dumps({k:v for k,v in receipt.items()if k!='files'}))
