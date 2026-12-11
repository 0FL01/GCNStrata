#!/usr/bin/env python3
"""Collect actual immutable release/config/compose proof without selecting production."""
from pathlib import Path
import base64,hashlib,json,shlex,subprocess
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203');D=A/'t1-pw2-release-preparation-v1';out=D/'actual-release';assert not out.exists()
code='''from pathlib import Path
import base64,hashlib,json
R=Path('/home/radneon/strata-rd/ud-loopfast-20261203');P=Path('/home/radneon/strata');L=R/'t1-stock-t1-prepare-9b506394-launch-v1';Q=R/'prepare-stock-t1-9b506394-v1'
assert(L/'job.exit').read_text().strip()=='0'
prepared=json.loads((Q/'prepared.json').read_text());release=Path(prepared['release']);q=json.loads((release/'qualification.json').read_text())
assert release==P/'releases/gfx906-ud31-stock-t1-pw2-r1-9b506394-20261205'
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
paths={n:Q/n for n in ('prepared.json','before-identity.json','after-identity.json')}
paths.update({'qualification.json':release/'qualification.json','config.json':Path(q['config']),'compose.yaml':Path(q['candidate_compose']),'SOURCE_COMMIT':release/'SOURCE_COMMIT','SHA256SUMS':release/'SHA256SUMS'})
paths.update({'launch-'+n:L/n for n in ('job.exit','job.log','operation.json','command.json')})
files={}
for n,p in paths.items():
 assert p.is_file()and not p.is_symlink()and p.stat().st_size<20000000
 b=p.read_bytes();files[n]=dict(path=str(p),sha256=sha(p),bytes=len(b),base64=base64.b64encode(b).decode())
assert sha(release/'qualification.json')==prepared['qualification_sha256']
assert sha(Path(q['config']))==prepared['config_sha256']and sha(Path(q['candidate_compose']))==prepared['candidate_compose_sha256']
assert sha(P/'compose.yaml')=='28728f21aaf03a5377c08f5c79ce13670af15a762417b00a678e104da31bdec0'
assert(Q/'before-identity.json').read_bytes()==(Q/'after-identity.json').read_bytes()
print(json.dumps(dict(files=files,ELF=sha(release/'strata'),selected_compose_sha256=sha(P/'compose.yaml'),production_selection_changed=False)))
'''
ssh=shlex.split("ssh -o BatchMode=yes -o ConnectTimeout=8 -i ~/.ssh/lain -o 'ProxyCommand=ssh -o BatchMode=yes -i ~/.ssh/lain -p 1109 -W %h:%p lain@193.181.210.172' -p 2222 radneon@127.0.0.1")
r=subprocess.run(ssh+['python3 -B -c '+shlex.quote(code)],capture_output=True,timeout=60)
assert r.returncode==0,r.stderr.decode(errors='replace')[-2500:]
d=json.loads(r.stdout);data={}
for n,m in d['files'].items():
 assert '/'not in n and n not in ('.','..')
 b=base64.b64decode(m['base64'],validate=True);assert len(b)==m['bytes']and hashlib.sha256(b).hexdigest()==m['sha256'];data[n]=b
assert d['ELF']=='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
q=json.loads(data['qualification.json']);cfg=json.loads(data['config.json']);p=json.loads(data['prepared.json'])
assert q['commit']=='9b506394674ac6165c06005c78295221365a50fa'and q['elf']==d['ELF']and q['loop_adapter']is False
assert q['build_receipt_sha256']=='83dd10f849f6ea79dcd7100e2626a81876660163a92f042b09d299620efcfd29'
assert q['qualification_bundle_sha256']=='1ea0ea73abec0517a86e0f2bb6bc7f9496594cbbe8d21a083789ccb3f9aa46e2'
assert q['physical_expert_slots']==[4271,4026,4098,3549]and q['reserves_mib']==[1600,2300]
assert cfg['env']['STRATA_UD_T1_CPU_ROLE_VIEW']=='1'and cfg['env']['STRATA_PIPELINE_COUPLED']=='0'and 'STRATA_DECODE_TIMING'not in cfg['env']
assert not any(k in cfg for k in ('api_key','slot_save_path','restore_session'))and '--loop-adapter'not in cfg['args']
assert data['before-identity.json']==data['after-identity.json']and p['selection_unchanged']is True
out.mkdir()
for n,b in data.items():(out/n).write_bytes(b)
receipt=dict(status='ROOT_T1_V4_IMMUTABLE_RELEASE_READBACK_PASS_NOT_SELECTED',commit=q['commit'],release=p['release'],ELF=d['ELF'],
 qualification_sha256=p['qualification_sha256'],config_sha256=p['config_sha256'],compose_sha256=p['candidate_compose_sha256'],
 model=cfg['model_name'],aliases=cfg['aliases'],logical_layers=48,owners=4,MTP_width=2,reserves_mib=q['reserves_mib'],
 production_selection_changed=False,files={n:{k:v for k,v in m.items()if k!='base64'}for n,m in d['files'].items()})
(D/'actual-release-readback.json').open('x').write(json.dumps(receipt,indent=2)+'\n')
print(json.dumps({k:v for k,v in receipt.items()if k!='files'}))
