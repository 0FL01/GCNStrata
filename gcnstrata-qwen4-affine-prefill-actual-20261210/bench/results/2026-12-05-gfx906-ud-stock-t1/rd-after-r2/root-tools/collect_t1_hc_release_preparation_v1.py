#!/usr/bin/env python3
"""Root-invoked read-only immutable HC release collector. Never selects production."""
from pathlib import Path
import json,sys
import t1_hc_operation_helpers_v1 as h
NAMES=('prepared.json','before-identity.json','after-identity.json','qualification.json','config.json','compose.yaml','SOURCE_COMMIT','SHA256SUMS',
 'launch-job.exit','launch-job.log','launch-operation.json','launch-command.json')
REMOTE='''from pathlib import Path
import base64,hashlib,json,os
s=SETTINGS
assert os.uname().nodename.split('.')[0]=='amude'
L=Path(s['launch']);Q=Path(s['prepare']);release=Path(s['release']);config=Path(s['config']);compose=Path(s['compose'])
assert(L/'job.exit').read_text().strip()=='0'
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
prepared=json.loads((Q/'prepared.json').read_text());q=json.loads((release/'qualification.json').read_text())
assert prepared['release']==str(release)and q['config']==str(config)and q['candidate_compose']==str(compose)
paths={n:Q/n for n in('prepared.json','before-identity.json','after-identity.json')}
paths.update({'qualification.json':release/'qualification.json','config.json':config,'compose.yaml':compose,'SOURCE_COMMIT':release/'SOURCE_COMMIT','SHA256SUMS':release/'SHA256SUMS'})
for name in('job.exit','job.log','operation.json','command.json'):paths['launch-'+name]=L/name
files={}
for n,p in paths.items():
 assert p.is_file()and not p.is_symlink()and p.stat().st_size<20000000
 b=p.read_bytes();files[n]=dict(path=str(p),sha256=sha(p),bytes=len(b),base64=base64.b64encode(b).decode())
for n,k in(('qualification.json','qualification_sha256'),('config.json','config_sha256'),('compose.yaml','candidate_compose_sha256')):assert files[n]['sha256']==prepared[k]
assert(Q/'before-identity.json').read_bytes()==(Q/'after-identity.json').read_bytes()
for name in('strata','server.py','frontend.py'):assert(release/name).is_file()and not(release/name).is_symlink()
links={}
for name in('pack','native-view','expert-profile.bin'):
 p=release/name;assert p.is_symlink();links[name]=os.readlink(p)
 assert links[name]==str(Path('..')/Path(s['R1_release']).name/name)
 assert p.resolve()==(Path(s['R1_release'])/name).resolve()
listed={}
for line in(release/'SHA256SUMS').read_text().splitlines():
 digest,name=line.split('  ',1);assert name not in listed;listed[name]=digest
expected=[release/n for n in('strata','server.py','frontend.py','SOURCE_COMMIT','expert-profile.bin','pack/SHA256SUMS','qualification.json')]+[config,compose]
assert set(listed)==set(map(str,expected))and len(listed)==9
for p in expected:assert sha(p)==listed[str(p)]
current=sha('/home/radneon/strata/compose.yaml');assert current==s['R1_compose_sha256']
assets=dict(strata=sha(release/'strata'),server_py=sha(release/'server.py'),frontend_py=sha(release/'frontend.py'),expert_profile=sha(release/'expert-profile.bin'))
print(json.dumps(dict(files=files,released_assets=assets,asset_symlinks=links,sha256sum_entries_verified=len(listed),
 current_selected_compose_sha256=current,production_selection_changed=False)))
'''
def settings(c):
 return dict(launch=str(h.PREPARE_LAUNCH),prepare=str(h.PREPARE),release=str(h.RELEASE),config=str(h.CONFIG),compose=str(h.COMPOSE),
  R1_release=h.R1['release'],R1_compose_sha256=h.R1['compose_sha256'])
def main():
 assert not sys.flags.optimize
 out=h.D/'actual-release';receipt_path=h.D/'actual-release-readback.json';assert not out.exists()and not receipt_path.exists()
 c=h.context();b,build_readback,_=h.collected_build(c)
 reply=h.run_remote(REMOTE.replace('SETTINGS',repr(settings(c))),120);data=h.unpack(reply,NAMES)
 q,cfg,p=h.validate_release(c,reply,data,b);assert reply['sha256sum_entries_verified']==9
 import launch_t1_hc_production_operation_v1 as launcher
 expected=launcher.settings('prepare',c,b,h.sha(h.C/'actual-build-v1/build-receipt.json'))
 assert json.loads(data['launch-operation.json'])==expected and json.loads(data['launch-command.json'])==expected['argv']
 receipt=dict(status='ROOT_T1_HC_V5_IMMUTABLE_RELEASE_READBACK_PASS_NOT_SELECTED',commit=h.COMMIT,release=str(h.RELEASE),ELF=h.ELF,
  qualification_sha256=p['qualification_sha256'],config_sha256=p['config_sha256'],compose_sha256=p['candidate_compose_sha256'],
  model=cfg['model_name'],aliases=cfg['aliases'],logical_layers=48,owners=4,MTP_width=2,reserves_mib=q['reserves_mib'],
  selected_before_after_ELF=h.R1['ELF'],immediate_rollback_ELF=h.R1['ELF'],build_base_ELF=h.BASE_ELF,
  production_selection_changed=False,HC_opt_in=q['HC_production_opt_in'],all_static_libraries=q['all_static_libraries'],N4_kernel_object_sha256=q['N4_kernel_object_sha256'],
  inherited_model_quality_limitations_preserved=True,
  files={n:{k:v for k,v in m.items()if k!='base64'}for n,m in reply['files'].items()},readback={k:v for k,v in reply.items()if k!='files'},
  collector_sha256=h.sha(__file__),common_helper_sha256=h.sha(h.__file__),build_readback_sha256=h.sha(h.C/'actual-build-readback-v1.json'))
 h.save_collection(out,receipt_path,data,receipt)
 print(json.dumps({k:v for k,v in receipt.items()if k not in('files','readback')}))
if __name__=='__main__':main()
