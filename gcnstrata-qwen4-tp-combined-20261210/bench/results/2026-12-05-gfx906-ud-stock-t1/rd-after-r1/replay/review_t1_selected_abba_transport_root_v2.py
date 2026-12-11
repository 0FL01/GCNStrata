#!/usr/bin/env python3
"""Root replay of exact transport-only packet delta and frozen selected-T1 binding."""
from pathlib import Path
import hashlib,json,subprocess,sys,tarfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203');K=A/'t1-selected-pw2-lease-r1-v2'
SPECS={
 't1-hc-short-pw2-abba-v2':('t1-hc-short-pw2-abba-v1','4fce4bfd1c7043b11bfec10d8af0033bbc7d1da27744073087295b9c09837b34','6212b03c4b4cb4505275dff58cdad1ffd925f51d4cdb740f26f982860e38a9b4','475e749ced94769812c933f4e4e3393ce22371a00d2196d06df3c6bc5d0fce63'),
 't1-profile-transplant-native-v2':('t1-profile-transplant-native-v1','05e0aeeffce879e893dcc38b5c75653581f927eb6499ce232ac9caf8004d3b86','95e042a8ede2f2fb5ecf2e3d3a0a55516dc81d988ff979fdc7d573295febca3a','39e46fa117d0f9d2eb2726ef89dccddca14b06cb280cd5a8c1251ac48dcd3fee')}
name=sys.argv[1];old,manifest_sha,archive_sha,old_manifest_sha=SPECS[name];D=A/name;B=A/old
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
assert sha(D/'manifest.json')==manifest_sha and sha(B/'manifest.json')==old_manifest_sha
m=read(D/'manifest.json');b=read(B/'manifest.json');assert m['frozen']and m['schema']==name and b['frozen']
for root,j in ((D,m),(B,b)):
 for n,h in j['files'].items():
  p=root/n;assert not Path(n).is_absolute()and '..'not in Path(n).parts and p.is_file()and not p.is_symlink()
  assert sha(p)==h and oct(p.stat().st_mode&0o777)==j['modes'][n],n
archive=A/(name+'-input.tar.gz');r=read(A/(name+'-input-receipt.json'));assert sha(archive)==archive_sha==r['sha256']and archive.stat().st_size==r['bytes']and r['name']==name and r['manifest_sha256']==manifest_sha
with tarfile.open(archive,'r:gz')as t:
 members=t.getmembers();assert len(members)==len(m['files'])+1 and {x.name for x in members}==set(m['files'])|{'manifest.json'}
 for x in members:assert x.isfile()and t.extractfile(x).read()==(D/x.name).read_bytes()and x.mode==((D/x.name).stat().st_mode&0o777)
assert set(b['files'])<=set(m['files'])
changed={n for n in b['files']if m['files'][n]!=b['files'][n]};assert changed=={'README_RU.md','donor-provenance.json','driver.py','lease.sh','runtime.py','source-review.json'}
assert(D/'runtime.py').read_text().replace("m['schema']=='"+name+"'","m['schema']=='"+old+"'")==(B/'runtime.py').read_text()
assert(D/'driver.py').read_text().replace('selected_T1_recovery_owned_by_lease=True','inherited_I15_recovery_owned_by_lease=True')==(B/'driver.py').read_text()
kit=read(K/'kit-manifest.json');assert sha(K/'kit-manifest.json')=='8f55612f3fdd3b1215e92cb9863344ef7023e9620c6ecffcc4128708aca423b0'
for n,h in kit['files'].items():assert sha(D/n)==sha(K/n)==h
pins=read(D/'t1-lease-pins.json');assert pins['selected']['ELF']=='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
assert pins['selected']['commit']=='9b506394674ac6165c06005c78295221365a50fa'and pins['operator_sha256']=='01b0dced081a6ee27da6394f8f4448135bf9fdec380bd903fcd0ed8a442f8fd4'
assert not pins['automatic_I15_fallback']and pins['deployed_sha256']=='2292131d49b24255022faffd3686c7bab1c49cb2e7d566c30bcc619e7fe98133'
for n in ('lease.sh','run-job.sh'):subprocess.run(['sh','-n',str(D/n)],check=True)
for n in ('driver.py','runtime.py','t1_lease_runtime.py'):compile((D/n).read_text(),n,'exec')
for n in ('manifest.json','driver.py','runtime.py','lease.sh','README_RU.md','donor-provenance.json','source-review.json','host-review.json'):assert (D/'transport-donor-v1'/n).read_bytes()==(B/n).read_bytes()
host=read(D/'transport-host-review.json');assert host['host_result']==read(B/'host-review.json')and host['runtime_schema_only']and host['driver_metadata_only']
report=dict(status='ROOT_T1_SELECTED_ABBA_TRANSPORT_FROZEN_READBACK_PASS',name=name,manifest_sha256=manifest_sha,archive_sha256=archive_sha,payload_files=len(m['files']),
 all_original_payloads_verified=len(b['files']),changed_original_files=sorted(changed),runtime_inference_and_comparison_logic_unchanged=True,
 selected_recovery=pins['selected'],lease_pins_sha256=sha(D/'t1-lease-pins.json'),automatic_I15_fallback=False,
 host_replay_carried_and_rerun_by_preparer=True,root_runtime_source_review='v1/v2 exact reverse delta plus complete new lease runtime/inner/operator source reviewed',
 hardware_launched=False,new_policy_qualified=False,root_reproducer_sha256=sha(Path(__file__)))
out=A/(name+'-root-review.json');assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(status=report['status'],name=name,root_review_sha256=sha(out),payload_files=len(m['files']))))
