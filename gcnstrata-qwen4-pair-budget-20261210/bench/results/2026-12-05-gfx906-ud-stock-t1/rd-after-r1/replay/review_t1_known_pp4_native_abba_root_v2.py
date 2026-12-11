#!/usr/bin/env python3
"""Root verify exact v1->v2 staging fix, preserving the already reviewed inference."""
from pathlib import Path
import hashlib,json,sys,tarfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
OLD=A/'t1-known-pp4-native-abba-v1';N='t1-known-pp4-native-abba-v2';D=A/N
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
assert not sys.flags.optimize
assert sha(A/'t1-known-pp4-native-abba-v1-root-review.json')=='25db1f84eec072a05d0e64dc5c4bc80a80436be092bdeecd45d4ebf136344562'
assert sha(OLD/'manifest.json')=='b6a41de74009a36961664edf41669263010ed42899c31ce280f04844d03be763'
receipt=read(A/(N+'-input-receipt.json'));archive=A/(N+'-input.tar.gz');m=read(D/'manifest.json');old=read(OLD/'manifest.json')
assert sha(archive)==receipt['sha256']=='f91aaf0ee4c9a97f1e779329b311784cb1d3daec2f8777518b15fe393d62f131'
assert archive.stat().st_size==receipt['bytes']==1242388
assert sha(D/'manifest.json')==receipt['manifest_sha256']=='462103b4d5d5c0df6d85abe3e82247ddf76e6d16ee48420043c43d4cb146b3d3'
assert len(m['files'])==64
for root,manifest in((D,m),(OLD,old)):
 for n,pin in manifest['files'].items():assert sha(root/n)==pin and oct((root/n).stat().st_mode&0o777)==manifest['modes'][n]
assert {str(p.relative_to(D))for p in D.rglob('*')if p.is_file()}==set(m['files'])|{'manifest.json'}
seen=set();normalized=[]
with tarfile.open(archive,'r:gz')as t:
 for f in t:
  assert f.isfile()and not Path(f.name).is_absolute()and '..'not in Path(f.name).parts and f.name not in seen;seen.add(f.name)
  p=D/f.name;assert t.extractfile(f).read()==p.read_bytes()and(f.mode&0o777)==(p.stat().st_mode&0o777)
  filtered=tarfile.data_filter(f,str(D))
  assert filtered.mode&0o022==0
  if filtered.mode!=f.mode:normalized.append(f.name)
assert len(seen)==65
before=(OLD/'runtime.py').read_text();expected=before.replace("m['schema']=='t1-known-pp4-native-abba-v1'","m['schema']=='t1-known-pp4-native-abba-v2'")
assert expected!=before
a="  assert h.sha(D/n)==pin and oct((D/n).stat().st_mode&0o777)==m['modes'][n],n"
b="  # The unchanged launcher applies data_filter; NC input modes are not deployment modes.\n  assert h.sha(D/n)==pin,n"
assert expected.count(a)==1;expected=expected.replace(a,b)
assert (D/'runtime.py').read_text()==expected
changed={n for n in old['files']if sha(D/n)!=sha(OLD/n)}
assert changed=={'runtime.py','README_RU.md','source-review.json','donor-provenance.json'}
assert len(set(old['files'])-changed)==51
for n in('driver.py','wire.py','checks.py','protocol.py','host_check.py','native-args.json','env.json',
 'lease.sh','t1_lease_runtime.py','t1-lease-pins.json','lease-template.sha256'):
 assert sha(D/n)==sha(OLD/n),n
assert sha(A/'launch_t1_packet.py')=='453d493c78a7dc115ac25dc4a095c8e141179ab252eb13a01bb4c6be97163719'
readback=read(A/(N+'-frozen-readback.json'))
assert sha(A/(N+'-frozen-readback.json'))=='13e3bdee382a3dc0b442e53e9b4c7e5c963a25705399db00112da084252842ff'
assert readback['staged_host_result_equal']and readback['temporary_staged_directory_removed']
assert set(readback['actual_data_filter_transformation'])==set(normalized)
sys.path.insert(0,str(D));import runtime,host_check
runtime.frozen();runtime.metadata()
assert json.loads(json.dumps(host_check.main()))==read(D/'host-review.json')
report=dict(status='ROOT_KNOWN_PP4_V2_EXACT_STAGING_FIX_HOST_PASS',packet=N,input_sha256=receipt['sha256'],
 manifest_sha256=sha(D/'manifest.json'),payload_files=64,tar_members=65,unchanged_v1_payloads=51,
 exact_two_runtime_edits_verified=True,only_envelope_mode_admission_changed=True,
 unchanged_native_commands_workloads_oracles_and_lease=True,path_symlink_hash_guards_preserved=True,
 canonical_source_modes_still_checked=True,source_review_v1_sha256=sha(A/'t1-known-pp4-native-abba-v1-root-review.json'),
 v1_mode_blocker_preserved=True,actual_data_filter_source_and_receipt_verified=True,
 staged_mode_normalized_files=len(normalized),host_replay_equal=True,GPU_launched=False,
 inference_state_AgentOps_256K_qualification=False)
out=A/(N+'-root-review.json');assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(status=report['status'],output=str(out),sha256=sha(out),input_sha256=receipt['sha256'])))

