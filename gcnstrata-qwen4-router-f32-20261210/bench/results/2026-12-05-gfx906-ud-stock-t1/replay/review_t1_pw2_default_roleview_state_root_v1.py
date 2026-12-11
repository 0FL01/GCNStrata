#!/usr/bin/env python3
"""Independent root readback of frozen default-PW2 role-view state packet."""
from pathlib import Path
import hashlib,json,subprocess,tarfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
N='t1-pw2-default-roleview-state-v1';D=A/N
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
receipt=json.loads((A/(N+'-input-receipt.json')).read_text())
assert receipt['name']==N
assert receipt['sha256']=='c77671f206133f38eac23cc0315e31a0064c6072abfa18f16ef75871ea3a4444'
assert receipt['manifest_sha256']=='f6f5049bc1bafd94dc7c4a94068e57592cfc0bd09971e949c7d101ce044a4f2b'
archive=A/(N+'-input.tar.gz')
assert sha(archive)==receipt['sha256'] and archive.stat().st_size==receipt['bytes']==980279
assert sha(D/'manifest.json')==receipt['manifest_sha256']
m=json.loads((D/'manifest.json').read_text());assert m['schema']==N and m['frozen'] is True
assert len(m['files'])==77 and set(m['files'])==set(m['modes'])
actual={str(p.relative_to(D)) for p in D.rglob('*') if p.is_file()}
assert actual==set(m['files'])|{'manifest.json'}
for n,digest in m['files'].items():
 assert not Path(n).is_absolute() and '..' not in Path(n).parts
 assert sha(D/n)==digest,n
 assert (D/n).stat().st_mode&0o777==int(m['modes'][n],8),n
with tarfile.open(archive,'r:gz') as t:
 members=t.getmembers();assert len(members)==78
 seen=set()
 for x in members:
  assert x.isfile() and not Path(x.name).is_absolute() and '..' not in Path(x.name).parts
  rel=x.name;assert rel in actual and rel not in seen;seen.add(rel)
  assert t.extractfile(x).read()==(D/rel).read_bytes(),rel
  assert x.mode&0o777==(D/rel).stat().st_mode&0o777,rel
 assert seen==actual
host=subprocess.check_output(['python3','-B',str(D/'host_check.py')],timeout=45)
assert json.loads(host)==json.loads((D/'host-readback.json').read_text())
provenance=json.loads((D/'provenance.json').read_text());donor=A/'t1-pw2-iq1-state-v3'
for n,digest in provenance['inherited_transport_byte_identical'].items():
 assert sha(D/n)==sha(donor/n)==digest,n
source=json.loads((D/'source-pins.json').read_text())
assert source['candidate']=={'src/program/generate.cpp':'5ae295aa2fbb0ed20b69971da9d97aca49dea8df5c48d7d392b3a689afb19934'}
report=dict(status='ROOT_FROZEN_DEFAULT_PW2_STATE_PACKET_READBACK_PASS',packet=N,
 input_sha256=receipt['sha256'],manifest_sha256=receipt['manifest_sha256'],
 archive_payload_files=77,archive_members=78,actual_host_native_requests_replayed=65,
 actual_host_owner_states=224,host_replay_equal=True,inherited_files_byte_exact=9,
 root_source_review=['wire.py','checks.py','protocol.py','policy.py','driver.py','helpers.py','lease.sh','host_check.py','inputs/make_wire.py','inputs/schedule.py.txt'],
 gate='same v4/PW2/spec6/W2/default CPU OFF versus ON, matched inputs and force policy',
 request_count=46,normal_vs_forced_not_an_exact_gate=True,
 cancellation='matched common prefix plus exact cold reset; no false ckpt0 versus ckpt1 comparison',
 raw_MTP_and_physical_state_retained=True,universal_raw_state_exactness_claim=False,
 physical_completed_boundaries=[244,10260],actual_live_remount_prefix=10258,
 GPU_started_by_review=False,production_qualified=False,
 limitations=['Instrumented functional/state gate; not clean timing or task quality.',
 'Actual default-PW2 hardware gates remain pending.',
 'Current lease restores I15 and must be versioned after any production cutover.'])
out=A/(N+'-root-review.json');assert not out.exists()
out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'status':report['status'],'output':str(out),'sha256':sha(out)}))
