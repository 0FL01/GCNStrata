#!/usr/bin/env python3
from pathlib import Path
import ast,hashlib,json,sys,tarfile
A=Path(__file__).resolve().parent;N='t1-longpp-agentops-profile-v1';D=A/N
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
assert not sys.flags.optimize
receipt=read(A/(N+'-input-receipt.json'));m=read(D/'manifest.json');archive=A/(N+'-input.tar.gz')
assert sha(archive)==receipt['sha256']=='18ac14ba1688adf34445fa92ae741a63e874a4e55fbd18b8138b7969fe31b4f9'
assert archive.stat().st_size==receipt['bytes']==1255608
assert sha(D/'manifest.json')==receipt['manifest_sha256']=='5b12e16b9ed39dbe06d1ac7da3d9f696ced200356d614b1ccf11206b35600480'
assert len(m['files'])==60
for n,pin in m['files'].items():
 p=D/n;assert p.is_file()and not p.is_symlink()and sha(p)==pin
 assert oct(p.stat().st_mode&0o777)==m['modes'][n]
assert {str(p.relative_to(D))for p in D.rglob('*')if p.is_file()}==set(m['files'])|{'manifest.json'}
seen=set()
with tarfile.open(archive,'r:gz')as t:
 for f in t:
  assert f.isfile()and not Path(f.name).is_absolute()and '..'not in Path(f.name).parts and f.name not in seen;seen.add(f.name)
  assert t.extractfile(f).read()==(D/f.name).read_bytes()
assert len(seen)==61
ind=read(A/(N+'-independent-review.json'))
assert sha(A/(N+'-independent-review.json'))=='543bc159f8270ea9805fb5163abb5ead189b004784a0e0d0d9a51ea92f2611bd'
assert ind['input_sha256']==receipt['sha256']and ind['manifest_sha256']==sha(D/'manifest.json')and not ind['blockers']
assert ind['all_payloads_archive_and_actual_data_filter_staging_exact']and ind['temporary_staging_removed']
assert ind['selected_T1_lease_kit_files_exact']==4 and ind['tracer_transport_byte_exact_to_prior_profile']
sys.path.insert(0,str(D));import runtime,host_check,checks
runtime.frozen();runtime.metadata()
assert json.loads(json.dumps(host_check.main()))==read(D/'host-review.json')
for n in('trace_attach.py','trace_file.py','intervals_donor.py','profiler-pins.json'):
 assert sha(D/n)==sha(A/'t1-pw2-default-profile-v2'/n),n
for n in('lease.sh','t1_lease_runtime.py','t1-lease-pins.json','lease-template.sha256'):
 assert sha(D/n)==sha(A/'t1-selected-pw2-lease-r1-v2'/n),n
assert runtime.ELF=='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
assert checks.PLAN[2]==('cold-actual-runconfig-15635',15635,512,False)
ids=read(D/'prompt-ids.json')['runconfig-15635']
assert hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()=='678608227714a43286ca1bcd85ed7db716247c503873a489cce74e4d77a7bebe'
assert ids==read(D/'fixture/prompts.json')['runconfig-15635']['ids']
trace=(D/'analyze_trace.py').read_text();assert 'abs(delta)<100000000'in trace and 'TARGETS[-1]'in trace
assert "assert {x[3]for x in full['kernels']}==set(agents)"in trace
report=dict(status='ROOT_T1_LONGPP_SOURCE_FIXTURE_TRANSPORT_REVIEW_PASS',packet=N,input_sha256=receipt['sha256'],
 manifest_sha256=sha(D/'manifest.json'),payload_files=60,tar_members=61,
 independent_review_sha256=sha(A/(N+'-independent-review.json')),host_replayed=True,
 target_prompt_tokens=15635,target_output_cap=512,expected_PP=[4096,8192,12288,15634],
 expected_chunk=4096,original_request_current_T1=True,historical_input_ID_equality_claim=False,
 fresh_rendered_IDs_frozen=True,native_diagnostic_sampler_not_HTTP_task_sampler=True,
 unchanged_canonical_R1_ELF_and_placement_and_reserves=True,matched_CLEAN_TRACED_policy=True,
 profile_transport_byte_exact_to_previous_profile=True,selected_T1_recovery_bound=True,
 signed_terminal_fence_preregistered=True,trace_correlations_and_intervals_need_actual_replay=True,
 no_quality_or_speedup_or_HBM_or_full_DAG_claim=True,GPU_launched=False,frozen_files_changed=False)
out=A/(N+'-root-review.json');assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(status=report['status'],output=str(out),sha256=sha(out))))

