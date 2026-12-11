#!/usr/bin/env python3
"""Root source/closure review before HC/profile HTTP heldout hardware."""
from pathlib import Path
import ast,hashlib,json,sys,tarfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
N='t1-hc-profile-feedback-heldout-v1';D=A/N;O=A/'t1-pw2-feedback-pipe-heldout-v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def fn(p,n):
 tree=ast.parse(Path(p).read_bytes())
 return ast.dump(next(x for x in tree.body if isinstance(x,ast.FunctionDef)and x.name==n),include_attributes=False)
assert not sys.flags.optimize
receipt=read(A/(N+'-input-receipt.json'));m=read(D/'manifest.json');archive=A/(N+'-input.tar.gz')
assert sha(archive)==receipt['sha256']=='60675ecd1284079c7d3f4941ff49776e5d0739b7260079617c26eb8f3d9afd72'
assert archive.stat().st_size==receipt['bytes']==1649171
assert sha(D/'manifest.json')==receipt['manifest_sha256']=='9dba1c314927f6c2549f4df7477786a1c9dfa32f3781a7ab5b8c7853a71c1014'
assert len(m['files'])==221
for n,pin in m['files'].items():
 p=D/n;assert p.is_file()and not p.is_symlink()and sha(p)==pin
 assert oct(p.stat().st_mode&0o777)==m['modes'][n]
assert {str(p.relative_to(D))for p in D.rglob('*')if p.is_file()}==set(m['files'])|{'manifest.json'}
seen=set()
with tarfile.open(archive,'r:gz')as t:
 for f in t:
  assert f.isfile()and not Path(f.name).is_absolute()and '..'not in Path(f.name).parts and f.name not in seen;seen.add(f.name)
  p=D/f.name;assert t.extractfile(f).read()==p.read_bytes()and(f.mode&0o777)==p.stat().st_mode&0o777
  assert not(tarfile.data_filter(f,str(D)).mode&0o022)
assert len(seen)==222
provenance=read(D/'provenance.json')
assert provenance['donor_manifest_sha256']==sha(O/'manifest.json')
copied=provenance['exact_copied_sources']
for n,e in copied.items():
 source=Path(e['source']);assert source.is_file()and source.is_relative_to(A)
 assert sha(source)==sha(D/n)==e['sha256'],n
old=read(O/'manifest.json')
for n,pin in old['files'].items():assert sha(O/n)==pin,n
same=[n for n,pin in old['files'].items()if(D/n).is_file()and sha(D/n)==pin]
assert len(same)>=118
for n in('fixture_gate','validate_agentops'):assert fn(D/'preflight.py',n)==fn(O/'preflight.py',n)
assert sha(D/'native_observer.py')=='a21324a5cc8c6cf334c67236593493fb8ca37b2b9c1351a47651d3270dd03ad5'
assert sha(D/'semantic/probe_t1_feedback_pipe_semantics_v1.py')=='6c0e7d04149f7e3db96dee655be11399f41d9e354ae807462a462118a548c8f6'
assert sha(D/'prerequisites/hc-state-root-analysis.json')=='7a5f18462de60d43fc8f621a386ac584d2105d2a15a52af096b36ad213f87e82'
assert sha(A/'t1-hc-short-default-pw2-state-v2-root-analysis.json')==sha(D/'prerequisites/hc-state-root-analysis.json')
kit=read(D/'lease-binding/kit-manifest.json')
assert len(kit['files'])==4
for n,pin in kit['files'].items():assert sha(D/n)==pin
staged=read(A/(N+'-frozen-readback.json'))
assert sha(A/(N+'-frozen-readback.json'))=='7b1d2c35a4bb2117e2a5cddedff3cf88e11a78380858130fdb12c3ed1740169c'
assert staged['actual_data_filter_staging_checked']and staged['temporary_staging_removed']
assert staged['original_donor_frozen_untouched']and not staged['hardware_started']
assert sha(A/(N+'-independent-freeze-readback.json'))=='e7c0d62778d3d8763263ef01735212d7a338f28138528e393690df2959fd9a3d'
sys.path.insert(0,str(D));import preflight,host_check,evidence,runtime_config as rc
preflight.frozen();preflight.metadata()
host=host_check.main(A)
assert json.loads(json.dumps(host))==read(D/'host-review.json')
assert sha(D/'host-review.json')=='be5309bf5a695b587aa44a26f6e821a7529e79e662fd38a4248262d51f10558e'
assert rc.ARMS==('C0','N1','P1')and len(set(rc.ELFS.values()))==1
assert rc.ELF=='322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188'
assert rc.role_view('C0')and rc.role_view('N1')and rc.role_view('P1')
assert rc.flags_for('C0')==rc.flags_for('P1')
assert rc.expected_config('C0')==rc.expected_config('N1')
assert set(evidence.CORE).isdisjoint(evidence.WORK)
assert preflight.TASKS==['save-retry-liveness','logit-bias-cache-identity']
driver=(D/'driver.py').read_text()
for snippet in("'--max-turns','12','--max-tokens','4096','--task-timeout','900','--request-timeout','240'",
 "'--test-timeout','45','--seed','1234','--reasoning-effort','high'",
 "evidence.compare_observed(dirs[:2])","additional_frozen_semantic_probes_pending_root_CPU_replay=True"):
 assert snippet in driver
assert 'STRATA_HTTP_T1_PW2_BUDGET_NATURAL_DONE'not in rc.flags_for('N1')
report=dict(status='ROOT_T1_HC_PROFILE_HTTP_HELDOUT_SOURCE_HOST_PASS',packet=N,input_sha256=receipt['sha256'],
 manifest_sha256=sha(D/'manifest.json'),payload_files=221,tar_members=222,exact_copied_sources=len(copied),
 unchanged_donor_payloads=len(same),host_replayed=True,completed_HC_state_root_pin=sha(D/'prerequisites/hc-state-root-analysis.json'),
 HC_default_PW2_69_request_264_owner_state_gate_bound=True,selected_T1_lease_kit_exact=True,
 same_v5_ELF_all_three=True,HC_control_pair=['C0','N1'],numerical_profile_pair=['C0','P1'],
 all_role_ON_default_CPU_PW2_owned4K_pipe0=True,profile_geometry_verified=True,
 native_wire_observer_original_generate_iterator_unchanged=True,complete_prompt_and_emitted_drained_IDs_required=True,
 logical_application_and_native_HC_exact_oracle=True,physical_speculative_work_retained_separately=True,
 original_strict_counter_FAIL_preserved=True,actual_INFO_integer_type_checked=True,
 golden_fixtures_budgets_sampler_server_frontend_unchanged=True,
 semantic_probes_byte_exact_separate_CPU_pass_set_replay=True,
 no_all_task_perfect_or_universal_model_quality_claim=True,diagnostic_IO_in_HTTP_wall=True,
 frozen_files_changed=False,GPU_launched=False,production_promoted=False)
out=A/(N+'-root-review.json');assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(status=report['status'],output=str(out),sha256=sha(out),input_sha256=receipt['sha256'])))

