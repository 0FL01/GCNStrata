#!/usr/bin/env python3
"""Read-only NC review of the frozen HC state gate. Never execute hardware."""
from pathlib import Path
import argparse,ast,collections,hashlib,json,subprocess,sys,tarfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
NAME='t1-hc-short-default-pw2-state-v1';D=A/NAME
MANIFEST='44f1480f4bf977aab396a3828e4bc18a00de49b59b2564c3cea75ab5fad265f7'
ARCHIVE='e0c882fc84d0d2581209a6a71416e48c12c14fe822e072bc05f5e262f54192bf'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def records(p):return[json.loads(s)for s in Path(p).read_text().splitlines()if s]
def function(path,name):
 t=ast.parse(path.read_bytes());return ast.dump(next(n for n in t.body if isinstance(n,ast.FunctionDef)and n.name==name),include_attributes=False)
def main():
 assert sha(D/'manifest.json')==MANIFEST;m=read(D/'manifest.json');assert m['frozen']and m['schema']==NAME
 assert len(m['files'])==53
 for n,pin in m['files'].items():
  p=D/n;assert not Path(n).is_absolute()and '..'not in Path(n).parts and not p.is_symlink()and sha(p)==pin,n
  if 'modes'in m:assert oct(p.stat().st_mode&0o777)==m['modes'][n],n
  if p.suffix=='.py':ast.parse(p.read_bytes(),filename=n)
 archive=A/(NAME+'-input.tar.gz');r=read(A/(NAME+'-input-receipt.json'))
 assert r['name']==NAME and r['sha256']==sha(archive)==ARCHIVE and r['manifest_sha256']==MANIFEST
 assert archive.stat().st_size==r['bytes']==886141
 seen=set()
 with tarfile.open(archive,'r:gz')as t:
  for member in t:
   assert member.isfile()and member.name not in seen;seen.add(member.name)
   assert not Path(member.name).is_absolute()and '..'not in Path(member.name).parts
   p=D/member.name;assert t.extractfile(member).read()==p.read_bytes()and member.mode==p.stat().st_mode&0o777
 assert seen==set(m['files'])|{'manifest.json'}and len(seen)==54
 provenance=read(D/'provenance.json')
 for n,pin in provenance['copied'].items():
  assert sha(D/n)==sha(Path(pin['source']))==pin['sha256'],n
 kit=read(D/'lease-binding/kit-manifest.json');assert len(kit['files'])==4
 for n,pin in kit['files'].items():assert sha(D/n)==sha(A/'t1-selected-pw2-lease-r1-v2'/n)==pin,n
 pins=read(D/'v5-source-pins.json')
 for n,pin in pins['runtime_sources'].items():assert sha(D/'source-v5'/n)==pin,n
 b4=read(D/'build-v4/build-receipt.json');b5=read(D/'build-v5/build-receipt.json')
 assert b4['ELF']=='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
 assert b4['commit']=='9b506394674ac6165c06005c78295221365a50fa'
 assert b5['ELF']=='322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188'
 assert b5['only_prefill_library_changed']and b5['existing_N4_kernel_object_byte_identical']
 assert b5['N4_kernel_object_sha256']==pins['N4_kernel_object']=='191849b285842c17dd3539a8a106e97e25aa9665dc47802daba1625f8fa64c8c'
 for n in('libstrata_engine.a','libstrata_kernels.a','libstrata_spec.a'):assert b4['libraries'][n]==b5['libraries'][n]
 assert b4['libraries']['libstrata_prefill.a']!=b5['libraries']['libstrata_prefill.a']
 for version,b in(('v4',b4),('v5',b5)):assert sha(D/('build-'+version)/'source-receipt.json')==b['source_receipt_sha256']
 result=subprocess.run([sys.executable,'-B',str(D/'host_check.py')],capture_output=True,text=True,check=True,timeout=60)
 host=json.loads(result.stdout);assert host==read(D/'host-review.json')
 assert host['actual_default_PW2_requests_replayed']==23 and host['all_three_commands_role_ON_PW2_default_CPU']
 sys.path.insert(0,str(D));import policy,checks,driver
 driver.metadata() # Local pinned JSON only; preflight/main never called.
 assert policy.ARMS==('B0','C0','N1')and policy.ELFS=={'B0':b4['ELF'],'C0':b5['ELF'],'N1':b5['ELF']}
 assert policy.COMMITTED==('L','gdn','ple','tail','pooled','kv','dead','ple_prev')
 assert policy.RAW_OWNER==('block_pos','residual')and policy.RAW_STATE==('mtp','stale','pooled_full')
 for fn in('state','state_diff'):assert function(D/'checks.py',fn)==function(D/'state-donor/checks.py',fn)
 old=(D/'state-donor/checks.py').read_text().split('def compare(a,b):',1)[1]
 assert(D/'checks.py').read_text().split('def compare(a,b):',1)[1]==old.replace('matched role OFF/ON actual inputs differ','matched B0/C0/N1 actual inputs differ')
 old=(D/'state-donor/wire.py').read_text().split("   gen('warm-I06'",1)[1].split("   send('QUIT')",1)[0]
 new=(D/'wire.py').read_text().split("   gen('warm-I06'",1)[1].split("   send('QUIT')",1)[0]
 assert new==old.replace('matched role-OFF forced request','matched v4 B0 forced request')
 wire=(D/'wire.py').read_text();main=(D/'driver.py').read_text();check=(D/'checks.py').read_text()
 for s in("if arm!='B0':", "str(root/'00-B0/00-T1/requests.jsonl')", "str(root/'00-B0/00-T1/inputs.jsonl')", "T1_ROLE='1',T1_PW='2'"):
  assert s in main,s
 for s in("if os.environ['T1_ARM']!='B0':", "assert reference_inputs[tag]==incoming", "assert 'T1_REFERENCE_REQUESTS'not in os.environ", "for key in policy.MATCHED_KEYS:"):
  assert s in wire,s
 assert "env={k:v for k,v in os.environ.items()if not k.startswith('T1_')}"in main
 # Source admission uses the same actual T as the ordinary batched PP cut.
 gen=(D/'source-v5/src/program/generate.cpp').read_text();prefill=(D/'source-v5/src/prefill/prefill.cpp').read_text();hc=(D/'source-v5/src/prefill/hc_bf16_n4.hpp').read_text()
 for s in('!t1_view || !o.no_prefill_borrow || o.prefill_auto || o.prefill_chunk != 4096', 'sp.prepare_hc_bf16_n4(err, t1_hc_short)'):
  assert s in gen,s
 for s in('constexpr int64_t cuts[5] = {0, 10, 23, 36, 48};','m.T_max != 4096 || m.T != 4096',
           'uint64_t(m.T)*LR*sizeof(float),m.T,T,','const bool cs_ok = !m.cs || cudaStreamSynchronize(m.cs)',
           'const bool copy_ok = !m.copy || cudaStreamSynchronize(m.copy)','const bool kv_ok = !m.kv_copy || cudaStreamSynchronize(m.kv_copy)'):
  assert s in prefill,s
 assert 't>=1 && t<=512'in hc and 'counts[t>=1 && t<=512 ? size_t(t) : 0]'in hc
 raw=D/'host-fixtures/current-PW2/00-T1';rows=records(raw/'requests.jsonl');inputs=records(raw/'inputs.jsonl')
 hist=collections.Counter();proof=[]
 for row,inp in zip(rows,inputs):
  before=row['resume'];parts=[]
  for after,total in row['pp_progress']:
   n=after-before;assert total==row['n'];parts.append(n)
   if 64<n<=512:hist[n]+=1
   before=after
  proof.append(dict(tag=row['tag'],ckpt=row['ckpt'],resume=row['resume'],PP_parts=parts,finish=row['finish'],cap=row['cap']))
 assert dict(hist)=={234:7,184:3,398:1,240:1}
 assert "hc['actual_short_T']==[184,240,404]"in check and 'HC_short_T=[184,240,404]'in main
 assert "sys.path.insert(0,str(R/'source-r0/tools'))"in wire
 assert 'source-r0/tools'not in main
 assert sha(D/'source-v5/tools/strata_tokenizer.py')=='ff86bd9e236ecd70a471af4b2b0ab32d15b481dedba2e870fcaf538520cd97a0'
 return dict(status='INDEPENDENT_HC_DEFAULT_PW2_STATE_V1_BLOCKED_BEFORE_GPU',packet=NAME,
  manifest_sha256=MANIFEST,input_sha256=ARCHIVE,input_bytes=886141,verified_payloads=53,tar_members=54,
  all_copied_provenance_sources_exact=True,all_four_selected_T1_lease_files_exact=True,
  host_checker_reexecuted_exact=True,host_checker_scope='B0 current role-ON state raw replay; no actual new HC T coverage',
  blockers=[dict(kind='actual_HC_dispatch_observer_wrong',file='checks.py:85; driver.py:81; README_RU.md:17',
   frozen_expected=[184,240,404],source_and_actual_fixture_expected=[184,234,240,398],
   actual_PP_short_histogram=dict(hist),proof=proof,
   reason='ckpt=True splits C04 into234+6 and append405 into398+6; ShortState receives actual T without padding to240/404.',
   resolution='Versioned observer/schema/metadata only. Keep the23 request schedule, ckpt flags, IDs, budgets and state oracle exact.'),
   dict(kind='inherited_unpinned_import_closure_gap',file='wire.py:66-68',
    actual_dependency='/home/radneon/strata-rd/ud-loopfast-20261203/source-r0/tools/strata_tokenizer.py',
    checked_dependency='source-v5/tools/strata_tokenizer.py at v5 source directory',
    pinned_tokenizer_sha256='ff86bd9e236ecd70a471af4b2b0ab32d15b481dedba2e870fcaf538520cd97a0',
    actual_remote_difference_demonstrated=False,
    resolution="Use the already frozen D/'source-v5/tools' import or explicitly pin the actual R/source-r0 file before importing; no tokenizer bytes or workload changes required.")],
  passed_source_review=dict(ELF_bridge=policy.ELFS,canonical_v4_commit=b4['commit'],N4_kernel_object=b5['N4_kernel_object_sha256'],
   same_role_ON_PW2_spec6_W2_default_CPU_static_placement=True,previous_state_scope_preserved=True,
   unchanged_schedule_requests_per_arm=23,unchanged_matched_non_cancel_requests=21,force_miss_policy_matched_across_B0_C0_N1=True,
   normal_vs_forced_not_an_exact_gate=True,current_B0_inputs_and_outputs_authoritative=True,
   B0_reference_env_scrubbed_and_C0_N1_same_B0_files=True,
   no_IQ1_or_T2_trajectory_oracle=True,state_owner_schema_new_fields_fail_closed=True,
   completed_boundaries_L244_L10260_and_snapshot_L10259_preserved=True,
   actual_four_owner_snapshot_MTP_readbacks_required=True,STOP_decode_PP_reset64K_and256K_preserved=True,
   T1_HC_admission_owned_fixed4K_four_owners_BF16_no_loan_peer_helper=True,
   all_owner_future_and_compute_copy_KV_stream_drain_includes_error_unwind=True,
   runtime_frozen_hash_guards_accept_staged_data_filter_modes=True),
  source_points=dict(admission='generate.cpp:9852-9914,12678-12684',prepare='prefill.cpp:1596-1628',
   actual_T='prefill.cpp:3531-3548; hc_bf16_n4.hpp:243-264',drain='prefill.cpp:5544-5573,5646-5650',
   canonical_runtime_files=pins['runtime_sources']),
  documentation_note='README line14 mentions dead spare separately; actual policy.COMMITTED still requires dead equality. Do not waive it.',
  source_frozen_v1_modified=False,hardware_GPU_MI50_HTTP_build_or_model_called=False,
  performance_state_or_AgentOps_qualification_claim=False)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--write',action='store_true');args=parser.parse_args();report=main()
 if args.write:
  path=A/(NAME+'-independent-review.json');data=(json.dumps(report,indent=2,sort_keys=True)+'\n').encode()
  if path.exists():assert path.read_bytes()==data
  else:
   with path.open('xb')as f:f.write(data)
 print(json.dumps({k:report[k]for k in('status','manifest_sha256','verified_payloads','tar_members','source_frozen_v1_modified','hardware_GPU_MI50_HTTP_build_or_model_called')}))
