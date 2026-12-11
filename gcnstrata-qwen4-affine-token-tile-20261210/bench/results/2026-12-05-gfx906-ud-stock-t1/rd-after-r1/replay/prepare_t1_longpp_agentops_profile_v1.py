#!/usr/bin/env python3
"""Freeze a canonical R1 long-PP diagnostic; NC-only, no engine/SSH/GPU."""
from pathlib import Path
import ast,difflib,gzip,hashlib,json,os,shutil,subprocess,sys,tarfile,tempfile
A=Path(__file__).resolve().parent
K=A/'t1-known-pp4-native-abba-v3';P=A/'t1-pw2-default-profile-v2';F=A/'t1-longpp-agentops-fixture-v1'
NAME='t1-longpp-agentops-profile-v1';D=A/NAME;W=A/(NAME+'.draft')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def put(n,x):
 p=W/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def cp(root,n,dest=None):
 p=W/(dest or n);p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/n,p)
def write(n,s):
 p=W/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s)
def replace_once(s,a,b):
 assert s.count(a)==1,(a,s.count(a));return s.replace(a,b)
assert not D.exists()and not W.exists()and not(A/(NAME+'-input.tar.gz')).exists()
assert sha(K/'manifest.json')=='887adf05d12fedcd44ab479a17a7d9f0016c06ebd98300c24e541ce1e68bf681'
assert sha(P/'manifest.json')=='db3ad684424fd2eae33b8cec97b78351d1ce8fc76babb407b00b3af385cd0ecc'
# Exact donor manifests are recorded, all their payloads are rehashed before use.
for donor in(K,P,F):
 m=read(donor/'manifest.json')
 for n,pin in m['files'].items():assert sha(donor/n)==pin,(donor.name,n)
assert sha(F/'manifest.json')=='7bca8b549f621abf1cf071904b2590dee79db4759446ec3c06fdd0dac4c56603'
assert sha(F/'prompts.json')=='cdd77eb93938549378f83c07767a5f10414c8ac642c75d377f07f49e0b6a1b10'
W.mkdir()
for n in('baseline_control.py','helpers.py','owned_container.py','protocol.py','env.json','native-args.json',
 'source-pins.json','lease.sh','run-job.sh','t1_lease_runtime.py','t1-lease-pins.json','lease-template.sha256',
 'strata_tokenizer.py','host-fixtures/base-command.json','lease-binding/kit-manifest.json'):
 cp(K,n)
for top in('build','selected','source'):
 for p in (K/top).rglob('*'):
  if p.is_file():cp(K,str(p.relative_to(K)))
for n in('trace_attach.py','trace_file.py','intervals_donor.py','profiler-pins.json'):cp(P,n)
for n in('manifest.json','wire.py','checks.py','driver.py','runtime.py','analyze_trace.py'):cp(P,n,'donor/'+n)
cp(K,'runtime.py','donor/selected-runtime.py')
for p in F.iterdir():
 if p.is_file():cp(F,p.name,'fixture/'+p.name)
cp(K,'source/src/program/generate.cpp','source/src/program/generate.cpp')
raw=P.parent/'t1-pw2-default-profile-v2-raw/run/00-CLEAN'
oldinputs=[json.loads(l)for l in(raw/'inputs.jsonl').read_text().splitlines()if l]
warm={x['tag']:x for x in oldinputs}
cases={'I06':warm['warm-I06']['ids'],'C04':warm['warm-PW2-C04']['ids']}
assert len(cases['I06'])==6144 and cases['C04']==read(K/'prompt-ids.json')['C04']
cases['runconfig-15635']=read(F/'prompts.json')['runconfig-15635']['ids']
assert len(cases['runconfig-15635'])==15635
put('prompt-ids.json',cases)
put('prompt-provenance.json',dict(fixture_manifest_sha256=sha(F/'manifest.json'),
 fresh_recorded_request='fixture/runconfig-15635-request.json',historical_native_input_ids_not_recorded=True,
 warm_input_source=str(raw/'inputs.jsonl'),warm_source_sha256=sha(raw/'inputs.jsonl'),
 cases={k:dict(n=len(v),ids_sha256=hashlib.sha256(json.dumps(v,separators=(',',':')).encode()).hexdigest())for k,v in cases.items()}))
s=(K/'runtime.py').read_text()
s=replace_once(s,"m['schema']=='t1-known-pp4-native-abba-v3'","m['schema']=='"+NAME+"'")
s=replace_once(s,'def command(base,arm):','def native_command(base,arm):')
s+=r'''
def command(base,out):
 cmd,child,proof=native_command(base,'C0')
 assert '--cap-add'not in cmd and '--workdir'not in cmd and '-w'not in cmd
 assert not any('/trace'in x or '/profile-tools'in x for x in cmd)
 cmd[cmd.index('--entrypoint'):cmd.index('--entrypoint')]=[
  '--cap-add','SYS_PTRACE','-w','/trace','-v',str(out)+':/trace',
  '-v',str(D)+':/profile-tools:ro','-e','ROCP_TOOL_ATTACH=1']
 expected=dict(proof['controlled_native_env'],ROCP_TOOL_ATTACH='1')
 assert controls(cmd)==expected
 proof.update(controlled_native_env=expected,external_attach_eligible_both_arms=True,
  profiler_transport=dict(SYS_PTRACE=True,cwd='/trace',same_both_arms=True),
  diagnostic_only=True,clean_arm_has_no_active_profiler=True)
 return cmd,child,proof
'''
# ROCP_TOOL_ATTACH forbidden in the base inference policy, allowed only by the explicit adapter above.
write('runtime.py',s)
s=(P/'wire.py').read_text()
a=s.index(" tool=json.loads((D/'agentops-input.json').read_text())")
b=s.index(' p=None;reader=None;',a)
s=s[:a]+""" pinned=json.loads((D/'prompt-ids.json').read_text())
 assert pinned['I06']==cases['I06']and pinned['C04']==cases['C04']
 assert len(pinned['runconfig-15635'])==15635
 schedule=[pinned['I06'],pinned['C04'],pinned['runconfig-15635'],pinned['C04']]
"""+s[b:]
s=replace_once(s,"assert not any(k in actual for k in rc.FORBIDDEN)and not any(k.startswith('STRATA_STATE_HASH')for k in actual)",
 "assert not any(k in actual for k in rc.FORBIDDEN if k!='ROCP_TOOL_ATTACH')and not any(k.startswith('STRATA_STATE_HASH')for k in actual)")
s=replace_once(s,'for index in range(2,6):gen(checks.PLAN[index],schedule[index])','gen(checks.PLAN[2],schedule[2])')
s=replace_once(s,"gen(checks.PLAN[6],schedule[6]);boundary('AFTER_C04_CONTROL')","gen(checks.PLAN[3],schedule[3]);boundary('AFTER_C04_CONTROL')")
s=replace_once(s,"requests=7,natural_quit=True","requests=4,natural_quit=True")
s=replace_once(s,"'STOCK_V4_PROFILE_NATIVE_PROTOCOL_PASS'","'STOCK_R1_LONGPP_PROFILE_NATIVE_PROTOCOL_PASS'")
write('wire.py',s)
s=(P/'checks.py').read_text()
a=s.index('PLAN=');b=s.index('SLOTS=',a)
s=s[:a]+"""PLAN=[('warm-I06',6144,1,False),('warm-PW2-C04',241,32,False),
 ('cold-actual-runconfig-15635',15635,512,False),('after-C04-512',241,512,False)]
"""+s[b:]
a=s.index('def validate(rows,log):')
s=s[:a]+r'''def validate(rows,log):
 assert [(r['tag'],r['n'],r['cap'],r['ckpt'])for r in rows]==PLAN
 assert all(r['resume']==r['reused']==0 and r['read_n']==r['n']for r in rows)
 assert 'STRATA_UD_T1_CPU_ROLE_VIEW enabled=1 source=mmap_native owners=4 max_view_rows=4 pw=2 spec=6 mtp_max=2'in log
 for marker in('strata known PP4:','STATE_HASH','strata decode GPU stages','HC_N4_','LOOP_OWNER','PP4_SNAPSHOT'):
  assert marker not in log,marker
 assert not re.search(r'(?m)^(FATAL|ERR )',log)
 slot=slots(log);events={}
 for i,r in enumerate(rows):
  assert r['tokens']and len(r['tokens'])<=r['cap']and r['finish']in('stop','length')
  assert all(math.isfinite(r[k])and r[k]>=0 for k in('pp_ms','tg_ms','ttft_ms','wall_ms','decode_emission_ms','drain_tail_ms'))
  events[r['tag']]=dispatch(section(log,r['tag']),True,i>=2)
  pp=r['pp_progress'];assert pp and all(x[1]==r['n']for x in pp)
  assert [x[0]for x in pp]==sorted(set(x[0]for x in pp))and pp[-1][0]==r['n']-1
 assert len(rows[3]['tokens'])==512 and rows[3]['finish']=='length'
 target=rows[2];assert target['chunk']==4096 and target['experts_streamed']>0
 return dict(status='STOCK_R1_LONGPP_COLD_PROTOCOL_DISPATCH_PASS',owner_slots=slot,requests=4,
  target_prompt_tokens=15635,target_actual_output_tokens=len(target['tokens']),
  target_sustained512=len(target['tokens'])==512,target_cold=True,dispatch=events,
  historical_request_fresh_T1_rendered=True,no_T2_snapshot=True,AgentOps_task_quality_claim=False)
'''
write('checks.py',s)
s=(P/'analyze_trace.py').read_text()
s=replace_once(s,"TARGETS=('C04-512','FIRST-actual-tool-append97')","TARGETS=('cold-actual-runconfig-15635',)")
s=replace_once(s,"rows[TARGETS[1]]['times_ns']['DONE']","rows[TARGETS[-1]]['times_ns']['DONE']")
s=replace_once(s,"assert 0<=delta<100000000","assert abs(delta)<100000000")
s=replace_once(s,"# While native is idle after the last append, there are no later GEN/QUIT calls until detach.",
 "# While native is idle after the cold request, there are no later GEN/QUIT calls until detach.")
s=replace_once(s,"'STOCK_V4_PROFILE_TRACE_COVERAGE_AND_INTERVALS_PASS'","'STOCK_R1_LONGPP_TRACE_COVERAGE_AND_INTERVALS_PASS'")
write('analyze_trace.py',s)
s=(P/'driver.py').read_text()
s=replace_once(s,"requests=14,semantic_output_cache_MTP_exact=exact","requests=8,semantic_output_logical_MTP_exact=exact")
s=replace_once(s,"('C04-512','FIRST-actual-tool-append97','after-C04-512')","('cold-actual-runconfig-15635','after-C04-512')")
s=replace_once(s,"actual_I15_restore_owned_by_unchanged_lease=True","actual_selected_T1_restore_owned_by_bound_lease=True")
s=replace_once(s,"'STOCK_V4_PW2_DEFAULT_PROFILE_EXACT_PASS'","'STOCK_R1_LONGPP_PROFILE_LOGICAL_EXACT_PASS'")
s=replace_once(s,"'external observer changed outputs/cache/MTP evidence'","'external observer changed preserved outputs/logical prefix/MTP evidence'")
s=replace_once(s,"# Store trace and timing results before exactness assertion: failed diagnostics remain inspectable.",
 "# Store trace and timing before exactness assertion. Async physical work remains raw, outside logical equality.")
s=replace_once(s,"trace_analysis_sha256=h.sha(b['out']/'trace-analysis.json'),",
 "trace_analysis_sha256=h.sha(b['out']/'trace-analysis.json'),\n   physical_accounting_retained=[{k:r[k]for k in('tag','cache_hits','cache_lookups','ram_blobs','file_blobs','file_MB','offloaded')}for arm in results for r in arm['rows']],")
write('driver.py',s)
write('host_check.py',r'''from pathlib import Path
import ast,json,os,subprocess,sys
import runtime as rc,checks,protocol,helpers as h
D=Path(__file__).resolve().parent
def main():
 for p in D.rglob('*.py'):ast.parse(p.read_bytes(),filename=str(p.relative_to(D)))
 for n in('lease.sh','run-job.sh'):subprocess.run(['sh','-n',str(D/n)],check=True)
 metadata=rc.metadata();kit=json.loads((D/'lease-binding/kit-manifest.json').read_text())
 for n,pin in kit['files'].items():assert h.sha(D/n)==pin
 base=json.loads((D/'host-fixtures/base-command.json').read_text());cmd,child,proof=rc.command(base,Path('/owned/profile/arm'))
 assert not any(k.startswith(rc.PREFIXES)for k in child)
 assert rc.controls(cmd)==proof['controlled_native_env']
 assert rc.controls(cmd)['ROCP_TOOL_ATTACH']=='1'and rc.controls(cmd)['STRATA_KNOWN_PP4']=='0'
 assert cmd[cmd.index('--prefill')+1]=='4096'and '--prefill-pipe'not in cmd and '--no-prefill-borrow'in cmd
 assert cmd[cmd.index('--vram-reserve-mib')+1]=='1600'and cmd[cmd.index('--vram-reserve-later-mib')+1]=='2300'
 assert cmd[cmd.index('--spec')+1]=='6'and cmd[cmd.index('--mtp-max-t')+1]=='2'
 assert not set(rc.controls(cmd))&{'STRATA_IQ_MT_MIN','STRATA_IQ3S_MT1','STRATA_UD_T1_HC_N4_SHORT'}
 assert checks.PLAN==[('warm-I06',6144,1,False),('warm-PW2-C04',241,32,False),('cold-actual-runconfig-15635',15635,512,False),('after-C04-512',241,512,False)]
 prompts=json.loads((D/'prompt-ids.json').read_text());p=json.loads((D/'prompt-provenance.json').read_text())
 import hashlib
 for k,ids in prompts.items():
  assert len(ids)==p['cases'][k]['n']
  assert hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()==p['cases'][k]['ids_sha256']
 assert prompts['runconfig-15635']==json.loads((D/'fixture/prompts.json').read_text())['runconfig-15635']['ids']
 wire=(D/'wire.py').read_text();assert 'for index in range(2,6)'not in wire and 'gen(checks.PLAN[2],schedule[2])'in wire
 assert 'requests=4,natural_quit=True'in wire
 trace=(D/'analyze_trace.py').read_text();assert 'abs(delta)<100000000'in trace and "TARGETS=('cold-actual-runconfig-15635',)"in trace
 return dict(status='NC_LONGPP_PROFILE_SOURCE_COMMAND_FIXTURE_HOST_PASS',metadata=metadata,
  same_canonical_R1_ELF=True,selected_T1_lease_exact=True,all_source_payloads_parse=True,
  four_requests_per_fresh_arm=True,fresh_cold_recorded_AgentOps_request15635=True,
  actual_output_length_not_forced=True,tools_not_executed=True,known_HC_IQ_overrides_off=True,
  args_placement_reserves_unchanged=True,external_profile_only=True,
  physical_accounting_not_logical_equality=True,signed100ms_terminal_trace_fence_preregistered=True,
  GPU_MI50_HTTP_engine_started=False)
if __name__=='__main__':print(json.dumps(main(),indent=2))
''')
write('README_RU.md',"""# Current stock T1 R1: long prefill and sustained decode profile

Two fresh processes CLEAN/TRACED use selected canonical9b506394 / ELF404b, roleON, default CPU2, PW2/spec6/MTPW2, old15944 static placement, ownedPP4096/pipe0, INT8resident32768/configured393216, unchanged1600/2300MiB reserves. HC/KNOWN/routing/internal state and timing profilers are OFF; DECODE_TIMING1 is explicit.

Each process: I06cap1 warm; C04cap32 warm; cold recorded AgentOps runconfig turn11 (15635 IDs), cap512/ckpt0; after-detach C04cap512. Target request was rendered on CPU from an actual current-T1 request using pinned production server/frontend/tokenizer and original serialization. Its reconstructed count matches recorded native DONE15635. Prior raw input IDs were not recorded, so no claim of historical ID byte identity. New complete IDs are frozen and are the clean/traced oracle. This runs no tools and is not task qualification; capped512 is a diagnostic output length, no golden budget is changed. Natural earlier STOP is retained and reported, not padded or ignored.

TRACED attaches the same already-qualified installed profiler60s after warmup. CLEAN is attach-eligible without active tracer. Native policy is identical. Host resources are sampled only at boundaries, not peaks. Request/PP/first-token/DONE timestamps and raw kernels/API/DMA preserve the actual timeline; compute/DMA/control unions are overlapping and not additive savings. No HBM bytes, measured occupancy or complete causal DAG claim. Register/LDS/scratch are dispatch metadata.

The existing terminal trace fence is signed abs(DONE-lastAPI)<100ms: prior root replay proved trailing native counter-copy can occur just after DONE. Full first/last coverage remains required. Per-target missing launch correlations must be reviewed from raw before strong critical-path attribution. No hidden relaxation after observing result.

Logical outputs/input/finish/MTP/prefix/PP must match across CLEAN/TRACED. Physical speculative cache/work counts remain raw and are not an equality gate. Report trace overhead separately, no performance improvement claim. No new runtime kernels or numerical changes.

Bound selected-T1 lease kitv2 is byte-exact, exclusive GPU lock and idle/KFD/auth/current identity/owned cleanup are required; recovery restores selected9b/404b. I15 is immutable assets only, never automatic fallback. Every payload/source/build/all9libraries/ELF is pinned and checked. Root/independent review before launch.
""")
put('donor-provenance.json',dict(manifests={p.name:sha(p/'manifest.json')for p in(K,P,F)},
 trace_attach_source_sha256=sha(P/'trace_attach.py'),canonical_selected_source=K.name,
 logical_trace_oracle_predeclared=True,no_model_or_kernel_change=True,no_hardware_started=True,
 known_input_root_review_sha256=sha(A/'t1-known-pp4-native-abba-v3-root-review.json'),
 signed_tail_prior_root_analysis_sha256=sha(A/'t1-pw2-default-profile-v2-root-analysis.json')))
cp(A,Path(__file__).name,'inputs/prepare.py')
result=subprocess.run([sys.executable,'-B',str(W/'host_check.py')],capture_output=True,text=True,timeout=60)
assert result.returncode==0,(result.stdout,result.stderr)
host=json.loads(result.stdout);put('host-review.json',host)
files={str(p.relative_to(W)):sha(p)for p in sorted(W.rglob('*'))if p.is_file()}
modes={str(p.relative_to(W)):oct(p.stat().st_mode&0o777)for p in sorted(W.rglob('*'))if p.is_file()}
put('manifest.json',dict(schema=NAME,frozen=True,files=files,modes=modes))
W.rename(D)
archive=A/(NAME+'-input.tar.gz')
with archive.open('wb')as f,gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0)as gz,tarfile.open(fileobj=gz,mode='w')as t:
 for p in sorted(D.rglob('*')):
  if p.is_file():assert not p.is_symlink();t.add(p,arcname=str(p.relative_to(D)),recursive=False)
normalized=[]
with tempfile.TemporaryDirectory(prefix=NAME+'-readback-',dir=A)as temp:
 root=Path(temp)
 with tarfile.open(archive,'r:gz')as t:
  for x in t:
   assert x.isfile()and not Path(x.name).is_absolute()and '..'not in Path(x.name).parts
  t.extractall(root,filter='data')
 r=subprocess.run([sys.executable,'-B',str(root/'host_check.py')],capture_output=True,text=True,timeout=60)
 assert r.returncode==0 and json.loads(r.stdout)==host,(r.stdout,r.stderr)
 for p in D.rglob('*'):
  if p.is_file():
   n=str(p.relative_to(D));assert sha(root/n)==sha(p)
   if (root/n).stat().st_mode&0o777!=p.stat().st_mode&0o777:normalized.append(n)
 r=subprocess.run([sys.executable,'-B','-c','import runtime; runtime.frozen(); runtime.metadata()'],cwd=root,capture_output=True,text=True,timeout=30)
 assert r.returncode==0,(r.stdout,r.stderr)
receipt=dict(name=NAME,sha256=sha(archive),bytes=archive.stat().st_size,files=len(files),tar_members=len(files)+1,
 manifest_sha256=sha(D/'manifest.json'),host_status=host['status'],hardware_started=False,root_review_before_lease=True,
 selected_T1_recovery=True,fresh_native_processes=2,requests=8,external_profile_ms=60000)
(A/(NAME+'-input-receipt.json')).write_text(json.dumps(receipt,indent=2)+'\n')
(A/(NAME+'-frozen-readback.json')).write_text(json.dumps(dict(**receipt,data_filter_host_equal=True,
 staged_frozen_and_metadata_pass=True,normalized_mode_files=normalized,temporary_removed=True),indent=2)+'\n')
print(json.dumps(receipt))

