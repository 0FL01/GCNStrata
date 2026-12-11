#!/usr/bin/env python3
"""Preserve original failed KNOWN control and replay its actual cache selection."""
from pathlib import Path
import hashlib,json,sys,tarfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
G=Path('/home/opencode/ai/GCNStrata-ud-loopfast-20261204')
N='t1-known-pp4-native-abba-v2';D=A/N;RAW=A/(N+'-raw')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(s)for s in Path(p).read_text().splitlines()if s]
receipt=read(A/(N+'-archive-receipt.json'));archive=A/(N+'-receipts.tar.gz')
assert sha(archive)==receipt['sha256']=='8f1e6e0225dee78027680b43c1ba8ca6dcb62840f18fd9ef8c305a8a69a235b4'
assert archive.stat().st_size==receipt['bytes']==1317300 and receipt['files']==113
assert receipt['job_exit']==receipt['lease_exit']=='1'
raw={}
with tarfile.open(archive,'r:gz')as t:
 for f in t:
  assert f.isfile()and not Path(f.name).is_absolute()and '..'not in Path(f.name).parts and f.name not in raw
  b=t.extractfile(f).read();pin=hashlib.sha256(b).hexdigest();assert sha(RAW/f.name)==pin;raw[f.name]=pin
assert len(raw)==113 and {str(p.relative_to(RAW))for p in RAW.rglob('*')if p.is_file()}==set(raw)
h=RAW/'harness';run=RAW/'run';w=run/'00-C0/00-T1'
assert sha(h/'manifest.json')==sha(D/'manifest.json')=='462103b4d5d5c0df6d85abe3e82247ddf76e6d16ee48420043c43d4cb146b3d3'
for n,pin in read(D/'manifest.json')['files'].items():assert sha(h/n)==sha(D/n)==pin
assert sorted(p.name for p in run.iterdir()if p.is_dir())==['00-C0']
sys.path.insert(0,str(D));import protocol,checks,runtime
wire=rows(w/'protocol.jsonl');native=rows(w/'requests.jsonl');inputs=rows(w/'inputs.jsonl')
assert len(native)==7 and len(inputs)==8
actual_env=read(w/'runtime-environment.json');assert actual_env['controlled']['STRATA_KNOWN_PP4']=='0'
assert read(w/'identity.json')['elf']==runtime.ELF
parsed=[]
for j,inp in enumerate(inputs):
 assert inp['tag']==checks.PLAN[j][0]
 events=[x for x in wire if x['tag']==inp['tag']];it=iter(events)
 def take():
  x=next(it);return x['t'],x['line'].split()
 value=protocol.receive(take,inp['n'],inp['cap']);assert list(it)==[]
 if j<7:
  for k,v in value.items():
   if k not in('first_monotonic','last_monotonic','done_monotonic'):assert native[j][k]==v,(j,k)
 parsed.append(value)
last=parsed[-1]
assert last['resume']==last['reused']==6839 and last['read_n']==5
assert last['pp_progress']==[[6843,6844]]and last['chunk']==last['experts_streamed']==0
assert checks.RESUME[-1]==6747 and inputs[-1]['n']==6844 and inputs[-1]['cap']==128
assert native[-1]['tag']=='agentops-prime6747'and native[-1]['n']==6747
assert native[4]['resume']==6812 and native[4]['read_n']==32 and native[4]['chunk']==native[4]['experts_streamed']==0
assert native[4]['pp_progress']==[[6839,6844],[6843,6844]]
failure=read(w/'failure.json');outer=read(run/'failure.json')
assert failure['error']=='AssertionError()'and "row['resume']==checks.RESUME[index]"in failure['traceback']
assert failure['completed']==[x[0]for x in checks.PLAN[:-1]]and outer['completed']==[]
log=(w/'engine.log').read_text();assert 'strata known PP4:'not in log
part=log.split('T1_REQUEST_START FIRST-actual-tool-append97\n',1)[1]
assert 'conversation cache: parked 6747 tokens'in part and 'conversation cache: restored 6839 tokens (checkpoint)'in part
assert not(w/'protocol-pass.json').exists()
recovery=read(h/'lease-recovery.json');assert recovery['status']=='SELECTED_T1_VERIFIED_AFTER_EXPERIMENT'
assert not recovery['experiment_success']and recovery['inner_exit']==1 and not recovery['automatic_I15_fallback']
assert recovery['actual_ELF']==runtime.ELF
ident=read(h/'lease-restored-identity.json');health=ident['authenticated_health']
assert ident['actual_elf']==runtime.ELF and ident['exact_native_args']and ident['exact_control_environment']
assert health['authenticated']and health['unauthenticated']==401 and health['loaded']and not health['busy']and health['queued']==0
assert 'Authenticated text smoke passed; unauthenticated API rejected'in(run/'restore.log').read_text()
assert sha(G/'src/program/generate.cpp')=='5ae295aa2fbb0ed20b69971da9d97aca49dea8df5c48d7d392b3a689afb19934'
source=(G/'src/program/generate.cpp').read_text()
assert 'const auto parked = conversations.best(ids, req_imgs, want_cvec);'in source
assert 'if (parked.tokens > std::max(resume, slot_tokens) && !borrow)'in source
report=dict(status='ROOT_KNOWN_PP4_CONTROL_FIXTURE_FAIL_PRESERVED_CANDIDATE_NOT_RUN',
 packet=N,archive_sha256=receipt['sha256'],archive_bytes=receipt['bytes'],archive_files=113,
 manifest_sha256=sha(D/'manifest.json'),job_exit=1,lease_exit=1,
 run_directory=(h/'last-run').read_text().strip(),native_ELF=runtime.ELF,actual_known_flag=0,
 recorded_request_rows=7,actual_native_protocol_completions_replayed=8,candidate_ON_started=False,
 final_request_expected=dict(resume=6747,read_n=97),final_request_actual=dict(resume=6839,read_n=5,
  output_tokens=len(last['tokens']),finish=last['finish'],PP=last['pp_progress'],chunk=0,experts_streamed=0,
  pp_ms=last['pp_ms'],tg_ms=last['tg_ms']),
 previous_positive_append32=dict(resume=6812,read_n=32,PP=native[4]['pp_progress'],
  output_tokens=len(native[4]['tokens']),pp_ms=native[4]['pp_ms'],wall_ms=native[4]['wall_ms']),
 output_equal_to_prior_positive_append=last['tokens']==native[4]['tokens'],
 failure_kind='fixture assumed live6747 wins although deeper parked6839 checkpoint matches',
 source_selection='generate.cpp14612-14635 selects parked best when deeper than current resume/slot',
 no_native_regression_claim=True,no_candidate_performance_or_correctness_claim=True,
 original_wire_and_driver_failures_retained=True,actual_selected_T1_recovered=True,recovery=recovery,
 next='Separate positive append32 and negative append97 into fresh processes; preserve original IDs/budgets/native policy and cache behavior',
 raw_files=raw)
out=A/(N+'-root-failure-analysis.json');assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(status=report['status'],output=str(out),sha256=sha(out),native_completions=8,
 candidate_ON_started=False,expected_read=97,actual_read=5,selected_T1_recovered=True)))

