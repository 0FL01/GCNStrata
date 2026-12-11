#!/usr/bin/env python3
"""Root replay; preserve frozen failure, account for ordinary post-DONE KV counters."""
from pathlib import Path
import csv,hashlib,heapq,json,os,sys,tarfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
G=Path('/home/opencode/ai/GCNStrata-ud-loopfast-20261204')
NAME='t1-pw2-default-profile-v2';P=A/(NAME+'-raw');H=P/'harness';R=P/'run';T=R/'01-TRACED'
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def records(p):return[json.loads(s)for s in Path(p).read_text().splitlines()if s]
def put(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n')
def main():
 ar=A/(NAME+'-receipts.tar.gz');receipt=read(A/(NAME+'-archive-receipt.json'))
 assert sha(ar)==receipt['sha256']=='8407eefb8c97f7b366b9a9ad6976b2d2dea25f98448b7121f914e3f3f02510ac'
 assert ar.stat().st_size==receipt['bytes']==34180285
 files={str(p.relative_to(P)):sha(p)for p in sorted(P.rglob('*'))if p.is_file()}
 with tarfile.open(ar)as t:
  ms=t.getmembers();assert len(ms)==len(files)==receipt['files']==122
  for m in ms:assert m.isfile()and hashlib.file_digest(t.extractfile(m),'sha256').hexdigest()==files[m.name]
 assert sha(H/'manifest.json')=='db3ad684424fd2eae33b8cec97b78351d1ce8fc76babb407b00b3af385cd0ecc'
 for n,h in read(H/'manifest.json')['files'].items():assert sha(H/n)==h,n
 for n in('job.exit','lease.exit'):assert(H/n).read_text().strip()=='1'
 failure=read(R/'failure.json');assert failure['completed']==['CLEAN','TRACED']
 assert 'trace tail incomplete or clock domain differs'in failure['error']and '-117588'in failure['error']
 sys.path.insert(0,str(H));import checks,protocol,helpers,intervals_donor
 arms=[]
 for arm in('00-CLEAN','01-TRACED'):
  d=R/arm;rows=records(d/'requests.jsonl');wire=records(d/'protocol.jsonl');inputs=records(d/'inputs.jsonl')
  assert len(inputs)==len(rows)==7
  for r,inp in zip(rows,inputs):
   assert all(r[k]==inp[k]for k in('tag','n','cap','ckpt')) and len(inp['ids'])==r['n']
   assert hashlib.sha256(json.dumps(inp['ids'],separators=(',',':')).encode()).hexdigest()==inp['ids_sha256']
   msgs=iter([x for x in wire if x.get('tag')==r['tag']and x.get('line')])
   def nxt():
    x=next(msgs);return x['received_monotonic'],x['line'].split()
   got=protocol.receive(nxt,r['n'],r['cap'])
   for k,v in got.items():
    if k not in('first_monotonic','last_monotonic','done_monotonic'):assert r[k]==v,(arm,r['tag'],k)
  validation=checks.validate(rows,(d/'engine.log').read_text());assert validation==read(d/'runtime-evidence.json')
  q=read(d/'protocol-pass.json');assert q['natural_quit']and q['natural_eof']and q['quit_exit']==0
  ident=read(d/'identity.json');assert ident['elf']=='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
  arms.append(dict(name=arm,rows=rows,inputs=inputs,config=read(d/'configuration.json'),validation=validation))
 a,b=arms
 for k in('controlled_native_env','inference_args'):assert a['config'][k]==b['config'][k]
 assert a['inputs']==b['inputs']and checks.signature(a['rows'])==checks.signature(b['rows'])
 restored='de30a73de65a63ce95aed598be750fa5615fc843cd36937e3f8d083eb8494e1a'
 assert 'Running engine SHA256: '+restored in(R/'restored').read_text()and'health: healthy'in(R/'restored').read_text()
 assert 'Authenticated text smoke passed; unauthenticated API rejected'in(R/'restore.log').read_text()
 # Native ordinary serving flushes DONE before kv_stream_counters. Each primary
 # owner QSA counter read performs one synchronous cudaMemcpy/hipMemcpy.
 src=G/'src/program/generate.cpp';text=src.read_text();assert sha(src)=='abf5cd33484e33ab962de67eba1e85bcde7aafada7adf2fa28d98c64befdd2f8'
 start=text.index('std::printf("DONE %lld %lld %.1f %.1f %s %lld %lld %lld %lld %lld %lld %lld %.1f %lld %lld%s chunk=')
 counters=text.index('strata::kernels::kv_stream_counters(ss.qsa_states[ss.qsa_ord0 + j].map)',start)
 assert text.index('const int done_flush = std::fflush(stdout);',start)<counters
 kv=G/'src/kernels/cuda/kv_stream.cu';kvtext=kv.read_text();ks=kvtext.index('KvStreamCounters kv_stream_counters(');ke=kvtext.index('\n}',ks)+2
 assert 'cudaMemcpy' in kvtext[ks:ke]and'cudaMemcpyDeviceToHost'in kvtext[ks:ke]
 target=next(r for r in b['rows']if r['tag']=='FIRST-actual-tool-append97');done=target['times_ns']['DONE']
 apipath=next((T/'activity').rglob('*hip_api_trace.csv'));after=[];last=None;api_count=0
 for row in csv.DictReader(apipath.open()):
  api_count+=1;s,e=int(row['Start_Timestamp']),int(row['End_Timestamp'])
  x=dict(start=s,end=e,function=row['Function'],thread=int(row['Thread_Id']),correlation=int(row['Correlation_Id']))
  if last is None or e>last['end']:last=x
  if s>done:after.append(x)
 assert len(after)==2 and all(x['function']=='hipMemcpy'and x['thread']==7 for x in after)
 assert last['end']-done==117588 and all(0<x['end']-done<1_000_000 for x in after)
 kp=next((T/'activity').rglob('*kernel_trace.csv'));tail_k=[]
 for row in csv.DictReader(kp.open()):
  if int(row['End_Timestamp'])>done:tail_k.append(row)
 assert len(tail_k)==2 and {int(x['Correlation_Id'])for x in tail_k}=={x['correlation']for x in after}
 assert all(x['Kernel_Name']=='__amd_rocclr_copyBuffer'and x['Agent_Id']=='Agent 1'for x in tail_k)
 # The corrected diagnostic check is signed around DONE. It still rejects the
 # prior genuinely incomplete45s trace's3859.817126ms gap, and never alters data.
 frozen=H/'analyze_trace.py';assert sha(frozen)=='415c77626ac6d07473950512f3b02351ed8c92d44fbaf0faf5808605171b395a'
 old="assert 0<=delta<100000000,('trace tail incomplete or clock domain differs',delta,last_api)"
 new="assert abs(delta)<100000000,('trace tail incomplete or clock domain differs',delta,last_api)"
 code=frozen.read_text();assert code.count(old)==1
 revised=code.replace(old,new).replace('# While native is idle after the last append, there are no later GEN/QUIT calls until detach.','# There is no later GEN/QUIT until detach; ordinary KV counter copies can follow DONE.')
 assert abs(-117588)<100000000 and not abs(3859817126)<100000000
 analyzer=A/'t1_pw2_profile_signed_tail_intervals_v1.py';analyzer.write_text(revised)
 ns={'__file__':str(frozen),'__name__':'root_signed_tail_replay'};exec(compile(revised,str(analyzer),'exec'),ns)
 trace=ns['analyze'](T);trace['frozen_original_job_status']='FAIL, unchanged'
 trace['root_diagnostic_boundary_correction']=dict(before=old,after=new,reason='Two ordinary post-DONE primary QSA counter copies; actual correlated tail117588ns.',
  original_analyzer_sha256=sha(frozen),revised_analyzer_sha256=sha(analyzer),raw_unchanged=True)
 output=A/(NAME+'-trace-analysis-root.json');put(output,trace)
 latency={};cache_diffs=[]
 for aa,bb in zip(a['rows'],b['rows']):
  for k in('cache_hits','cache_lookups','ram_blobs','file_blobs','file_MB','offloaded'):
   if aa[k]!=bb[k]:cache_diffs.append(dict(tag=aa['tag'],field=k,clean=aa[k],traced=bb[k]))
  if aa['tag']in('C04-512','FIRST-actual-tool-append97','after-C04-512'):
   latency[aa['tag']]={k:dict(clean=aa[k],traced=bb[k],percent=100*(bb[k]/aa[k]-1))for k in('pp_ms','tg_ms','ttft_ms','wall_ms')}
   latency[aa['tag']]['tokens']=len(aa['tokens'])
   latency[aa['tag']]['clean_native_TG']=1000*len(aa['tokens'])/aa['tg_ms']
 memory=records(T/'resources.jsonl');bytag={x['tag']:x for x in memory};before=bytag['BEFORE_ATTACH_OR_CLEAN_TARGET']['gpus'];af=bytag['AFTER_ATTACH_BEFORE_TARGET']['gpus']
 delta={k:{m:af[k][m]-before[k][m]for m in('mem_info_vram_used','mem_info_gtt_used')}for k in before}
 selected={}
 for name,s in trace['sections'].items():
  selected[name]={k:v for k,v in s.items()if k not in('kernels','host')}
  selected[name]['top_kernels']=s['kernels'][:12];selected[name]['top_host_APIs']=s['host'][:10]
 result=dict(status='ROOT_T1_PW2_PROFILE_PROTOCOL_AND_SIGNED_BOUNDARY_REPLAY_PASS',original_job_and_lease='FAIL preserved',
  archive_sha256=sha(ar),raw_files_verified=len(files),raw_files=files,ELF=b['config'].get('ELF',read(T/'identity.json')['elf']),
  native_requests=14,all_input_ids_exact=True,tokens_finish_MTP_reuse_PP_exact=True,
  cache_counters_exact=not cache_diffs,cache_counter_differences=cache_diffs,
  cache_scope='Asynchronous executed speculative work changes under the tracer; output/MTP signature excludes these counters and does not prove equal work.',
  owner_slots=[4271,4026,4098,3549],CPU_grouping='default2; no IQ overrides',
  post_DONE_counter_API=after,post_DONE_kernel_correlations=[int(x['Correlation_Id'])for x in tail_k],
  source_proof=dict(generate_sha256=sha(src),kv_stream_sha256=sha(kv),kv_counter_function=kvtext[ks:ke],
   DONE_before_KV_counters=True,source_refs=['generate.cpp:17818-17827,18039-18052','kv_stream.cu:274']),
  trace_analysis_sha256=sha(output),trace_analysis=selected,coverage=trace['coverage'],latency=latency,
  attach_boundary_memory_delta_bytes=delta,production_restored_ELF=restored,
  full_causal_DAG=False,HBM_bytes_or_PMC_occupancy_measured=False,performance_gain_claim=False,production_promoted=False,
  limitations=trace['limitations']+['CLEAN is attach-eligible without an active profiler, not a fully uninstrumented normal runtime.',
   'Post-DONE diagnostic copies are retained in raw data and clipped out of full_request intervals.',
   'The external profiler changes latency and some speculative work counters. It provides critical-path evidence, not production throughput.'])
 dest=A/(NAME+'-root-analysis.json');put(dest,result)
 print(json.dumps(dict(status=result['status'],root_analysis_sha256=sha(dest),trace_analysis_sha256=sha(output),raw_files=len(files),cache_counter_differences=cache_diffs,latency=latency,coverage=trace['coverage']),indent=2))
if __name__=='__main__':main()
