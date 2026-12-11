#!/usr/bin/env python3
"""Root raw-wire, selected-R1 recovery, and bidirectional target trace replay."""
from pathlib import Path
import argparse,collections,csv,hashlib,json,math,sys,tarfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
N='t1-longpp-agentops-profile-v1';D=A/N;RAW=A/(N+'-raw');H=RAW/'harness';R=RAW/'run';T=R/'01-TRACED'
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(p):return[json.loads(s)for s in Path(p).read_text().splitlines()if s]
def digest(x):return hashlib.sha256(json.dumps(x,separators=(',',':'),sort_keys=True).encode()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--archive-sha256',required=True);ap.add_argument('--archive-bytes',required=True,type=int);ap.add_argument('--archive-files',required=True,type=int);args=ap.parse_args()
 assert not sys.flags.optimize
 receipt=read(A/(N+'-archive-receipt.json'));archive=A/(N+'-receipts.tar.gz')
 assert receipt['sha256']==sha(archive)==args.archive_sha256
 assert receipt['bytes']==archive.stat().st_size==args.archive_bytes and receipt['files']==args.archive_files
 assert receipt['job_exit']==receipt['lease_exit']=='0'
 files={str(p.relative_to(RAW)):sha(p)for p in RAW.rglob('*')if p.is_file()}
 seen=set()
 with tarfile.open(archive,'r:gz')as t:
  for f in t:
   assert f.isfile()and not Path(f.name).is_absolute()and '..'not in Path(f.name).parts and f.name not in seen
   assert hashlib.file_digest(t.extractfile(f),'sha256').hexdigest()==files[f.name];seen.add(f.name)
 assert seen==set(files)and len(files)==args.archive_files
 assert sha(H/'manifest.json')==sha(D/'manifest.json')=='5b12e16b9ed39dbe06d1ac7da3d9f696ced200356d614b1ccf11206b35600480'
 manifest=read(D/'manifest.json');assert len(manifest['files'])==60
 for n,pin in manifest['files'].items():assert sha(H/n)==sha(D/n)==pin,n
 assert sha(A/(N+'-root-review.json'))=='5d9c572fcba30849cb0145600ef4485d0e834cb727b01889f3dc9bff307d8ad5'
 assert all((H/n).read_text().strip()=='0'for n in('job.exit','lease.exit'))and not(R/'failure.json').exists()
 sys.path.insert(0,str(D));import checks,protocol,runtime as rc,analyze_trace,intervals_donor as u
 assert rc.metadata()['status']=='CANONICAL_SELECTED_V4_SOURCE_METADATA_PASS'
 assert read(R/'prerequisites.json')['canonical_build_libraries']==rc.BUILD['complete_static_libraries']
 args_native=read(D/'native-args.json');fixture=read(D/'prompt-ids.json');schedule=[fixture[x]for x in('I06','C04','runconfig-15635','C04')]
 summary=read(R/'summary.json');assert summary['status']=='STOCK_R1_LONGPP_PROFILE_LOGICAL_EXACT_PASS'
 assert summary['requests']==8 and summary['semantic_output_logical_MTP_exact']and summary['completed']==['CLEAN','TRACED']
 allrows=[];allinputs=[];processes=[];environments=[];cids=set();count=0
 for arm in('00-CLEAN','01-TRACED'):
  out=R/arm;native=rows(out/'requests.jsonl');inputs=rows(out/'inputs.jsonl');wire=rows(out/'protocol.jsonl');log=(out/'engine.log').read_text()
  assert len(inputs)==len(native)==4
  validation=checks.validate(native,log);assert validation==read(out/'runtime-evidence.json')
  ident=read(out/'identity.json');assert ident['elf']==rc.ELF and ident['host_pid']>1
  assert ident['container_id']==(out/'container.cid').read_text().strip()and ident['container_id']not in cids;cids.add(ident['container_id'])
  command=read(out/'command.json');cfg=read(out/'configuration.json');env=read(out/'runtime-environment.json')
  assert command[command.index('--entrypoint')+3:]==['--serve']+args_native and cfg['inference_args']==args_native
  assert '--loop-adapter'not in command and '--prefill-pipe'not in command and '--no-prefill-borrow'in command
  assert str(rc.BINARY)+':/stock-t1-engine:ro'in command
  expected={k:v for k,v in rc.flags('C0').items()if k.startswith(rc.PREFIXES)}
  expected.update(HIP_VISIBLE_DEVICES='0,1,2,3',ROCP_TOOL_ATTACH='1')
  assert rc.controls(command)==cfg['controlled_native_env']==env['controlled']==expected
  assert not any(k in expected for k in rc.FORBIDDEN if k!='ROCP_TOOL_ATTACH')
  assert not any(k.startswith('STRATA_STATE_HASH')for k in expected)
  assert cfg['external_attach_eligible_both_arms']and cfg['diagnostic_only']and not cfg['reserves_changed']
  environments.append(env['controlled'])
  info={}
  for x in wire:
   if x['tag']is None and x['line'].startswith('INFO '):info.update(v.split('=',1)for v in x['line'].split()[1:]if '='in v)
  assert info==read(out/'info.json')and 'loop_passes'not in info
  for k,v in dict(context='393216',kv='int8',kv_resident='32768',spec='6',mtp_max='2',lookup='0',prefill_cap='4096',prefill_stages='4',prefill_pipe='0',expert_slots='15944').items():assert info[k]==v
  quit=read(out/'protocol-pass.json');assert quit['natural_quit']and quit['natural_eof']and quit['quit_exit']==0
  assert not(out/'failure.json').exists();compact=[]
  for j,(r,inp,ids)in enumerate(zip(native,inputs,schedule)):
   tag,n,cap,ckpt=checks.PLAN[j];assert inp['ids']==ids and len(ids)==n
   assert all(inp[k]==r[k]for k in('tag','n','cap','ckpt'))
   assert inp['options']=='seed=12345 temperature=0 penalty_last_n=128 penalty_repeat=1.08 spec_min_p=0'
   pin=hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest();assert pin==inp['ids_sha256']
   ev=[x for x in wire if x['tag']==tag];it=iter(ev)
   def take():
    e=next(it);return e['received_monotonic'],e['line'].split()
   parsed=protocol.receive(take,n,cap);assert list(it)==[]
   for k,v in parsed.items():
    if k not in('first_monotonic','last_monotonic','done_monotonic'):assert r[k]==v,(arm,tag,k)
   for key,a,b in [('decode_emission_ms','last_monotonic','first_monotonic'),('drain_tail_ms','done_monotonic','last_monotonic')]:
    assert math.isclose(r[key],1000*(parsed[a]-parsed[b]),abs_tol=1e-8)
   assert math.isclose(r['wall_ms']-r['ttft_ms'],1000*(parsed['done_monotonic']-parsed['first_monotonic']),abs_tol=1e-8)
   ts=[e for e in ev if e['line'].startswith('T ')];done=[e for e in ev if e['line'].startswith('DONE ')]
   assert len(done)==1 and len(ts)==len(r['tokens'])
   assert r['times_ns']['first_T']==ts[0]['clocks']['monotonic_ns']and r['times_ns']['last_T']==ts[-1]['clocks']['monotonic_ns']
   assert r['times_ns']['DONE']==done[0]['clocks']['monotonic_ns']
   assert r['times_ns']['gen_sent']<r['times_ns']['first_T']<=r['times_ns']['last_T']<=r['times_ns']['DONE']
   if j==2:assert r['pp_progress']==[[4096,15635],[8192,15635],[12288,15635],[15634,15635]]
   compact.append(dict(tag=tag,input_tokens=n,output_tokens=len(r['tokens']),input_ids_sha256=pin,
    output_ids_sha256=digest(r['tokens']),finish=r['finish'],MTP=[r['accepted'],r['offered']],
    pp_ms=r['pp_ms'],tg_ms=r['tg_ms'],PP_tps=1000*r['read_n']/r['pp_ms'],TG_tps=1000*len(r['tokens'])/r['tg_ms'],
    TTFT_ms=r['ttft_ms'],wall_ms=r['wall_ms'],resume=r['resume'],read_n=r['read_n'],PP_progress=r['pp_progress']))
   count+=1
  memory=rows(out/'resources.jsonl');assert memory and all(x['boundary_only']and x['not_peak']and x['kfd_pid']==ident['host_pid']for x in memory)
  mins={c:min((x['gpus'][c]['mem_info_vram_total']-x['gpus'][c]['mem_info_vram_used'])/2**20 for x in memory)for c in memory[0]['gpus']}
  processes.append(dict(arm=arm,identity=ident,requests=compact,dispatch=validation['dispatch'],boundary_min_free_MiB=mins,peak_memory_claim=False))
  allrows.append(native);allinputs.append(inputs)
 assert count==8 and len(cids)==2 and allinputs[0]==allinputs[1]and environments[0]==environments[1]
 assert checks.signature(allrows[0])==checks.signature(allrows[1])
 trace=analyze_trace.analyze(T);assert trace==read(T/'trace-analysis.json')
 assert sha(T/'trace-analysis.json')==summary['trace_analysis_sha256']
 assert trace['status']=='STOCK_R1_LONGPP_TRACE_COVERAGE_AND_INTERVALS_PASS'
 target=allrows[1][2];times=target['times_ns'];lo,hi=times['gen_sent'],times['DONE'];APIs={}
 for x in csv.DictReader(next((T/'activity').rglob('*hip_api_trace.csv')).open()):
  c=int(x['Correlation_Id']);v=(int(x['Start_Timestamp']),int(x['End_Timestamp']),x['Function'],int(x['Thread_Id']))
  assert c not in APIs or APIs[c]==v;APIs[c]=v
 windows={'PP_and_TTFT':(lo,times['first_T']),'emitted_decode':(times['first_T'],times['last_T']),
  'drain_tail':(times['last_T'],hi),'full_request':(lo,hi)}
 buckets={k:collections.defaultdict(list)for k in windows};corr=collections.Counter();early=[];missing_back=[]
 for x in csv.DictReader(next((T/'activity').rglob('*kernel_trace.csv')).open()):
  s,e,c=int(x['Start_Timestamp']),int(x['End_Timestamp']),int(x['Correlation_Id']);corr[c]+=1
  if e<=lo or s>=hi:continue
  if c not in APIs:missing_back.append(c)
  elif s<APIs[c][0]:early.append(dict(correlation=c,symbol=x['Kernel_Name'],kernel_start=s,API_start=APIs[c][0]))
  for phase,(a,b)in windows.items():
   if e>a and s<b:buckets[phase][(u.family(x['Kernel_Name']),x['Agent_Id'])].append((max(s,a),min(e,b)))
 unmatched=[dict(correlation=c,function=v[2],start=v[0],end=v[1])for c,v in APIs.items()if v[2]in u.LAUNCH and not corr[c]]
 assert {x['correlation']for x in unmatched}=={x['correlation']for x in trace['coverage']['launch_APIs_without_kernel']}
 target_unmatched=[x for x in unmatched if x['end']>lo and x['start']<hi]
 assert not missing_back and not early
 sections={}
 for phase,(a,b)in windows.items():
  fam=collections.defaultdict(list)
  for(f,owner),iv in buckets[phase].items():fam[f].extend(iv)
  families=[dict(family=f,count=len(iv),sum_ms=u.dur(iv)/1e6,union_ms=u.dur(u.merged(iv))/1e6,
   owners={owner:dict(count=len(xs),union_ms=u.dur(u.merged(xs))/1e6)for(ff,owner),xs in buckets[phase].items()if ff==f})for f,iv in fam.items()]
  families.sort(key=lambda x:x['union_ms'],reverse=True)
  section=trace['sections'][target['tag']+'/'+phase]
  sections[phase]={k:v for k,v in section.items()if k not in('kernels','host')}
  sections[phase].update(families=families,top_kernels=section['kernels'][:20],top_host_APIs=section['host'][:15],
   target_bidirectional_correlations_complete=not target_unmatched,family_unions_overlap_not_additive_savings=True)
 latency={};work=[]
 for clean,traced in zip(*allrows):
  for key in ('cache_hits','cache_lookups','ram_blobs','file_blobs','file_MB','offloaded'):
   if clean[key]!=traced[key]:work.append(dict(tag=clean['tag'],field=key,clean=clean[key],traced=traced[key]))
  if clean['tag']in(target['tag'],'after-C04-512'):
   latency[clean['tag']]={key:dict(clean=clean[key],traced=traced[key],percent=100*(traced[key]/clean[key]-1)if clean[key]else None)
    for key in('pp_ms','tg_ms','ttft_ms','wall_ms','decode_emission_ms','drain_tail_ms')}
   for key in latency[clean['tag']]:
    orig=summary['latency_comparisons'][clean['tag']][key];assert orig['clean']==clean[key]and orig['traced']==traced[key]
 compose='3ca29cf1a5d95379ef5f0d47a01643e7c958bb99f847bc2da8ba023b11ebd763'
 recovery=read(H/'lease-recovery.json');assert recovery==dict(actual_ELF=rc.ELF,automatic_I15_fallback=False,
  experiment_success=True,inner_exit=0,selected_compose_sha256=compose,status='SELECTED_T1_VERIFIED_AFTER_EXPERIMENT')
 assert read(R/'lease-restore-selection.json')==dict(automatic_I15_fallback=False,compose_sha256=compose,empty_KFD=True,selected_ELF=rc.ELF,selection_unchanged=True)
 identities={}
 for loc in('harness/lease-before-identity.json','run/lease-before-under-lock.json','run/lease-restored-under-lock.json','harness/lease-restored-identity.json'):
  v=read(RAW/loc);assert v['status']=='ACTUAL_SELECTED_STOCK_T1_IDENTITY_PASS'and v['actual_elf']==rc.ELF and v['commit']==rc.COMMIT
  assert v['compose_sha256']==compose and v['qualification_sha256']=='b54a35d88623114af8089c6a37c8354e7e5f393217119501c7b061dd3c3e3554'
  assert v['config_sha256']=='b6bc36d5f70912ae91f8358512993d772193fb69316f300f15b295fc568afafc'
  assert v['exact_native_args']and v['exact_control_environment']and v['physical_expert_slots']==checks.SLOTS
  assert v['logical_layers']==48 and v['owners']==4 and not v['loop_adapter']and v['native_MTP_width']==2
  health=v['authenticated_health'];assert health['loaded']and not health['busy']and health['queued']==0
  assert health['authenticated']and health['unauthenticated']==401 and all(x['readonly']for x in v['readonly_mounts']);identities[loc]=v
 assert rc.ELF in(R/'restored').read_text()and'Authenticated text smoke passed; unauthenticated API rejected'in(R/'restore.log').read_text()
 correlation_scope='complete_target_bidirectional'if not target_unmatched else'partial_target_launch_correlation'
 report=dict(status='ROOT_T1_LONGPP_NATIVE_EXACT_PASS_'+('TRACE_CORRELATION_PASS'if not target_unmatched else'PARTIAL_TRACE_COVERAGE'),packet=N,archive_sha256=args.archive_sha256,
  archive_bytes=args.archive_bytes,raw_files_verified=len(files),raw_files=files,input_manifest_sha256=sha(D/'manifest.json'),
  native_requests=count,full_input_IDs_output_finish_MTP_logical_prefix_PP_exact=True,physical_work_differences=work,
  actual_ELF=rc.ELF,commit=rc.COMMIT,owner_slots=checks.SLOTS,processes=processes,latency_comparisons=latency,
  actual_target_output_tokens=len(target['tokens']),trace_analysis_sha256=sha(T/'trace-analysis.json'),coverage=trace['coverage'],
  sections=sections,all_unmatched_launches=unmatched,target_unmatched_launches=target_unmatched,
  target_bidirectional_correlations_complete=not target_unmatched,kernels_before_API=[],correlation_scope=correlation_scope,
  unmatched_launches_by_phase={phase:sum(x['end']>a and x['start']<b for x in target_unmatched)for phase,(a,b)in windows.items()},
  actual_selected_T1_recovery=True,recovery=recovery,recovery_identities=identities,
  historical_request_ID_equality_claim=False,actual_reconstructed_current_T1_request=True,
  AgentOps_task_quality_claim=False,full_causal_DAG=False,HBM_bytes_or_PMC_occupancy_measured=False,
  performance_gain_claim=False,production_promoted=False,
  limitations=trace['limitations']+['CLEAN is attach-eligible without active tracing, not normal uninstrumented production.',
   'Native diagnostic sampler/cap and no tools: sustained output benchmark, not full AgentOps tests-pass.',
   'No exposed record-drop counter; bidirectional correlations concern the selected target only.',
   'Unmatched launch records prevent a complete kernel-time budget for their phases; no-traced-work intervals are not proven GPU-idle intervals.'])
 out=A/(N+'-root-analysis.json');assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(dict(status=report['status'],output=str(out),sha256=sha(out),native_requests=count,
  actual_output_tokens=len(target['tokens']),target_unmatched_launches=len(target_unmatched),latency=latency,
  phases={k:dict(wall_ms=v['wall_ms'],compute_union_ms=v['compute_union_ms'],DMA_union_ms=v['DMA_union_ms'],
   no_traced_kernel_or_copy_ms=v['no_traced_kernel_or_copy_ms'],owner_kernel_union_ms=v['owner_kernel_union_ms'],
   top_families=[{a:b for a,b in z.items()if a!='owners'}for z in v['families'][:8]])for k,v in sections.items()})))
if __name__=='__main__':main()
