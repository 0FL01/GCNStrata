#!/usr/bin/env python3
"""Read-only interval/correlation analysis. Unions are not a full causal DAG or byte counters."""
from pathlib import Path
import collections,csv,json,math,sys
import helpers as h,intervals_donor as u
TARGETS=('C04-512','FIRST-actual-tool-append97')
def metric(xs,wall):
 return dict(count=len(xs),sum_ms=u.dur(xs)/1e6,union_ms=u.dur(u.merged(xs))/1e6,
  union_percent=100*u.dur(u.merged(xs))/wall if wall else None,**u.percentiles([b-a for a,b in xs]))
def analyze(out):
 out=Path(out);u.self_test();trace=json.loads((out/'trace-receipt.json').read_text())
 assert trace['status']=='PASS'and trace['exit_code']==0 and trace['requested_duration_ms']==60000
 rows={r['tag']:r for r in h.records(out/'requests.jsonl')}
 assert trace['begin_monotonic_ns']<rows[TARGETS[0]]['times_ns']['gen_sent']
 assert trace['end_monotonic_ns']>rows[TARGETS[1]]['times_ns']['DONE']
 assert rows['after-C04-512']['times_ns']['gen_sent']>trace['end_monotonic_ns']
 paths={}
 for kind in ('kernel_trace','hip_api_trace','memory_copy_trace','agent_info'):
  ps=list((out/'activity').rglob('*'+kind+'.csv'));assert len(ps)==1,(kind,len(ps));paths[kind]=ps[0]
 agents={}
 for r in csv.DictReader(paths['agent_info'].open()):
  if r['Agent_Type']!='GPU':continue
  loc=int(r['Location_Id']);node=r['Node_Id'];key='Agent '+node if not node.startswith('Agent ')else node
  assert int(r['Cu_Count'])==60 and int(r['Wave_Front_Size'])==64
  agents[key]=dict(pci=f"{int(r['Domain']):04x}:{loc>>8:02x}:{(loc>>3)&31:02x}.{loc&7}",CU=60,wave=64,name=r['Product_Name'])
 assert len(agents)==4
 memory=h.records(out/'resources.jsonl');pcs={x['pci']for x in memory[0]['gpus'].values()}
 assert {v['pci']for v in agents.values()}==pcs
 sections={}
 for tag in TARGETS:
  r=rows[tag];t=r['times_ns']
  windows={'PP_and_TTFT':(t['gen_sent'],t['first_T']),'emitted_decode':(t['first_T'],t['last_T']),
   'drain_tail':(t['last_T'],t['DONE']),'full_request':(t['gen_sent'],t['DONE'])}
  for phase,(lo,hi)in windows.items():
   assert hi>=lo
   sections[tag+'/'+phase]=dict(lo=lo,hi=hi,kernels=[],copies=[],APIs=[])
 APIs={};first_api=None;last_api=None
 for r in csv.DictReader(paths['hip_api_trace'].open()):
  s,e=int(r['Start_Timestamp']),int(r['End_Timestamp']);assert e>=s
  assert int(r['Process_Id'])==trace['native']['namespace_pid']
  corr=int(r['Correlation_Id']);x=(s,e,r['Function'],int(r['Thread_Id']),corr)
  if corr in APIs:assert APIs[corr]==x,'ambiguous API correlation'
  APIs[corr]=x
  if first_api is None or s<first_api[0]:first_api=x
  if last_api is None or e>last_api[1]:last_api=x
  for v in sections.values():
   if e>v['lo']and s<v['hi']:v['APIs'].append((max(s,v['lo']),min(e,v['hi']),*x[2:]))
 # There is no later GEN/QUIT until detach; ordinary KV counter copies can follow DONE.
 # This tight terminal boundary witnesses the pinned SDK's MONOTONIC timestamp domain.
 delta=rows[TARGETS[-1]]['times_ns']['DONE']-last_api[1]
 assert abs(delta)<100000000,('trace tail incomplete or clock domain differs',delta,last_api)
 first_lag=first_api[0]-rows[TARGETS[0]]['times_ns']['gen_sent']
 assert first_lag<100000000,('trace began late or first request had an unaccounted host gap',first_lag)
 counts=collections.Counter();corr_count=collections.Counter();missing=set();all_agents=set()
 shape_keys=('Workgroup_Size_X','Workgroup_Size_Y','Workgroup_Size_Z','Grid_Size_X','Grid_Size_Y','Grid_Size_Z','LDS_Block_Size','Scratch_Size','VGPR_Count','SGPR_Count')
 for r in csv.DictReader(paths['kernel_trace'].open()):
  s,e=int(r['Start_Timestamp']),int(r['End_Timestamp']);assert e>=s
  corr=int(r['Correlation_Id']);corr_count[corr]+=1;counts['kernel_dispatches']+=1
  agent=r['Agent_Id'];assert agent in agents;all_agents.add(agent)
  shape=tuple(int(r[k])for k in shape_keys)
  x=(r['Kernel_Name'],agent,int(r['Stream_Id']),int(r['Queue_Id']),int(r['Dispatch_Id']),corr,shape)
  if corr not in APIs:missing.add(corr)
  for v in sections.values():
   if e>v['lo']and s<v['hi']:v['kernels'].append((max(s,v['lo']),min(e,v['hi']),*x))
 assert all_agents==set(agents)and not missing,('missing kernel/API correlation',len(missing))
 for r in csv.DictReader(paths['memory_copy_trace'].open()):
  s,e=int(r['Start_Timestamp']),int(r['End_Timestamp']);assert e>=s;counts['DMA_records']+=1
  x=(r['Direction'],r['Source_Agent_Id'],r['Destination_Agent_Id'],int(r['Stream_Id']),int(r['Correlation_Id']))
  for v in sections.values():
   if e>v['lo']and s<v['hi']:v['copies'].append((max(s,v['lo']),min(e,v['hi']),*x))
 results={}
 for name,v in sections.items():
  lo,hi=v['lo'],v['hi'];wall=hi-lo;K=v['kernels'];copies=[x[:2]for x in v['copies']]
  allk=[x[:2]for x in K];compute=[x[:2]for x in K if u.family(x[2])not in u.NON_COMPUTE]
  control=[x[:2]for x in K if u.family(x[2])in u.NON_COMPUTE]
  idle=u.subtract([(lo,hi)],allk+copies);byname=collections.defaultdict(list);byowner=collections.defaultdict(list)
  for x in K:byname[(x[2],x[3])].append(x);byowner[x[3]].append(x[:2])
  kernels=[]
  for (symbol,owner),xs in byname.items():
   shapes=collections.Counter(x[8]for x in xs)
   kernels.append(dict(symbol=symbol,owner=owner,family=u.family(symbol),**metric([x[:2]for x in xs],wall),
    shapes=[dict(values=list(k),count=n)for k,n in shapes.items()]))
  kernels.sort(key=lambda x:x['union_ms'],reverse=True)
  host=collections.defaultdict(list)
  for s,e,fn,tid,corr in v['APIs']:host[(fn,tid)].append((s,e))
  host_stats=[dict(function=fn,thread=tid,**metric(iv,wall),no_traced_GPU_work_overlap_ms=u.intersection(idle,iv)/1e6)for(fn,tid),iv in host.items()]
  host_stats.sort(key=lambda x:x['union_ms'],reverse=True)
  results[name]=dict(wall_ms=wall/1e6,kernel_count=len(K),DMA_count=len(copies),
   compute_union_ms=u.dur(u.merged(compute))/1e6,kernel_union_ms=u.dur(u.merged(allk))/1e6,
   DMA_union_ms=u.dur(u.merged(copies))/1e6,no_traced_kernel_or_copy_ms=u.dur(idle)/1e6,
   control_without_any_compute_ms=u.dur(u.subtract(control,compute))/1e6,
   owner_kernel_union_ms={a:u.dur(u.merged(byowner[a]))/1e6 for a in agents},
   four_owner_kernel_concurrency_ms=u.distribution([byowner[a]for a in agents],lo,hi),
   kernels=kernels,host=host_stats)
 for tag in TARGETS:
  full=sections[tag+'/full_request'];assert full['kernels']and full['APIs']
  assert {x[3]for x in full['kernels']}==set(agents),'target missing an owner'
  assert sections[tag+'/PP_and_TTFT']['kernels'],'target PP was not covered'
  if len(rows[tag]['tokens'])>1:assert sections[tag+'/emitted_decode']['kernels']
 clocks=[]
 for tag in ('begin','end'):
  c=trace[tag+'_clocks'];mid=(c['monotonic_before_ns']+c['monotonic_after_ns'])//2
  clocks.append(dict(tag=tag,mono_minus_raw_ns=mid-c['monotonic_raw_ns'],bracket_ns=c['monotonic_after_ns']-c['monotonic_before_ns']))
 return dict(status='STOCK_V4_PROFILE_TRACE_COVERAGE_AND_INTERVALS_PASS',targets=list(TARGETS),agents=agents,
  counts=dict(counts),shape_fields=list(shape_keys),sections=results,
  coverage=dict(clock='CLOCK_MONOTONIC with pinned SDK and terminal native boundary witness',clocks=clocks,
   first_API_relative_to_GEN_ms=first_lag/1e6,final_API_before_DONE_ms=delta/1e6,kernels_missing_API=[],
   launch_APIs_without_kernel=[dict(function=x[2],correlation=x[4])for x in APIs.values()if x[2]in u.LAUNCH and not corr_count[x[4]]],
   no_explicit_dropped_record_counter=True,complete_causal_graph_claim=False),
  raw_trace_files={k:dict(path=str(p.relative_to(out)),bytes=p.stat().st_size,sha256=h.sha(p))for k,p in paths.items()},
  limitations=['Observed inclusive durations and interval unions, not independently removable time or a full causal DAG.',
   'DMA CSV has no transfer bytes; no HBM/PCIe bandwidth or hardware PMC/occupancy measurement.',
   'Kernel register/LDS/scratch fields are dispatch resource metadata, not measured spill traffic.',
   'Tracer may perturb scheduler and latency; clean/traced semantic and latency comparisons are separate.'])
if __name__=='__main__':
 out=Path(sys.argv[1]);result=analyze(out);target=Path(sys.argv[2])if len(sys.argv)>2 else out/'trace-analysis.json'
 target.write_text(json.dumps(result,indent=2)+'\n');print(result['status'])
