#!/usr/bin/env python3
"""Build a T1 expert profile while preserving every old slot's layer and byte size.

No device, model, weights or serving configuration is changed. Demand estimates
are executed verifier rows, including rejected drafts; they are not latency.
"""
from pathlib import Path
from fractions import Fraction
import collections,hashlib,json,runpy,struct
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
G=Path('/home/opencode/ai/GCNStrata-ud-loopfast-20261204')
D=A/'t1-profile-transplant-v1'
SLOTS=[4271,4026,4098,3549]
CUTS=[0,10,23,36,48]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def put(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n')
def owner(l):return next(i for i in range(4)if CUTS[i]<=l<CUTS[i+1])
def load_profile(p):
 b=Path(p).read_bytes();assert b[:4]==b'STRP'
 assert struct.unpack_from('<5I',b,4)==(1,48,512,24576,24576) and len(b)==196632
 pairs=list(struct.iter_unpack('<HH',b[24:24+24576*4]))
 assert len(set(pairs))==24576 and set(pairs)=={(l,e)for l in range(48)for e in range(512)}
 rev=struct.unpack_from('<24576i',b,24+24576*4)
 assert all(rev[l*512+e]==i for i,(l,e)in enumerate(pairs))
 return pairs
def main():
 D.mkdir(exist_ok=True)
 basefile=D/'inputs/deployed-profile.bin';native=D/'inputs/native_experts.txt'
 assert sha(basefile)=='7f2f9d765097d6e9f031f4ae013386515e073e21db7e10313c73c29857b7daf7'
 assert sha(native)=='e1f1dc0cc984b2a7469b27a8095bfa38d7908c71bf8f77e3cfc931c7aa73fd50'
 root=A/'t1-pw2-default-agentops-routing-v2-root-analysis.json'
 assert sha(root)=='fd0728ec890944b38607208dc2726c953203ae09d1cfffb0b414d0b3116856fa'
 rootdata=read(root);assert rootdata['raw_files_verified']==606 and rootdata['records']==968430
 qfile=A/'t1-pw2-default-agentops-routing-v2-raw/run/00-N1/routing-evidence.json'
 assert sha(qfile)==rootdata['routing_evidence_sha256'];q=read(qfile)
 assert q['executed_verifier_demand']and not q['accepted_only']and not q['bulk_prefill_included']
 tasks=q['tasks'];assert [t['task_id']for t in tasks]==['parser-hold','tokenizer-spans','runconfig-atomic']
 assert [t['status']for t in tasks]==['passed','passed','turn_limit']
 for t in tasks:
  assert len(t['frequencies'])==len(t['layer_records'])==48
  for l in range(48):
   fs=t['frequencies'][l];assert len(fs)==512 and all(type(v)is int and v>=0 for v in fs)
   assert sum(fs)==10*t['layer_records'][l] and t['layer_records'][l]>0
 base=load_profile(basefile);oldrank={p:i for i,p in enumerate(base)}
 blobs={}
 for line in native.read_text().splitlines():
  if not line or line.startswith('#'):continue
  cols=line.split();l=int(cols[0]);assert l not in blobs
  blobs[l]=int(cols[4]);assert blobs[l]>0 and blobs[l]%256==0
 assert set(blobs)==set(range(48)) and sum(blobs.values())*512==56177459200
 groups=[[p for p in base if owner(p[0])==i]for i in range(4)]
 oldresident=set(p for i,group in enumerate(groups)for p in group[:SLOTS[i]])
 quotas=[sum(l==ll for l,e in oldresident)for ll in range(48)]
 assert len(oldresident)==15944
 def ranked(training):
  layer_orders=[]
  for l in range(48):
   scores=[sum((Fraction(t['frequencies'][l][e],t['layer_records'][l])for t in training),Fraction(0))for e in range(512)]
   layer_orders.append(iter(sorted(range(512),key=lambda e:(-scores[e],oldrank[(l,e)]))))
  return [(l,next(layer_orders[l]))for l,e in base]
 def selected(pairs):return set(p for i in range(4)for p in [x for x in pairs if owner(x[0])==i][:SLOTS[i]])
 def measurement(t,resident):
  hits=sum(t['frequencies'][l][e]for l,e in resident);entries=t['entries'];assert entries==10*t['records']
  own=[]
  for i in range(4):
   den=10*sum(t['layer_records'][l]for l in range(CUTS[i],CUTS[i+1]))
   h=sum(t['frequencies'][l][e]for l,e in resident if owner(l)==i)
   own.append(dict(owner=i,hits=h,misses=den-h,entries=den,hit_fraction=h/den))
  return dict(hits=hits,misses=entries-hits,entries=entries,hit_fraction=hits/entries,owners=own)
 candidate=ranked(tasks);assert len(set(candidate))==24576 and [l for l,e in candidate]==[l for l,e in base]
 newresident=selected(candidate);assert [sum(l==ll for l,e in newresident)for ll in range(48)]==quotas
 writer=G/'tools/make_profile.py';ns=runpy.run_path(str(writer),run_name='t1_profile_codec')
 assert ns['MAGIC']==b'STRP'and ns['VERSION']==1 and ns['N_LAYER']==48 and ns['N_EXPERT']==512
 target=D/'expert-profile-t1-layer-preserving.bin';ns['write_profile'](target,candidate)
 assert load_profile(target)==candidate
 ledger=[]
 for i in range(4):
  before=[p for p in base if owner(p[0])==i];after=[p for p in candidate if owner(p[0])==i]
  assert [l for l,e in before]==[l for l,e in after]
  # Layer identity proves equality for any unchanged guard, not just today's gfx906 guard0.
  for guard in (0,1,80,256,4096):
   assert [((blobs[l]+guard+255)//256)*256 for l,e in before]==[((blobs[l]+guard+255)//256)*256 for l,e in after]
  resident_before=before[:SLOTS[i]];resident_after=after[:SLOTS[i]]
  b=sum(blobs[l]for l,e in resident_before);assert b==sum(blobs[l]for l,e in resident_after)
  ledger.append(dict(owner=i,layers=[CUTS[i],CUTS[i+1]],slots=SLOTS[i],requested_slot_bytes_guard0=b,MiB=b/1048576,
   full_layer_sequence_exact=True,all_slot_strides_exact_for_unchanged_guard=True,
   added_resident_pairs=len(set(resident_after)-set(resident_before)),removed_resident_pairs=len(set(resident_before)-set(resident_after))))
 estimates=[]
 for holdout,t in enumerate(tasks):
  old=measurement(t,oldresident);fit=measurement(t,newresident)
  train=[x for i,x in enumerate(tasks)if i!=holdout];loo=measurement(t,selected(ranked(train)))
  assert old['misses']>0
  estimates.append(dict(task_id=t['task_id'],actual_task_status=t['status'],old=old,training_fit=fit,leave_one_task_out=loo,
   fit_miss_reduction_percent=100*(old['misses']-fit['misses'])/old['misses'],
   leave_one_task_out_miss_reduction_percent=100*(old['misses']-loo['misses'])/old['misses']))
 sources={}
 ranges={'src/program/generate.cpp':[(3646,3652),(5307,5324),(6477,6508),(6691,6737),(6782,6812)],
  'include/strata/core/expert_cache.hpp':[(158,166)],'src/core/expert_cache.cpp':[(570,585)],
  'src/prefill/prefill.cpp':[(2618,2622)],'src/prefill/moe_mmq.cu':[(676,682)]}
 for name,spans in ranges.items():
  p=G/name;s=p.read_text().splitlines()
  sources[name]=dict(sha256=sha(p),excerpts=[dict(first=a,last=b,text='\n'.join(s[a-1:b]))for a,b in spans])
 assert sources['src/program/generate.cpp']['sha256']=='abf5cd33484e33ab962de67eba1e85bcde7aafada7adf2fa28d98c64befdd2f8'
 put(D/'allocation-source-proof.json',dict(status='SOURCE_ALLOCATION_LAYER_SEQUENCE_INVARIANT',sources=sources,
  argument='The fixed split filters the full rank by owner without reordering. Every physical slot retains its layer, hence its native blob size and slot stride. Every byte-budget prefix therefore has the same size and slot count. Only the expert ID within the layer changes.',
  limits=['No dynamic adaptation; planned hardware comparison must keep split10/23/36, adapt0, PP4096, PW2, and all reserves unchanged.',
   'Changing CPU versus GPU execution can change rounding and model trajectories; this is a numerical placement policy, not a bitwise optimization.',
   'Raw cache allocations and observed owner slots must still be checked in both actual processes.']))
 result=dict(status='NC_T1_LAYER_PRESERVING_PROFILE_OFFLINE_CANDIDATE',baseline_profile_sha256=sha(basefile),
  candidate_profile_sha256=sha(target),native_experts_sha256=sha(native),routing_root_analysis_sha256=sha(root),
  routing_evidence_sha256=sha(qfile),trace_sha256=q['trace_sha256'],profile_codec_sha256=sha(writer),
  allocation_source_proof_sha256=sha(D/'allocation-source-proof.json'),records=rootdata['records'],entries=rootdata['entries'],
  ranking='For each layer, sum exact Fraction(count(task,layer,expert), rows(task,layer)) over equally weighted tasks; sort descending, tie by old global rank. Substitute IDs in the unchanged full old layer sequence.',
  owner_slots=SLOTS,layer_resident_quotas=quotas,owners=ledger,
  added_resident_pairs=len(newresident-oldresident),removed_resident_pairs=len(oldresident-newresident),
  estimates=estimates,executed_rows_include_rejected_and_doomed=True,bulk_prefill_demand_included=False,
  frozen_failed_task_preserved=True,actual_speed_gain_claim=False,actual_VRAM_measured=False,production_promoted=False,
  limits=['Offline estimates replay demand captured under the old placement. New placement can change routing and trajectories.',
   'Equal task weighting prevents longer tasks from dominating; only three training tasks are available.',
   'Leave-one-task-out is an offline robustness check, not an independent hardware benchmark.',
   'Runconfig did not reach tests-pass in its frozen budget. Its executed demand is retained without claiming task success.',
   'No weights, precision, KV format, capacity, reserves or clocks are modified.'])
 put(D/'analysis.json',result)
 print(json.dumps({k:v for k,v in result.items()if k in('status','candidate_profile_sha256','owner_slots','added_resident_pairs','removed_resident_pairs')}))
 print(json.dumps(dict(owner_bytes=[x['requested_slot_bytes_guard0']for x in ledger],tasks=[dict(task_id=x['task_id'],old_misses=x['old']['misses'],fit_misses=x['training_fit']['misses'],leave_one_task_out_misses=x['leave_one_task_out']['misses'],leave_one_task_out_miss_reduction_percent=x['leave_one_task_out_miss_reduction_percent'])for x in estimates],analysis_sha256=sha(D/'analysis.json'))))
if __name__=='__main__':main()
