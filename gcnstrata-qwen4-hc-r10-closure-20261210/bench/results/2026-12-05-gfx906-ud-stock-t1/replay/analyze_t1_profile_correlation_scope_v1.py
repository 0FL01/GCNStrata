#!/usr/bin/env python3
"""Locate unmatched launch records and aggregate actual target compute families."""
from pathlib import Path
import collections,csv,hashlib,json,sys
A=Path(__file__).resolve().parent;P=A/'t1-pw2-default-profile-v2-raw';T=P/'run/01-TRACED'
sys.path.insert(0,str(P/'harness'));import intervals_donor as u
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 report=A/'t1-pw2-default-profile-v2-trace-analysis-root.json'
 assert sha(report)=='02982f7ec0e99d1c32b6280bf1c0cda6265ffab77d7b98d0b5aeb2afe6debd07'
 q=json.loads(report.read_text());unmatched={x['correlation']for x in q['coverage']['launch_APIs_without_kernel']}
 rows=[json.loads(s)for s in(T/'requests.jsonl').read_text().splitlines()];byphase=collections.Counter();missing=[];API={}
 for r in csv.DictReader(next((T/'activity').rglob('*hip_api_trace.csv')).open()):
  c=int(r['Correlation_Id']);s,e=int(r['Start_Timestamp']),int(r['End_Timestamp']);fn=r['Function'];API[c]=(s,e,fn)
  if c not in unmatched:continue
  for row in rows:
   t=row['times_ns']
   if t['gen_sent']<=s<=t['DONE']:
    phase='PP'if s<t['first_T']else('decode'if s<t['last_T']else'drain');byphase[(row['tag'],phase)]+=1
    missing.append(dict(tag=row['tag'],phase=phase,correlation=c,function=fn));break
  else:raise AssertionError(('unmatched API outside requests',c))
 assert len(missing)==425 and dict(byphase)=={('actual-tool-prime','PP'):283,('equal-prefix','PP'):142}
 targets=('C04-512','FIRST-actual-tool-append97');windows={};buckets={};before_api=[];missing_back=[]
 for row in rows:
  if row['tag']not in targets:continue
  t=row['times_ns']
  for phase,(lo,hi)in{'PP_and_TTFT':(t['gen_sent'],t['first_T']),'emitted_decode':(t['first_T'],t['last_T'])}.items():
   name=row['tag']+'/'+phase;windows[name]=(lo,hi);buckets[name]=collections.defaultdict(list)
 for r in csv.DictReader(next((T/'activity').rglob('*kernel_trace.csv')).open()):
  s,e=int(r['Start_Timestamp']),int(r['End_Timestamp']);c=int(r['Correlation_Id']);family=u.family(r['Kernel_Name'])
  for name,(lo,hi)in windows.items():
   if e<=lo or s>=hi:continue
   if c not in API:missing_back.append(c)
   elif s<API[c][0]:before_api.append(dict(section=name,correlation=c,kernel=r['Kernel_Name'],kernel_start=s,API_start=API[c][0]))
   buckets[name][(family,r['Agent_Id'])].append((max(s,lo),min(e,hi)))
 assert not missing_back and not before_api
 sections={}
 for name,(lo,hi)in windows.items():
  fam=collections.defaultdict(list);owners=collections.defaultdict(list)
  for(f,a),xs in buckets[name].items():fam[f].extend(xs);owners[a].extend(xs)
  families=[dict(family=f,count=len(xs),sum_ms=u.dur(xs)/1e6,union_ms=u.dur(u.merged(xs))/1e6,
   owners={a:dict(count=len(v),union_ms=u.dur(u.merged(v))/1e6)for(ff,a),v in buckets[name].items()if ff==f})for f,xs in fam.items()]
  families.sort(key=lambda x:x['union_ms'],reverse=True)
  sections[name]=dict(wall_ms=(hi-lo)/1e6,families=families,all_target_launches_have_kernel_correlation=True,
   all_target_kernels_have_API_correlation=True,kernels_start_after_correlated_API=True,
   family_unions_may_overlap_each_other=True,not_independently_removable_time=True)
 result=dict(status='ROOT_T1_PROFILE_TARGET_BIDIRECTIONAL_CORRELATION_SCOPE_PASS',trace_analysis_sha256=sha(report),
  unmatched_launches=missing,unmatched_counts=[dict(tag=k[0],phase=k[1],count=v)for k,v in byphase.items()],
  target_sections=sections,main_targets_have_no_unmatched_launches=True,
  excluded_prime_and_equal_prefix_PP_have_incomplete_kernel_records=True,
  complete_trace_zero_loss_claim=False,
  limits=['No exposed dropped-record counter. Bidirectional target correlations are evidence for the selected targets, not proof of universal trace losslessness.',
   'Do not derive complete prefill attribution for prime6747 or equal-prefix3185 from these traces.',
   'Family unions and owner unions overlap; their sum is not wall time or removable speedup.'])
 dest=A/'t1-pw2-default-profile-v2-correlation-scope-root.json';dest.write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(dict(status=result['status'],sha256=sha(dest),unmatched_counts=result['unmatched_counts'],targets=list(sections))))
 for name,s in sections.items():print(json.dumps(dict(section=name,wall_ms=s['wall_ms'],top_families=[{k:v for k,v in x.items()if k!='owners'}for x in s['families'][:8]])))
if __name__=='__main__':main()
