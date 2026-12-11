#!/usr/bin/env python3
"""Root replay of clean R1 long-context raw protocol, resources and actual recovery."""
from pathlib import Path
import collections,hashlib,json,math,statistics,subprocess,sys,tarfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
N='t1-longcontext-baseline-matrix-v1';D=A/N;RAW=A/(N+'-raw');H=RAW/'harness';R=RAW/'run';O=R/'00-R1'
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines() if s]
def main():
 assert not sys.flags.optimize
 receipt=read(A/(N+'-archive-receipt.json'));archive=A/(N+'-receipts.tar.gz')
 assert receipt['sha256']==sha(archive)=='a9abf007886fb42fdbc5e45f0fa4c0dd20642af3aa2d7a055c5f9f952fa56dba'
 assert receipt['bytes']==archive.stat().st_size==4784674 and receipt['files']==300
 assert receipt['job_exit']==receipt['lease_exit']=='0'
 files={str(p.relative_to(RAW)):sha(p) for p in RAW.rglob('*') if p.is_file()}
 seen=set()
 with tarfile.open(archive,'r:gz') as t:
  for m in t:
   assert m.isfile() and not Path(m.name).is_absolute() and '..' not in Path(m.name).parts and m.name not in seen
   assert hashlib.file_digest(t.extractfile(m),'sha256').hexdigest()==files[m.name];seen.add(m.name)
 assert seen==set(files) and len(files)==300
 assert sha(H/'manifest.json')==sha(D/'manifest.json')=='d4399671f011a35f188188373ada2e57a1fa414e716963af5e7f4fc8ae5f40ba'
 m=read(D/'manifest.json');assert m['frozen'] and not m['draft'] and len(m['files'])==250
 for n,pin in m['files'].items():assert sha(H/n)==sha(D/n)==pin,n
 assert sha(A/(N+'-root-review.json'))=='70ff478af246413569808827ca882d5e1f7a02b7f45084da5202610a5763e418'
 assert all((H/n).read_text().strip()=='0' for n in ('job.exit','lease.exit'))
 assert not (R/'failure.json').exists() and not (O/'failure.json').exists()
 sys.path.insert(0,str(D));import checks,protocol,runtime as rc
 metadata=rc.metadata();fixture=checks.fixture_metadata(D);cache=checks.cache_layout(D)
 assert metadata['status']=='CANONICAL_SELECTED_V4_SOURCE_METADATA_PASS'
 assert read(R/'prerequisites.json')['canonical_build_libraries']==rc.BUILD['complete_static_libraries']
 # Fresh child is required by the original renderer, avoiding imported tokenizer state.
 p=subprocess.run([sys.executable,'-B',str(D/'reproduce_prompts.py'),str(A/'tokenizer-i10-verified')],capture_output=True,text=True,check=True,timeout=120)
 rendered=json.loads(p.stdout);assert rendered==read(D/'host-review.json')['renderer_replay']
 evidence=checks.validate(O,D);assert evidence==read(O/'runtime-evidence.json')
 summary=read(R/'summary.json');assert summary['status']=='STOCK_T1_LONGCONTEXT_BASELINE_MATRIX_COMPLETE'
 assert summary['runtime_evidence_sha256']==sha(O/'runtime-evidence.json')
 assert summary['measured']==[r for r in evidence['results'] if not r['warmup']]
 assert summary['requests']==12 and summary['measured_requests']==10 and summary['fresh_engine_count']==1
 native=rows(O/'requests.jsonl');inputs=rows(O/'inputs.jsonl');wire=rows(O/'protocol.jsonl')
 ident=read(O/'identity.json');assert ident['elf']==rc.ELF and ident['host_pid']>1
 assert ident['container_id']==(O/'container.cid').read_text().strip()
 command=read(O/'command.json');cfg=read(O/'configuration.json');env=read(O/'runtime-environment.json')
 args=read(D/'native-args.json');assert command[command.index('--entrypoint')+3:]==['--serve']+args==['--serve']+cfg['inference_args']
 assert '--loop-adapter' not in command and '--prefill-pipe' not in command and '--no-prefill-borrow' in command
 assert str(rc.BINARY)+':/stock-t1-engine:ro' in command
 expected={k:v for k,v in rc.flags('C0').items() if k.startswith(rc.PREFIXES)}
 expected['HIP_VISIBLE_DEVICES']='0,1,2,3'
 assert rc.controls(command)==cfg['controlled_native_env']==env['controlled']==expected
 assert not any(k in expected for k in rc.FORBIDDEN)
 assert not any(k.startswith('STRATA_STATE_HASH') for k in expected)
 assert cfg['ELF']==rc.ELF and cfg['commit']==rc.COMMIT and not cfg['reserves_changed'] and not cfg['KNOWN_PP4']
 info={}
 for e in wire:
  if e['tag'] is None and e['line'].startswith('INFO '):info.update(v.split('=',1) for v in e['line'].split()[1:] if '=' in v)
 assert info==read(O/'info.json') and 'loop_passes' not in info
 for k,v in dict(context='393216',kv='int8',kv_resident='32768',spec='6',mtp_max='2',lookup='0',prefill_cap='4096',prefill_stages='4',prefill_pipe='0',expert_slots='15944').items():assert info[k]==v
 assert [e['line'] for e in wire if e['tag'] is None and e['line'].startswith('READY ')]==['READY 393216 stop']
 quit=read(O/'protocol-pass.json');assert quit['natural_quit'] and quit['natural_eof'] and quit['quit_exit']==0
 assert set(e['tag'] for e in wire)=={None}|{r['tag'] for r in native}
 native_compact=[];pp_intervals={}
 for index,(r,x) in enumerate(zip(native,inputs)):
  tag,key,n,cap,ckpt=checks.PLAN[index]
  assert x['tag']==r['tag']==tag and x['options']==checks.OPTIONS
  ev=[e for e in wire if e['tag']==tag];it=iter(ev)
  def take():
   e=next(it);return e['received_monotonic'],e['line'].split()
  parsed=protocol.receive(take,n,cap);assert list(it)==[]
  for k,v in parsed.items():
   if k not in ('first_monotonic','last_monotonic','done_monotonic'):assert r[k]==v,(tag,k)
  assert all(ev[j]['received_monotonic']<=ev[j+1]['received_monotonic'] for j in range(len(ev)-1))
  assert all(ev[j]['clocks']['monotonic_ns']<=ev[j+1]['clocks']['monotonic_ns'] for j in range(len(ev)-1))
  for key,a,b in [('decode_emission_ms','last_monotonic','first_monotonic'),('drain_tail_ms','done_monotonic','last_monotonic')]:
   assert math.isclose(r[key],1000*(parsed[a]-parsed[b]),abs_tol=1e-8)
  assert math.isclose(r['wall_ms']-r['ttft_ms'],1000*(parsed['done_monotonic']-parsed['first_monotonic']),abs_tol=1e-8)
  ts=[e for e in ev if e['line'].startswith('T ')];done=[e for e in ev if e['line'].startswith('DONE ')]
  assert len(done)==1 and len(ts)==len(r['tokens'])
  ns=r['times_ns'];assert ns['first_T']==ts[0]['clocks']['monotonic_ns'] and ns['last_T']==ts[-1]['clocks']['monotonic_ns'] and ns['DONE']==done[0]['clocks']['monotonic_ns']
  assert ns['gen_sent']<ns['first_T']<=ns['last_T']<=ns['DONE']
  assert abs(r['ttft_ms']-(ns['first_T']-ns['gen_sent'])/1e6)<0.5
  calculated=dict(pp_native_tps=1000*n/r['pp_ms'],batched_PP_tps=1000*(n-1)/r['pp_ms'],
   tg_native_tps=1000*len(r['tokens'])/r['tg_ms'],
   tg_wire_postfirst_tps=1000*(len(r['tokens'])-1)/r['decode_emission_ms'] if r['decode_emission_ms']>0 else None)
  assert all(r[k]==v for k,v in calculated.items())
  pps=[e for e in ev if e['line'].startswith('PP ')];prev_ms=0;prev_tokens=0;segments=[]
  for e in pps:
   w=e['line'].split();assert len(w)==5
   count,total,ms=int(w[1]),int(w[2]),float(w[3]);assert total==n and ms>prev_ms
   segments.append(dict(completed_tokens=count,chunk_tokens=count-prev_tokens,cumulative_reported_ms=ms,
    interval_reported_ms=ms-prev_ms,interval_tps=1000*(count-prev_tokens)/(ms-prev_ms),
    received_monotonic=e['received_monotonic']))
   prev_ms=ms;prev_tokens=count
  assert abs(prev_ms-r['pp_ms'])<=1.1
  pp_intervals[tag]=segments
  compact={k:v for k,v in r.items() if k not in ('tokens','text','pp_progress')}
  compact.update(output_tokens=len(r['tokens']),actual_MTP_acceptance=r['accepted']/r['offered'] if r['offered'] else None,
   pp_chunks=len(segments),PP_chunk_interval_median_ms=statistics.median(s['interval_reported_ms'] for s in segments))
  native_compact.append(compact)
 resources=rows(O/'resources.jsonl')
 assert len(resources)==22 and all(e['kfd_pid']==ident['host_pid'] for e in resources)
 assert all(resources[j]['clocks']['monotonic_ns']<resources[j+1]['clocks']['monotonic_ns'] for j in range(21))
 for r in native[2:]:
  before=next(e for e in resources if e['tag']=='BEFORE_'+r['tag'])
  after=next(e for e in resources if e['tag']=='AFTER_'+r['tag'])
  assert before['clocks']['monotonic_ns']<r['times_ns']['gen_sent']<r['times_ns']['DONE']<after['clocks']['monotonic_ns']
 compose='3ca29cf1a5d95379ef5f0d47a01643e7c958bb99f847bc2da8ba023b11ebd763'
 recovery=read(H/'lease-recovery.json')
 assert recovery==dict(actual_ELF=rc.ELF,automatic_I15_fallback=False,experiment_success=True,inner_exit=0,
  selected_compose_sha256=compose,status='SELECTED_T1_VERIFIED_AFTER_EXPERIMENT')
 assert read(R/'lease-restore-selection.json')==dict(automatic_I15_fallback=False,compose_sha256=compose,empty_KFD=True,selected_ELF=rc.ELF,selection_unchanged=True)
 identities={}
 for loc in ('harness/lease-before-identity.json','run/lease-before-under-lock.json','run/lease-restored-under-lock.json','harness/lease-restored-identity.json'):
  v=read(RAW/loc);assert v['status']=='ACTUAL_SELECTED_STOCK_T1_IDENTITY_PASS' and v['actual_elf']==rc.ELF and v['commit']==rc.COMMIT
  assert v['compose_sha256']==compose and v['qualification_sha256']=='b54a35d88623114af8089c6a37c8354e7e5f393217119501c7b061dd3c3e3554'
  assert v['config_sha256']=='b6bc36d5f70912ae91f8358512993d772193fb69316f300f15b295fc568afafc'
  assert v['exact_native_args'] and v['exact_control_environment'] and v['physical_expert_slots']==checks.SLOTS
  assert v['logical_layers']==48 and v['owners']==4 and not v['loop_adapter'] and v['native_MTP_width']==2
  h=v['authenticated_health'];assert h['loaded'] and not h['busy'] and h['queued']==0 and h['authenticated'] and h['unauthenticated']==401
  assert all(x['readonly'] for x in v['readonly_mounts']);identities[loc]=v
 assert rc.ELF in (R/'restored').read_text() and 'Authenticated text smoke passed; unauthenticated API rejected' in (R/'restore.log').read_text()
 paired={}
 for n in checks.LENGTHS:
  left,right=[r for r in native if r['n']==n];s1,s2=pp_intervals[left['tag']],pp_intervals[right['tag']]
  assert len(s1)==len(s2)
  quarters=[]
  for q in range(4):
   a=len(s1)*q//4;b=len(s1)*(q+1)//4
   quarters.append(dict(chunk_range=[a,b],cap256_ms=sum(s['interval_reported_ms'] for s in s1[a:b]),
    cap512_ms=sum(s['interval_reported_ms'] for s in s2[a:b])))
  paired[str(n)]=dict(PP_tps=[left['pp_native_tps'],right['pp_native_tps']],
   actual_output_tokens=[len(left['tokens']),len(right['tokens'])],TG_tps=[left['tg_native_tps'],right['tg_native_tps']],
   PP_time_difference_percent=100*(right['pp_ms']/left['pp_ms']-1),
   same_output_IDs_observed=left['tokens']==right['tokens'],output_equality_was_not_a_gate=True,PP_quarters=quarters)
 report=dict(status='ROOT_T1_LONGCONTEXT_BASELINE_RAW_REPLAY_PASS',packet=N,archive_sha256=sha(archive),
  archive_bytes=archive.stat().st_size,raw_files_verified=len(files),raw_files=files,input_manifest_sha256=sha(D/'manifest.json'),
  actual_ELF=rc.ELF,commit=rc.COMMIT,metadata=metadata,fixture=fixture,renderer_replay=rendered,
  runtime_identity=ident,environment=env,INFO=info,native_requests=12,measured_requests=10,
  full_input_IDs_output_DONE_MTP_PP_timestamps_replayed=True,results=native_compact,
  per_length_observations=paired,PP_chunk_intervals=pp_intervals,cache_payload_layout=cache,
  VRAM_boundary_ledger=evidence['VRAM_boundary_ledger'],
  minimum_observed_boundary_free_bytes=evidence['minimum_observed_boundary_free_bytes'],
  actual_selected_T1_recovery=True,recovery=recovery,recovery_identities=identities,
  sustained_requested_caps_observed={r['tag']:len(r['tokens'])==r['cap'] for r in native[2:]},
  no_natural_EOS_suppression=True,AgentOps_task_quality_or_tests_pass_claim=False,
  causal_performance_gain_claim=False,production_promoted=False,
  limitations=['One fresh process and one sample per length/cap; fixed order, no confidence interval.',
   'KV-cold ckpt0/resume0; physical file-cache coldness is not claimed.',
   'All ten measured requests naturally ended before requested 256/512 output caps; TG is short output, not sustained.',
   'Constructed unique canonical-source context retains a real AgentOps task, but no tools or golden tests execute here.',
   'DECODE_TIMING is enabled; heavy state/profiler observers are absent.',
   'Observed PP variation is retained; PP chunk receipts alone do not identify its cause.',
   'VRAM/GTT/RSS values are boundary samples, not peaks. Native expert payload bytes exclude other allocations.',
   'CPU waits and GPU timings overlap; window cost and cache counters are not additive removable latency.'])
 out=A/(N+'-root-analysis.json');assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(dict(status=report['status'],output=str(out),sha256=sha(out),native_requests=12,
  per_length_observations=paired,minimum_boundary_free_MiB={k:v/2**20 for k,v in evidence['minimum_observed_boundary_free_bytes'].items()},
  sustained_requested_caps_observed=report['sustained_requested_caps_observed'])))
if __name__=='__main__':main()

