#!/usr/bin/env python3
"""One host-only C3 derivative: same actual ELF, two processes, 7+32 cold resets."""
from pathlib import Path
import difflib,hashlib,json,shutil,subprocess,sys
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
OLDNAME='t1-qengine-c-phase-heap-diagnostic-v3';OLD=A/(OLDNAME+'.draft')
NAME='t1-qengine-c-phase-heap-repeat-v1';OUT=A/(NAME+'.draft')
PINS={
 'donor_manifest':'2eceb42b6cbd70e8a2fa3d1ac5eabb96757437dd7060b813194bdc25f2fd43bd',
 'c3_root':'e8f3b7d62b9403fa46082530d0ad5e9f8dc23f84de14508100b63d8d33d9bb38',
 'c3_independent':'68073afe56bc21f76d6e4ff01358ca74dbcbea242aaeb304f546d6846cddeb54',
 'c3_physical':'fb9dfd43277210aef3ccda2df7f8d21a42c8beb0f4b3906917c2f742b6af0bd4',
 'selected_identity':'0bfd86ae5fc8b95d2c3f23b9c22035fa75e99ec7782720416cdad25733ed43c7',
 'candidate_ELF':'64f6440b92b2a819f525705a2edd53e9bf7e6dfe8b25ff3ce0c4e68d958eb05d'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def put(p,x):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
def cp(p,q):q=Path(q);q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
def pinned(p,pin):assert Path(p).is_file()and not Path(p).is_symlink()and sha(p)==pin,str(p)
def once(s,old,new):assert s.count(old)==1,(old,s.count(old));return s.replace(old,new)
def edit(n,old,new):p=OUT/n;p.write_text(once(p.read_text(),old,new))
def main():
 assert not OUT.exists();pinned(OLD/'manifest.json',PINS['donor_manifest']);m=read(OLD/'manifest.json')
 for n,pin in m['files'].items():
  q=Path(n);assert not q.is_absolute()and '..'not in q.parts;pinned(OLD/q,pin)
 identity=A/(OLDNAME+'-raw/harness/lease-restored-identity.json');pinned(identity,PINS['selected_identity'])
 proofs={'c3-root-analysis.json':(A/(OLDNAME+'-root-analysis.json'),PINS['c3_root']),
  'c3-independent-review.json':(A/(OLDNAME+'-independent-review.json'),PINS['c3_independent']),
  'c3-physical-observation.json':(A/(OLDNAME+'-physical-observation-v1.json'),PINS['c3_physical'])}
 for p,pin in proofs.values():pinned(p,pin)
 OUT.mkdir()
 for n in m['files']:
  if n not in('host-review.json','derivation.json','README_RU.md','references/preparer.py'):cp(OLD/n,OUT/n)
 cp(OLD/'references/preparer.py',OUT/'references/c3-preparer.py')
 cp(OLD/'manifest.json',OUT/'references/c3-draft-manifest.json');cp(OLD/'wire.py',OUT/'references/c3-wire.py')
 cp(Path(__file__),OUT/'references/preparer.py')
 for n,(p,pin)in proofs.items():cp(p,OUT/'prerequisites'/n)
 cp(identity,OUT/'lease-binding/fresh-selected-identity.json')
 # Runtime CPU/source fences remain those of the same actually built C3 ELF.
 for n in('runtime.py','driver.py','host_check.py','bind.py'):
  p=OUT/n;p.write_text(p.read_text().replace(OLDNAME,NAME).replace('C_PHASE_HEAP_V3','C_PHASE_HEAP_REPEAT_V1').replace('diagnostic15635','repeat_reset'))
 edit('binding_contract.py',"binding['name']=='"+OLDNAME+"'","binding['name']=='"+NAME+"'")
 b=read(OUT/'binding.json');b['name']=NAME;put(OUT/'binding.json',b)
 edit('policy.py',"'STRATA_UD_T1_PP_STAGE_WITNESS':'1'","'STRATA_UD_T1_PP_STAGE_WITNESS':'0'")
 with(OUT/'policy.py').open('a')as f:f.write("\nREPEAT_TAGS=[f'repeat-C04-{i:02d}'for i in range(32)]\nDIAG_TAGS+=REPEAT_TAGS\n")
 # Save every external snapshot before rejecting a low reserve; no next GEN.
 edit('wire.py',"def command(base):",'''def physical_floor(x):
 assert x['boundary_only']and set(x['gpus'])=={'card1','card2','card3','card4'}
 free={}
 for owner in range(4):
  card='card'+str(owner+1);g=x['gpus'][card]
  assert 0<=g['mem_info_vram_used']<=g['mem_info_vram_total']
  free[card]=g['mem_info_vram_total']-g['mem_info_vram_used'];floor=(1600 if owner==0 else 2300)*2**20
  if free[card]<floor:raise RuntimeError('C_REPEAT_PHYSICAL_RESERVE_FLOOR: '+json.dumps(dict(tag=x['tag'],owner=owner,card=card,free_bytes=free[card],floor_bytes=floor)))
 return free
def record_boundary(mem,tag):
 x=snapshot(tag);mem.write(json.dumps(x)+'\\n');mem.flush();physical_floor(x);return x
def command(base):''')
 edit('wire.py',"assert suite=='diagnostic15635'","assert suite=='repeat_reset'")
 edit('wire.py',"   mem.write(json.dumps(snapshot('READY'))+'\\n')","   record_boundary(mem,'READY')")
 edit('wire.py',"rows.append(row);f.write(json.dumps(row)+'\\n');mem.write(json.dumps(snapshot(tag))+'\\n');put", "rows.append(row);f.write(json.dumps(row)+'\\n');put")
 edit('wire.py',"    err.write('T1_REQUEST_END '+tag+'\\n');err.flush()", "    err.write('T1_REQUEST_END '+tag+'\\n');err.flush()\n    record_boundary(mem,tag)\n    assert row['finish']=='length'and len(row['tokens'])==cap,(tag,'full output cap required')")
 edit('wire.py',"   assert [r['tag']for r in rows]==tags",'''   # Additional bounded sequence; original seven requests above are byte-exact.
   for tag in policy.REPEAT_TAGS:
    repeated=gen(tag,cases['C04'],2,False)
    assert repeated['resume']==repeated['reused']==0 and repeated['read_n']==repeated['n']==241
   assert [r['tag']for r in rows]==tags''')
 edit('wire.py','C_HOLD_V2_BOUNDED_CAP_DIAGNOSTIC_ARM_MEASURED','C_PHASE_HEAP_REPEAT_V1_ARM39_FULL_CAPS_MEASURED')
 edit('runtime.py',"b['order']==['C0','N1','N1','C0']", "b['order']==['C0','N1']")
 edit('runtime.py'," kit=read(D/'lease-binding/kit-manifest.json');",''' c3=read(D/'prerequisites/c3-root-analysis.json');ind=read(D/'prerequisites/c3-independent-review.json')
 assert c3['status']=='ROOT_C3_HEAP_HELD_VS_PHASE_28_REQUESTS_EXACT_DIAGNOSTIC_PASS'
 assert c3['candidate_ELF']==ELF and c3['C_not_qualified']and c3['all_requests_generated_full_caps']
 assert ind['status']=='INDEPENDENT_C3_BOUNDED28_EXACT_PASS_PHYSICAL_STEADY_STATE_UNRESOLVED'
 assert ind['allocator_cache_vs_leak_or_accounting_unresolved']and not ind['durable_404MiB_per_owner_gain_proven']
 assert b['WITNESS']==0 and b['repeats']==32 and b['requests_per_process']==39
 kit=read(D/'lease-binding/kit-manifest.json');''')
 edit('runtime.py','BACKING_and_WITNESS_ON_both=True','BACKING_ON_both=True,WITNESS_OFF_both=True')
 # Keep native state/protocol and phase-ledger modules byte-exact; disable only PP240 witness.
 edit('diagnostic_evidence.py',"env['STRATA_UD_T1_PP_STAGE_BACKING']==env['STRATA_UD_T1_PP_STAGE_WITNESS']=='1'", "env['STRATA_UD_T1_PP_STAGE_BACKING']=='1'and env['STRATA_UD_T1_PP_STAGE_WITNESS']=='0'")
 edit('diagnostic_evidence.py'," assert not list(work.glob('first-logits.*'))and 'strata known PP4:'not in log", " assert not list(work.glob('first-logits.*'))and 'strata known PP4:'not in log\n assert not witness_evidence.records(log),'PP240 boundary witness must remain disabled'")
 edit('diagnostic_evidence.py',"assert row['finish']in('length','stop')and", "assert row['finish']=='length'and len(row['tokens'])==row['cap']and")
 edit('diagnostic_evidence.py',"  if row['tag'].startswith('prefix-'):",'''  if row['tag']in policy.REPEAT_TAGS:
   reset=next(x for x in inputs if x['tag']=='reset-C04-256')
   assert inp['ids']==reset['ids']and inp['n']==row['n']==row['read_n']==241
   assert not row['ckpt']and row['cap']==2 and row['resume']==row['reused']==0
   assert all(int(x['state']['L'])==242 for x in committed[row['tag']])
  if row['tag'].startswith('prefix-'):''')
 edit('diagnostic_evidence.py',"  boundary_witness=witness_evidence.validate(out,arm,checks.section),", "  boundary_witness_disabled=True,boundary_witness_records=0,\n  repeated_reset_comparisons=repeat_compare(rows,committed,raw),\n  external_physical=physical_observations(work),")
 edit('diagnostic_evidence.py',"  boundary_witness=witness_evidence.compare(a['boundary_witness'],b['boundary_witness']),", "  boundary_witness_compared=False,")
 with(OUT/'diagnostic_evidence.py').open('a')as f:f.write('''
def repeat_compare(rows,committed,raw):
 base=next(r for r in rows if r['tag']==policy.REPEAT_TAGS[0]);differences=[];raw_differences=[]
 for row in rows:
  tag=row['tag']
  if tag not in policy.REPEAT_TAGS[1:]:continue
  for key in policy.MATCHED_KEYS:
   if key!='tag'and row[key]!=base[key]:differences.append(dict(tag=tag,field=key,left=base[key],right=row[key]))
  differences.extend(dict(tag=tag,scope='committed_owner_state',**v)for v in checks.state_diff(committed[base['tag']],committed[tag]))
  raw_differences.extend(dict(tag=tag,**v)for v in checks.state_diff(raw[base['tag']],raw[tag]))
 return dict(exact=not differences,differences=differences,raw_state_differences=raw_differences,comparisons=31)

def physical_observations(work):
 samples=h.records(work/'resources.jsonl');assert [x['tag']for x in samples]==['READY']+policy.DIAG_TAGS
 repeated=samples[-32:];before=samples[-33];owners={}
 for owner in range(4):
  card='card'+str(owner+1);used=[x['gpus'][card]['mem_info_vram_used']for x in samples]
  free=[x['gpus'][card]['mem_info_vram_total']-x['gpus'][card]['mem_info_vram_used']for x in samples]
  tail=[x['gpus'][card]['mem_info_vram_used']for x in repeated];prior=before['gpus'][card]['mem_info_vram_used']
  owners[str(owner)]=dict(card=card,all_used_bytes=used,all_free_bytes=free,
   repeat_used_bytes=tail,repeat_step_bytes=[b-a for a,b in zip([prior]+tail[:-1],tail)],
   repeat_growth_bytes=tail[-1]-prior,last8_span_bytes=max(tail[-8:])-min(tail[-8:]),
   last8_net_growth_bytes=tail[-1]-tail[-8],minimum_observed_free_bytes=min(free),
   required_floor_bytes=(1600 if owner==0 else 2300)*2**20)
 return dict(tags=[x['tag']for x in samples],owners=owners,boundary_samples_only=True,
  physical_reserve_checked_before_every_next_request=True,allocator_plateau_or_leak_established=False,
  durable_404MiB_saving_claim=False,timing_is_not_speed_qualification=True)
''')
 # Two fresh processes: the matched control provides inputs, never a timing ABBA claim.
 edit('driver.py','Four fresh same-new-ELF processes; held control first, no new quality claim.','Two fresh same-C3-ELF processes; 7 original plus 32 cold resets, no speed claim.')
 edit('driver.py',"enumerate(('C0','N1','N1','C0'))", "enumerate(('C0','N1'))")
 edit('driver.py',"  boundaries=all(x['evidence']['boundary_witness']['within_retirement_hashes_unchanged']\n   and x['evidence']['boundary_witness']['observed_prefill_residuals_finite']for x in results)\n  exact=boundaries and all(x['exact']and x['boundary_witness']['boundary_hashes_equal']for x in comparisons)", "  exact=all(x['exact']for x in comparisons)and all(x['evidence']['repeated_reset_comparisons']['exact']for x in results)")
 edit('driver.py','BOUNDED_DIAGNOSTIC28_EXACT_PASS','BOUNDED_REPEAT78_EXACT_PASS');edit('driver.py','BOUNDED_DIAGNOSTIC28_EXACT_FAIL','BOUNDED_REPEAT78_EXACT_FAIL')
 edit('driver.py',"requests=28,fresh_processes=4,order=['C0','N1','N1','C0']", "requests=78,fresh_processes=2,order=['C0','N1'],original_requests_per_process=7,cold_C04_cap2_repeats_per_process=32")
 edit('driver.py','BACKING_and_WITNESS_ON_all=True','BACKING_ON_all=True,WITNESS_OFF_all=True')
 edit('driver.py','witness_timing_neutral=False,first_logits_available=False,held_backing_saving_claim=False', 'boundary_witness_enabled=False,state_hash_observer_still_enabled=True,first_logits_available=False,held_backing_saving_claim=False,\n    ABBA_claim=False,speed_qualification=False,bounded_physical_steady_state_qualification=False')
 edit('driver.py',"'C heap diagnostic differed; all bounded raw observations retained'", "'C heap repeated reset differed; all bounded raw observations retained'")
 # Host checks preserve seven original requests and all protocol/state oracles.
 edit('host_check.py','len(policy.DIAG_TAGS)==7',"len(policy.DIAG_TAGS)==39 and policy.REPEAT_TAGS==[f'repeat-C04-{i:02d}'for i in range(32)]")
 old="  start=old.index('    fixed=json.loads((D/');end=old.index(\"   assert [r['tag']for r in rows]==tags\",start)\n  expected=''.join(line[1:]+'\\n'for line in old[start:end].splitlines()).replace('candidate-build/prompt-ids.json','prompt-ids.json')\n  start=wire.index('   fixed=json.loads((D/');end=wire.index(\"   assert [r['tag']for r in rows]==tags\",start)\n  assert wire[start:end]==expected,'seven-request schedule drift'"
 # Actual existing host_check indentation is one space, independent of generator indentation.
 old='\n'.join(line[1:]for line in old.splitlines())
 new=''' old=(D/'references/c3-wire.py').read_text()
 start=old.index('   fixed=json.loads((D/');end=old.index("   assert [r['tag']for r in rows]==tags",start)
 expected=old[start:end];start=wire.index('   fixed=json.loads((D/');end=wire.index('   # Additional bounded sequence;',start)
 assert wire[start:end]==expected,'original seven-request schedule drift'
 extension=wire[end:wire.index("   assert [r['tag']for r in rows]==tags",end)]
 assert extension=="   # Additional bounded sequence; original seven requests above are byte-exact.\\n   for tag in policy.REPEAT_TAGS:\\n    repeated=gen(tag,cases['C04'],2,False)\\n    assert repeated['resume']==repeated['reused']==0 and repeated['read_n']==repeated['n']==241\\n"
 assert wire.count('record_boundary(mem,')==3 and "record_boundary(mem,'READY')"in wire
 assert wire.index('    record_boundary(mem,tag)')<wire.index('    return row')
 assert "row['finish']=='length'and len(row['tokens'])==cap"in wire'''
 edit('host_check.py',old,new)
 edit('host_check.py',"f['STRATA_UD_T1_PP_STAGE_BACKING']==f['STRATA_UD_T1_PP_STAGE_WITNESS']=='1'", "f['STRATA_UD_T1_PP_STAGE_BACKING']=='1'and f['STRATA_UD_T1_PP_STAGE_WITNESS']=='0'")
 edit('host_check.py',"'STRATA_UD_T1_PP_STAGE_HOLD','STRATA_UD_T1_PP_STAGE_HEAP')}", "'STRATA_UD_T1_PP_STAGE_HOLD','STRATA_UD_T1_PP_STAGE_HEAP','STRATA_UD_T1_PP_STAGE_WITNESS')}")
 edit('host_check.py'," diff=[(a,b)for a,b in zip(*commands)if a!=b]",''' import io
 sample=dict(tag='host-fixture',boundary_only=True,gpus={
  'card'+str(o+1):dict(mem_info_vram_total=16*2**30,mem_info_vram_used=16*2**30-(1600 if o==0 else 2300)*2**20,mem_info_gtt_used=0)for o in range(4)})
 assert list(mod.physical_floor(sample).values())==[1600*2**20]+[2300*2**20]*3
 rejected=[]
 for owner in range(4):
  bad=json.loads(json.dumps(sample));bad['gpus']['card'+str(owner+1)]['mem_info_vram_used']+=1;mem=io.StringIO()
  with patch.object(mod,'snapshot',return_value=bad):
   try:mod.record_boundary(mem,'host-fixture')
   except RuntimeError as e:assert str(e).startswith('C_REPEAT_PHYSICAL_RESERVE_FLOOR:');rejected.append(owner)
   else:raise AssertionError('below-floor boundary admitted')
  assert json.loads(mem.getvalue())==bad,'failing snapshot must be retained before rejection'
 assert rejected==list(range(4))
 assert h.sha(D/'stage_ledger_core.py')==h.sha(OLD_CORE:=D/'references/c3-stage-ledger.py')
 diff=[(a,b)for a,b in zip(*commands)if a!=b]''')
 edit('host_check.py','witness_and_state_hash_synchronization_can_hide_original_nondeterminism=True','PP240_witness_disabled=True,state_hash_synchronization_can_hide_original_nondeterminism=True')
 edit('host_check.py','unchanged_boundary_witness_parser=True,','unused_boundary_witness_parser_preserved=True,repeat_count=32,full_caps_required=True,\n  physical_floor_equal_allowed_and_minus_one_byte_rejected_all_owners=True,')
 cp(OLD/'stage_ledger_core.py',OUT/'references/c3-stage-ledger.py')
 b=read(OUT/'experiment-binding.json');b.update(status='C_PHASE_HEAP_REPEAT_V1_ACTUAL_BUILD_AND_SELECTED_R3_BOUND',name=NAME,
  mode='repeat_reset',order=['C0','N1'],WITNESS=0,repeats=32,requests_per_process=39,
  same_existing_actual_C3_candidate=True,no_new_CPU_build=True,selected_identity_sha256=PINS['selected_identity'],
  explicit_selected_identity_source=str(identity),ABBA_claim=False,speed_qualification=False,
  proof_files={p.relative_to(OUT).as_posix():sha(p)for folder in('prerequisites','lease-binding')for p in(OUT/folder).rglob('*')if p.is_file()})
 put(OUT/'experiment-binding.json',b)
 names=('binding_contract.py','runtime.py','wire.py','driver.py','bind.py','policy.py','diagnostic_evidence.py','host_check.py')
 changes={n:dict(donor_sha256=sha(OLD/n),new_sha256=sha(OUT/n))for n in names}
 put(OUT/'derivation.json',dict(status='C3_SAME_ELF_REPEAT_RESET_SOURCE_DRAFT',pins=PINS,changed_harness_files=changes,
  exact_original_seven_requests_then_32_cold_C04_cap2=True,two_fresh_processes=True,
  HEAP1_BACKING1_WITNESS0_KNOWN0_PW2_fixed=True,only_arm_delta='STRATA_UD_T1_PP_STAGE_HOLD',
  state_protocol_and_heap_phase_oracles_byte_exact=True,all_caps_required=True,
  immediate_external_physical_floor_MiB=[1600,2300,2300,2300],snapshot_saved_before_floor_exception=True,
  actual_candidate_build_and_source_unchanged=True,source_manifest_and_all9libs_and_fourGPUobjects_fences_preserved=True,
  separate_fresh_R3_identity_from_historical_CPU_identity=True,prior_failures_preserved=True,
  additional_GPU_kernels_or_allocation_changes=False,ABBA_claim=False,speed_or_quality_qualification=False,
  plateau_or_cache_or_leak_established=False,hardware_launched=False))
 (OUT/'references/c3-to-repeat-harness.patch').write_text(''.join(''.join(difflib.unified_diff((OLD/n).read_text().splitlines(True),(OUT/n).read_text().splitlines(True),fromfile='c3/'+n,tofile='repeat/'+n))for n in names))
 (OUT/'README_RU.md').write_text('''# C3: bounded repeated reset / WITNESS0

Same actual candidate ELF 64f6440b, прежние source/build receipts; новый бинарник не нужен. Recovery — qualified R3 d3d6/KNOWN1, свежий static readback 0bfd86ae после C3. Lease заново проверяет actual identity/idle перед STOP.

Два свежих процесса: C0 HOLD1, затем N1 HOLD0. HEAP1/BACKING1/WITNESS0/KNOWN0/PW2 фиксированы. Первые семь запросов, warmups, caps и ckpt=0 сохранены буквально. Далее 32 одинаковых cold C04 cap2 ckptfalse; каждый обязан resume=reused=0, read_n=241, finish=length и два output tokens. Всего 78 requests. Native protocol, committed state oracle и heap phase ledger неизменны. Дополнительно сравниваем одинаковые cap2 resets внутри каждого процесса; raw state differences сохраняются отдельно.

После READY и каждого DONE до следующего GEN сохраняется внешний sysfs VRAM/GTT snapshot и немедленно проверяется физический free floor 1600/2300/2300/2300 MiB. При нарушении или native failure новые запросы не отправляются; сохранён штатный STOP/drain/owned-container cleanup и R3 lease recovery. Контроль измеряет только границы requests, не transient peak.

WITNESS0 убирает PP240 witness, но committed/raw state observer остаётся. Это не полностью ненаблюдаемое исполнение. Проверяем plateau против продолжающегося роста external used; сохраняем per-request deltas и last8 span/net growth без заранее объявленного порога plateau. Сам факт успешного gate не доказывает durable404MiB saving. Никаких ABBA, speedqualification, AgentOps или production claims. Старые VMM FAIL не отменяются; heap28 PASS и observed sysfs growth сохранены prerequisites.

Новый contiguous slab не добавлен. Draft entrypoints exit64; root после review может вызвать bind.py --draft-manifest-sha256 EXACT. Binder только замораживает direct-relative tar; hardware запускает root через selected R3 lease.
''')
 def freeze():put(OUT/'manifest.json',dict(schema=NAME,draft=True,frozen=False,files={p.relative_to(OUT).as_posix():sha(p)for p in sorted(OUT.rglob('*'))if p.is_file()and p!=OUT/'manifest.json'}))
 freeze();result=subprocess.run([sys.executable,'-B',str(OUT/'host_check.py')],capture_output=True,text=True,timeout=120)
 if result.returncode:
  (A/(NAME+'-draft-host-failure.txt')).write_text(result.stdout+result.stderr);raise RuntimeError(result.stderr[-6000:])
 put(OUT/'host-review.json',json.loads(result.stdout));freeze()
 subprocess.run([sys.executable,'-B',str(OUT/'host_check.py')],check=True,stdout=subprocess.DEVNULL,timeout=120)
 print(json.dumps(dict(status='C_PHASE_HEAP_REPEAT_V1_DRAFT_HOST_PASS',path=str(OUT),manifest_sha256=sha(OUT/'manifest.json'),host_review_sha256=sha(OUT/'host-review.json'),files=len(read(OUT/'manifest.json')['files']),hardware_launched=False),indent=2))
if __name__=='__main__':main()
