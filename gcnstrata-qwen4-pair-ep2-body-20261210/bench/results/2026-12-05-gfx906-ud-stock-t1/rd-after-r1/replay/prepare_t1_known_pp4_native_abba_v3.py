#!/usr/bin/env python3
"""NC-only fixture isolation after the frozen v2 checkpoint-collision FAIL.

No native policy change, no staging, lease, GPU, HTTP or model launch here.
"""
from pathlib import Path
import ast,gzip,hashlib,json,shutil,subprocess,sys,tarfile,tempfile,traceback
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
OLD='t1-known-pp4-native-abba-v2';NAME='t1-known-pp4-native-abba-v3'
D=A/OLD;SRC=A/'t1_known_pp4_native_abba_v3_src';RAW=A/(OLD+'-raw')
OLD_MANIFEST='462103b4d5d5c0df6d85abe3e82247ddf76e6d16ee48420043c43d4cb146b3d3'
OLD_ARCHIVE='f91aaf0ee4c9a97f1e779329b311784cb1d3daec2f8777518b15fe393d62f131'
RAW_ARCHIVE='8f1e6e0225dee78027680b43c1ba8ca6dcb62840f18fd9ef8c305a8a69a235b4'
LAUNCHER='453d493c78a7dc115ac25dc4a095c8e141179ab252eb13a01bb4c6be97163719'
AMENDED={'runtime.py','driver.py','wire.py','checks.py','host_check.py','host-review.json','README_RU.md','source-review.json','donor-provenance.json'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def blob(x):return(json.dumps(x,indent=2,sort_keys=True)+'\n').encode()
def once(s,old,new):assert s.count(old)==1,old;return s.replace(old,new)
def verify(root,m):
 for n,pin in m['files'].items():
  p=root/n;assert not Path(n).is_absolute()and '..'not in Path(n).parts and p.is_file()and not p.is_symlink()
  assert sha(p)==pin and oct(p.stat().st_mode&0o777)==m['modes'][n],n
def tar_readback(archive,root,expected,modes=True):
 seen=set();pins={}
 with tarfile.open(archive,'r:gz')as t:
  for item in t:
   assert item.isfile()and item.name in expected and item.name not in seen;seen.add(item.name)
   assert not Path(item.name).is_absolute()and '..'not in Path(item.name).parts
   p=root/item.name;assert not p.is_symlink()and t.extractfile(item).read()==p.read_bytes()
   if modes:assert item.mode==p.stat().st_mode&0o777
   pins[item.name]=sha(p)
 assert seen==expected
 return pins
def main():
 assert not sys.flags.optimize
 out=A/NAME;work=A/(NAME+'.preparing');archive=A/(NAME+'-input.tar.gz');receipt_path=A/(NAME+'-input-receipt.json')
 assert not any(p.exists()for p in(out,work,archive,receipt_path))
 assert sha(D/'manifest.json')==OLD_MANIFEST and sha(A/(OLD+'-input.tar.gz'))==OLD_ARCHIVE
 old=read(D/'manifest.json');verify(D,old);tar_readback(A/(OLD+'-input.tar.gz'),D,set(old['files'])|{'manifest.json'})
 raw_archive=A/(OLD+'-receipts.tar.gz');raw_receipt=read(A/(OLD+'-archive-receipt.json'))
 assert raw_receipt['sha256']==sha(raw_archive)==RAW_ARCHIVE
 assert raw_archive.stat().st_size==raw_receipt['bytes']==1317300
 assert raw_receipt['files']==113 and raw_receipt['job_exit']==raw_receipt['lease_exit']=='1'
 raw_files={str(p.relative_to(RAW))for p in RAW.rglob('*')if p.is_file()};assert len(raw_files)==113
 raw_pins=tar_readback(raw_archive,RAW,raw_files,modes=False)
 before=read(RAW/'run/lease-before-under-lock.json');after=read(RAW/'run/lease-restored-under-lock.json')
 for x in(before,after):
  assert x['status']=='ACTUAL_SELECTED_STOCK_T1_IDENTITY_PASS'and x['actual_elf']=='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
  assert x['commit']=='9b506394674ac6165c06005c78295221365a50fa'
  assert x['authenticated_health']['authenticated']and not x['authenticated_health']['busy']and x['authenticated_health']['queued']==0
 for key in('release','commit','actual_elf','compose_sha256','qualification_sha256','config_sha256'):
  assert before[key]==after[key],key
 launcher=A/'launch_t1_packet.py';assert sha(launcher)==LAUNCHER and "t.extractall(D,filter='data')"in launcher.read_text()
 work.mkdir()
 def copy(src,n):
  p=work/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,p)
 def put(n,x):
  p=work/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(blob(x))
 for n in old['files']:copy(D/n,n)
 for n in sorted(AMENDED|{'manifest.json'}):copy(D/n,'failed-v2/'+n)
 copy(A/(OLD+'-input-receipt.json'),'failed-v2/input-receipt.json')
 copy(A/(OLD+'-archive-receipt.json'),'failed-v2/archive-receipt.json')
 for n in('requests.jsonl','protocol.jsonl','engine.log','inputs.jsonl','failure.json'):
  copy(RAW/'run/00-C0/00-T1'/n,'host-fixtures/failed-v2-control/'+n)
 for n in('failure.json','lease-before-under-lock.json','lease-restored-under-lock.json','lease-restore-selection.json'):
  copy(RAW/'run'/n,'failed-v2/run/'+n)
 copy(Path(__file__),'inputs/prepare-v3.py')
 for p in sorted(SRC.iterdir()):
  assert p.is_file()and not p.is_symlink();copy(p,'inputs/v3-templates/'+p.name)
 (work/'runtime.py').write_text(once((D/'runtime.py').read_text(),"m['schema']=='"+OLD+"'","m['schema']=='"+NAME+"'"))
 for n in('driver.py','host_check.py','README_RU.md'):copy(SRC/n,n)
 # Keep native transport, parser, identity, resource sampling and cleanup exact.
 wire=(D/'wire.py').read_text()
 wire=once(wire,'fixed8requests','one isolated5-or4-request fixture')
 wire=once(wire,'out,fixture,arm,*command=sys.argv[1:]','out,fixture,arm,suite,*command=sys.argv[1:]')
 wire=once(wire,'assert out.is_dir()and arm in rc.ARMS','assert out.is_dir()and arm in rc.ARMS and suite in checks.SUITES')
 wire=once(wire,'for index,plan in enumerate(checks.PLAN):','for index,plan in enumerate(checks.PLANS[suite]):')
 wire=once(wire,'inputs.write(json.dumps(dict(tag=tag,','inputs.write(json.dumps(dict(suite=suite,tag=tag,')
 wire=once(wire,'row=dict(tag=tag,','row=dict(suite=suite,tag=tag,')
 guard="    if checks.RESUME[index]is not None:assert row['resume']==checks.RESUME[index]and row['read_n']==n-checks.RESUME[index]\n"
 wire=once(wire,guard,'')
 boundary="    boundary(tag);put(out/'progress.json',dict(last=tag,completed=len(rows),arm=arm))"
 wire=once(wire,boundary,boundary[:-2]+",suite=suite))\n    assert row['resume']==checks.RESUMES[suite][index]and row['read_n']==n-checks.RESUMES[suite][index],(suite,tag,row['resume'],row['read_n'])")
 wire=once(wire,'proof=checks.validate(out,arm);','proof=checks.validate(out,arm,suite);')
 wire=once(wire,"requests=8,natural_quit=True","requests=len(checks.PLANS[suite]),suite=suite,natural_quit=True")
 (work/'wire.py').write_text(wire)
 # Keep pre-registered logical/physical split and actual dispatch parsers exact.
 old_check=(D/'checks.py').read_text();prefix=old_check.split('PLAN=',1)[0]
 common='SIG='+old_check.split('SIG=',1)[1].split('def validate(out,arm):',1)[0]
 plan="""SUITES=('positive32','negative97')
PLANS={
 'positive32':[('warm-C04-cap1','C04',241,1,False),('warm-PW2-C04','C04',241,32,False),
  ('control-C04-256','C04',241,256,False),('agentops-prime6812','agentops',6812,1,True),
  ('FIRST-actual-tool-append32','agentops',6844,128,True)],
 'negative97':[('warm-C04-cap1','C04',241,1,False),('warm-PW2-C04','C04',241,32,False),
  ('agentops-prime6747','agentops',6747,1,True),('FIRST-actual-tool-append97','agentops',6844,128,True)]}
SLOTS=[4271,4026,4098,3549]
RESUMES={'positive32':[0,0,0,0,6812],'negative97':[0,0,0,6747]}
"""
 (work/'checks.py').write_text(prefix+plan+common+(SRC/'validate.py.inc').read_text())
 put('failed-v2/raw-review.json',dict(status='V2_ORIGINAL_FIXTURE_COLLISION_FAIL_PRESERVED',raw_archive_sha256=RAW_ARCHIVE,
  raw_archive_bytes=raw_archive.stat().st_size,raw_files=raw_pins,original_job_exit=1,original_lease_exit=1,
  recorded_control_requests=7,native_completed_requests=8,ON_started=False,
  original_assertion='wire.py95 expected resume6747/read97',actual_eighth=dict(resume=6839,read_n=5,PP=[[6843,6844]],chunk=0,experts_streamed=0),
  source='generate.cpp14516-14525 and14618-14646 choose longest matching active/parked checkpoint; no cache-flush promise for a shorter prime',
  interpretation='Positive full-prompt history contaminated negative fixture; not a native regression or a KNOWN ON measurement',
  actual_T1_recovery_before_after_exact=True,all_113_archive_files_byte_verified=True))
 for p in work.rglob('*.py'):ast.parse(p.read_bytes(),filename=str(p.relative_to(work)))
 host=subprocess.run([sys.executable,'-B',str(work/'host_check.py')],capture_output=True,text=True,check=True,timeout=60)
 host_proof=json.loads(host.stdout);assert host_proof['total_requests']==36 and host_proof['fresh_processes']==8
 put('host-review.json',host_proof)
 unchanged={n:pin for n,pin in old['files'].items()if n not in AMENDED}
 for n,pin in unchanged.items():assert sha(work/n)==pin and oct((work/n).stat().st_mode&0o777)==old['modes'][n],n
 put('donor-provenance.json',dict(status='KNOWN_PP4_V3_TWO_FRESH_FIXTURES_PER_ARM',donor=OLD,
  donor_manifest_sha256=OLD_MANIFEST,donor_archive_sha256=OLD_ARCHIVE,donor_raw_archive_sha256=RAW_ARCHIVE,
  donor_original_FAIL_and_frozen_preserved=True,exact_unchanged_original_files=unchanged,
  original_provenance='failed-v2/donor-provenance.json',launcher_sha256=LAUNCHER,
  source_canonical_modes_still_checked=True,lease_kit_files_byte_identical=True,
  native_policy_args_env_weights_kernels_budgets_and_logical_oracle_unchanged=True,
  fixture_lifecycle_change='Positive5 and negative4 separate fresh processes per arm; no C01 detour; same2 warmups in each',
  raw_recording_change='Persist actual row before resume guard; guard retained',hardware_started=False))
 put('source-review.json',dict(status='NC_KNOWN_PP4_V3_SOURCE_AND_HOST_PASS',original_review='failed-v2/source-review.json',
  original_failure='failed-v2/raw-review.json',runtime_only_change='manifest schema name',
  native_command_env_helpers_tokenizer_and_protocol_byte_identical=True,
  actual_source_cache_selection='src/program/generate.cpp14516-14525,14618-14646',
  live_retention='src/program/generate.cpp17656',known_admission='src/program/generate.cpp15074-15158,15264-15330',
  prompt_cuts='src/program/generate.cpp16244-16395',CPU_view_fallback='src/core/expert_source.cpp4019-4049',
  max_view_rows4_unchanged_and_T6_uses_existing_fallback=True,
  suites={'positive32':5,'negative97':4},fresh_processes=8,requests_per_arm=9,total_requests=36,
  negative_prime_cold_and_actual97_required=True,append32_chunk0_streamed0_required=True,
  no_cache_policy_change_no_fake_remount_no_removed_resume_guard=True,
  old_SIG_PHYSICAL_and_common_dispatch_functions_exact=True,
  full_staged_extraction_readback_recorded_in_external_receipt=True,
  no_new_precision_reserve_budget_or_qualification_claim=True,GPU_or_MI50_or_HTTP_started=False))
 changed={n:dict(v2=pin,v3=sha(work/n))for n,pin in old['files'].items()if sha(work/n)!=pin}
 assert set(changed)==AMENDED,changed
 files={str(p.relative_to(work)):sha(p)for p in sorted(work.rglob('*'))if p.is_file()}
 put('manifest.json',dict(schema=NAME,frozen=True,files=files,modes={n:oct((work/n).stat().st_mode&0o777)for n in files}))
 verify(work,read(work/'manifest.json'));work.rename(out)
 with archive.open('xb')as raw,gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0)as gz,tarfile.open(fileobj=gz,mode='w')as t:
  for p in sorted(out.rglob('*')):
   if not p.is_file():continue
   info=t.gettarinfo(str(p),arcname=str(p.relative_to(out)));info.uid=info.gid=1000;info.uname=info.gname='';info.mtime=0
   with p.open('rb')as f:t.addfile(info,f)
 tar_readback(archive,out,set(files)|{'manifest.json'})
 mode_changes={}
 with tempfile.TemporaryDirectory(prefix=NAME+'-staged-host-',dir=A)as temp:
  staged=Path(temp)/NAME;staged.mkdir()
  with tarfile.open(archive,'r:gz')as t:
   members=t.getmembers()
   for item in members:assert item.isfile()and not Path(item.name).is_absolute()and '..'not in Path(item.name).parts
   t.extractall(staged,filter='data')
   for item in members:
    p=staged/item.name;expected=tarfile.data_filter(item,str(staged)).mode
    assert sha(p)==sha(out/item.name)and p.stat().st_mode&0o777==expected and not p.is_symlink()
    if expected!=item.mode:mode_changes[item.name]=dict(NC_input=oct(item.mode),staged=oct(expected))
  snippet='import sys,json;sys.path.insert(0,sys.argv[1]);import runtime;m=runtime.frozen();p=runtime.metadata();print(json.dumps({"files":len(m["files"]),"metadata":p},sort_keys=True))'
  staged_result=subprocess.run([sys.executable,'-B','-c',snippet,str(staged)],capture_output=True,text=True,check=True,timeout=30)
  stage_proof=json.loads(staged_result.stdout);assert stage_proof['files']==len(files)
  staged_host=subprocess.run([sys.executable,'-B',str(staged/'host_check.py')],capture_output=True,text=True,check=True,timeout=60)
  assert json.loads(staged_host.stdout)==read(out/'host-review.json')
 assert not Path(temp).exists()
 verify(D,old);verify(out,read(out/'manifest.json'))
 receipt=dict(name=NAME,sha256=sha(archive),bytes=archive.stat().st_size,manifest_sha256=sha(out/'manifest.json'),
  files=len(files),tar_members=len(files)+1,host_status='NC_KNOWN_PP4_V3_ACTUAL_DATA_FILTER_HOST_PASS',
  requests_per_arm=9,total_requests=36,fresh_processes=8,suites={'positive32':5,'negative97':4},
  arms=['C0','N1','N1','C0'],known_flag_values=[0,1,1,0],selected_T1_recovery=True,
  lease_pins_sha256=sha(out/'t1-lease-pins.json'),hardware_started=False,root_review_before_lease=True)
 with receipt_path.open('xb')as f:f.write(blob(receipt))
 with(A/(NAME+'-frozen-readback.json')).open('xb')as f:f.write(blob(dict(status='NC_KNOWN_PP4_V3_BYTES_MODES_ISOLATION_AND_STAGED_RUNTIME_PASS',
  **receipt,preparer_sha256=sha(Path(__file__)),changed_original_files=changed,unchanged_original_files=unchanged,
  actual_data_filter_transformation=mode_changes,staged_frozen_and_metadata=stage_proof,staged_host_result_equal=True,
  temporary_staged_directory_removed=True,all_v2_raw_archive_files_verified=113,original_v2_FAIL_and_frozen_preserved=True)))
 print(json.dumps(receipt))
if __name__=='__main__':
 try:main()
 except BaseException as error:
  work=A/(NAME+'.preparing')
  if work.exists():
   i=1
   while(A/(NAME+f'-preparation-failed-{i}')).exists():i+=1
   target=A/(NAME+f'-preparation-failed-{i}');work.rename(target)
   (target/'preparation-failure.json').write_bytes(blob(dict(traceback=traceback.format_exc(),hardware_started=False,
    stdout=getattr(error,'stdout',None),stderr=getattr(error,'stderr',None))))
  raise
