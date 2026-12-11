#!/usr/bin/env python3
"""CPU-only isolated T1 memory-tail candidate over canonical R2; production remains selected R3."""
from pathlib import Path
import fcntl,hashlib,json,os,signal,shutil,subprocess,sys,time,traceback,uuid
import release_contract as c,selected_recovery as selected,hc_policy as hp
D=Path(__file__).resolve().parent
R=Path('/home/radneon/strata-rd/ud-loopfast-20261203')
P=Path('/home/radneon/strata-rd/qwen38-looped-20261201')
NAME='t1-memory-tail-runtime-v2'
SOURCE=R/(NAME+'-source');BUILD=P/('ud-'+NAME+'-build')
IMAGE='sha256:bccb7ee7e7a78274519db9a43ba63c34ddd2e74bb60f8764a8f50aaee1f2c646'
BASE_COMMIT='982eaa89ca79150e99f795ac1055e745a0afe242'
BASE_ELF='322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188'
BASE_MANIFEST='35db72ba8ec85250b42a92c4a9f92564b471a1867ee145834e77917f08cc214d'
BASE_BUILD_RECEIPT='3b6c79ff2bc5e8265057d31482ac4866d567c9ef85b6f650c143cea41f6fcb51'
BASE_SOURCE_RECEIPT='0083b977763d22dc7015c56da8022735c0f2edab7945225c5a84ba79f6e73c29'
CANDIDATE_SOURCE='de56b56959c8dd6e81e338c84715b3f306f0b94d51905a39474c5dd358ef9b62'
PATCH='377180aaab8f71fb5c22a0de77f4163ab18048c28427e3960a902862b8e5fb89'
GENERATE='46dd26613de2528e47c15db4a08f4b75bc0dcb343419e96346379fc3f480158f'
PROGRAM_PATH='src/program/generate.cpp'
PROGRAM_OBJECT='CMakeFiles/strata.dir/src/program/generate.cpp.o'
PREFILL_GPU_OBJECTS={
 'gemm.cu.o':'CMakeFiles/strata_prefill.dir/src/prefill/gemm.cu.o',
 'kernels.cu.o':'CMakeFiles/strata_prefill.dir/src/prefill/kernels.cu.o',
 'hc_bf16_n4.cu.o':hp.N4_OBJECT,
 'hc_bf16_clone.cu.o':'CMakeFiles/strata_hc_bf16_clone.dir/src/prefill/hc_bf16_clone.cu.o'}
def archive_members(path):
 data=Path(path).read_bytes();assert data[:8]==b'!<arch>\n';at=8;names=b'';out={}
 while at<len(data):
  header=data[at:at+60];assert len(header)==60 and header[58:]==b'`\n'
  size=int(header[48:58]);name=header[:16].decode('ascii').strip();at+=60
  payload=data[at:at+size];assert len(payload)==size;at+=size+(size&1)
  if name=='//':names=payload;continue
  if name in('/','/SYM64/'):continue
  if name.startswith('/'):
   offset=int(name[1:]);end=names.find(b'/\n',offset);assert 0<=offset<end
   name=names[offset:end].decode('utf-8')
  else:
   assert not name.startswith('#1/');name=name.removesuffix('/')
  assert name and '/'not in name and name not in out
  out[name]=hashlib.sha256(payload).hexdigest()
 assert at==len(data)
 return out
def stopped(number,_frame):raise SystemExit(128+number)
def frozen():
 m=c.read(D/'manifest.json')
 assert m['schema']==NAME and m['frozen']and m['kind']=='CPU_ONLY_BUILD'
 for n,pin in m['files'].items():
  p=D/n;assert not Path(n).is_absolute()and '..'not in Path(n).parts and p.is_file()and not p.is_symlink()and c.sha(p)==pin,n
 return m
def main():
 assert not sys.flags.optimize and not os.environ.get('PYTHONOPTIMIZE')
 assert os.uname().nodename.split('.')[0]=='amude'and D==R/NAME
 frozen()
 assert not SOURCE.exists()and not BUILD.exists()and not SOURCE.is_symlink()and not BUILD.is_symlink()
 assert c.sha(D/'base-build-receipt.json')==BASE_BUILD_RECEIPT
 assert c.sha(D/'base-source-receipt.json')==BASE_SOURCE_RECEIPT
 assert c.sha(D/'base-manifest.json')==BASE_MANIFEST
 assert c.sha(D/'candidate.patch')==PATCH and c.sha(D/'source/src/prefill/prefill.cpp')==CANDIDATE_SOURCE
 assert c.sha(D/'source'/PROGRAM_PATH)==GENERATE
 base=c.read(D/'base-build-receipt.json');base_source=c.read(D/'base-source-receipt.json')
 canonical=c.read(D/'base-manifest.json');candidate=c.read(D/'candidate-manifest.json');cfg=c.read(D/'configure.json')
 assert base['status']=='CANONICAL_T1_HC_V5_CPU_BUILD_BYTE_PARITY_PASS'
 assert base['ELF']==BASE_ELF and base['commit']==base_source['commit']==canonical['commit']==BASE_COMMIT
 assert base['source_receipt_sha256']==BASE_SOURCE_RECEIPT and base['source_manifest_sha256']==BASE_MANIFEST
 assert base['image']==base_source['image']==IMAGE and base_source['configure']==cfg
 assert c.sha(D/'configure.json')==base['configure_sha256']==base_source['configure_sha256']
 assert candidate['schema']=='t1-memory-tail-derived-source-v2'and candidate['base_commit']==BASE_COMMIT
 assert candidate['base_manifest_sha256']==BASE_MANIFEST and candidate['changed_paths']==['src/prefill/prefill.cpp',PROGRAM_PATH]
 old_entries=c.entries_by_path(canonical['entries']);new_entries=c.entries_by_path(candidate['entries'])
 assert set(new_entries)==set(old_entries)and len(old_entries)==len(new_entries)==5533
 assert new_entries[PROGRAM_PATH]['sha256']==GENERATE and new_entries[PROGRAM_PATH]['mode']=='100644'
 changed=[n for n in old_entries if any(old_entries[n][k]!=new_entries[n][k]for k in('mode','bytes','sha256'))]
 assert changed==['src/prefill/prefill.cpp',PROGRAM_PATH]
 assert new_entries[changed[0]]['sha256']==CANDIDATE_SOURCE
 BS=Path(base['source_directory']);BB=Path(base['build_directory'])
 assert BS==R/'main-t1-hc-v5-982eaa89ca79-v1-source'and BB==P/'ud-t1-hc-v5-main-982eaa89ca79-v1-build'
 libs=base['complete_static_libraries'];assert len(libs)==9
 signal.signal(signal.SIGTERM,stopped);signal.signal(signal.SIGINT,stopped)
 lock=None;owned=False;before=None;rc=1;started=time.monotonic();steps=[]
 def observe(label):
  result=selected.verify(BUILD/('production-'+label+'.json'));c.put(BUILD/('production-'+label+'-container.json'),result);return result
 try:
  lock=Path('/home/radneon/strata-rd/gpu.lock').open('rb');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  BUILD.mkdir();owned=True;before=observe('before')
  assert c.sha(BB/'build-receipt.json')==BASE_BUILD_RECEIPT and c.sha(BB/'source-receipt.json')==BASE_SOURCE_RECEIPT
  assert c.sha(BB/'strata')==BASE_ELF
  assert c.sha(BB/hp.N4_OBJECT)==hp.N4_SHA
  assert {p.name for p in BB.glob('libstrata_*.a')}==set(libs)
  assert {n:c.sha(BB/n)for n in libs}==libs
  base_program_object=c.sha(BB/PROGRAM_OBJECT)
  base_members=archive_members(BB/'libstrata_prefill.a')
  assert set(base_members)==set(PREFILL_GPU_OBJECTS)|{'prefill.cpp.o'}
  base_gpu_objects={name:c.sha(BB/path)for name,path in PREFILL_GPU_OBJECTS.items()}
  assert all(base_gpu_objects[name]==base_members[name]for name in PREFILL_GPU_OBJECTS)
  assert base_gpu_objects['hc_bf16_n4.cu.o']==hp.N4_SHA
  base_parity=c.verify_filesystem_tree(BS,canonical['entries'])
  assert subprocess.check_output(['docker','image','inspect',IMAGE,'--format','{{.Id}}'],text=True,timeout=30).strip()==IMAGE
  shutil.copytree(BS,SOURCE,symlinks=True)
  apply=['git','-c','core.autocrlf=false','-c','apply.whitespace=nowarn','apply']
  subprocess.run(apply+['--check',str(D/'candidate.patch')],cwd=SOURCE,check=True,timeout=30)
  subprocess.run(apply+[str(D/'candidate.patch')],cwd=SOURCE,check=True,timeout=30)
  parity=c.verify_filesystem_tree(SOURCE,candidate['entries'])
  assert (SOURCE/'src/prefill/prefill.cpp').read_bytes()==(D/'source/src/prefill/prefill.cpp').read_bytes()
  assert (SOURCE/PROGRAM_PATH).read_bytes()==(D/'source'/PROGRAM_PATH).read_bytes()
  c.put(BUILD/'source-tree-parity.json',dict(base=base_parity,candidate=parity,all_unmodified_paths_equal_canonical_R2=True,
        changed_paths=changed,base_manifest_sha256=BASE_MANIFEST,candidate_manifest_sha256=c.sha(D/'candidate-manifest.json')))
  c.put(BUILD/'source-receipt.json',dict(status='ISOLATED_T1_MEMORY_TAIL_SOURCE_PREPARED',
        base_commit=BASE_COMMIT,base_ELF=BASE_ELF,base_source_receipt_sha256=BASE_SOURCE_RECEIPT,
        base_build_receipt_sha256=BASE_BUILD_RECEIPT,base_manifest_sha256=BASE_MANIFEST,
        candidate_manifest_sha256=c.sha(D/'candidate-manifest.json'),candidate_source_sha256=CANDIDATE_SOURCE,
        patch_sha256=PATCH,changed_paths=changed,canonical_candidate_commit=None,source_directory=str(SOURCE),build_directory=str(BUILD),
        image=IMAGE,configure=cfg,configure_sha256=c.sha(D/'configure.json'),
        source_tree_sha256=c.sha(BUILD/'source-tree-parity.json'),input_manifest_sha256=c.sha(D/'manifest.json'),
        GPU_devices_passed=False,production_selection_changed=False))
  owner='t1-memory-tail-v2-cpu-'+uuid.uuid4().hex
  docker=['docker','run','--rm','--pull','never','--network','none','--cpus=2','--cpuset-cpus=16-17','--memory=8g','--memory-swap=8g',
          '--user',f'{os.getuid()}:{os.getgid()}','-v',str(SOURCE)+':/src:ro','-v',str(BUILD)+':/build',
          '-v','/home/radneon/strata-rd/q4_0-hybrid-db3a1857/deps/llama.cpp:/llama:ro',
          '-v',str(P/'ccache-tool')+':/ccache-tool:ro','-v',str(P/'ccache')+':/ccache',
          '-e','CCACHE_DIR=/ccache','-e','CCACHE_BASEDIR=/src','-e','CCACHE_COMPILERCHECK=content']
  assert not any(x=='--privileged'or x.startswith('--device')or'/dev/kfd'in x or'/dev/dri'in x for x in docker)
  def cleanup(name):
   record=dict(name=name,status='UNCONFIRMED',owner_label=owner)
   def call(argv,timeout,*,redact_stdout=False):
    try:
     result=subprocess.run(argv,capture_output=True,text=True,timeout=timeout)
     record.setdefault('commands',[]).append(dict(argv=argv,returncode=result.returncode,stdout='inspect body omitted'if redact_stdout else result.stdout[-2000:],stderr=result.stderr[-2000:]))
     return result
    except subprocess.TimeoutExpired as exc:
     record.setdefault('commands',[]).append(dict(argv=argv,timeout_s=timeout,error=repr(exc)))
     return None
   try:
    probe=call(['docker','inspect','--type','container',name],20,redact_stdout=True)
    if probe is None or probe.returncode:
     absent=call(['docker','ps','-aq','--no-trunc','--filter','name=^/'+name+'$'],20)
     assert absent is not None and absent.returncode==0 and not absent.stdout.strip(),'cannot confirm build container absence'
     record['status']='OWNED_BUILD_CONTAINER_ALREADY_ABSENT';return record
    info=json.loads(probe.stdout)[0]
    assert info['Config'].get('Labels',{}).get('gcnstrata.rnd.owner')==owner,'refusing cleanup of foreign container'
    cid=info['Id'];assert c.is_digest(cid)and info['Name']=='/'+name
    record['container_id']=cid
    if info['State']['Running']:call(['docker','stop','--time','15',cid],25)
    call(['docker','rm','-f',cid],25)
    remaining=call(['docker','ps','-aq','--no-trunc','--filter','id='+cid],20)
    assert remaining is not None and remaining.returncode==0 and not remaining.stdout.strip(),'owned CPU build container still present or Docker state unknown'
    record['status']='OWNED_BUILD_CONTAINER_ABSENCE_CONFIRMED';return record
   except BaseException as exc:
    record['error']=repr(exc);raise
   finally:c.put(BUILD/('cleanup-'+name+'.json'),record)
  for index,command in enumerate((cfg,['cmake','--build','/build','-j2','--target','strata']),1):
   name=owner+'-'+str(index)
   argv=docker+['--name',name,'--cidfile',str(BUILD/f'build-step-{index}.cid'),'--label','gcnstrata.rnd.owner='+owner,
                '--entrypoint',command[0],IMAGE,*command[1:]]
   c.put(BUILD/f'build-step-{index}-command.json',dict(argv=argv,GPU_devices_passed=False))
   begin=time.monotonic()
   try:subprocess.run(argv,check=True,timeout=1200)
   except BaseException:cleanup(name);raise
   steps.append(dict(index=index,command=command,exit=0,elapsed_s=time.monotonic()-begin))
  elf=c.sha(BUILD/'strata');assert elf!=BASE_ELF
  program_object=c.sha(BUILD/PROGRAM_OBJECT);assert program_object!=base_program_object
  assert c.sha(BB/PROGRAM_OBJECT)==base_program_object
  assert {p.name for p in BUILD.glob('libstrata_*.a')}==set(libs)
  actual_libraries={n:c.sha(BUILD/n)for n in sorted(libs)}
  assert [n for n in sorted(libs)if actual_libraries[n]!=libs[n]]==['libstrata_prefill.a']
  candidate_members=archive_members(BUILD/'libstrata_prefill.a');assert set(candidate_members)==set(base_members)
  assert [n for n in sorted(base_members)if candidate_members[n]!=base_members[n]]==['prefill.cpp.o']
  actual_gpu_objects={name:c.sha(BUILD/path)for name,path in PREFILL_GPU_OBJECTS.items()}
  assert actual_gpu_objects==base_gpu_objects
  assert all(actual_gpu_objects[name]==candidate_members[name]for name in PREFILL_GPU_OBJECTS)
  assert {name:c.sha(BB/path)for name,path in PREFILL_GPU_OBJECTS.items()}==base_gpu_objects
  c.put(BUILD/'prefill-object-parity.json',dict(baseline_members=base_members,candidate_members=candidate_members,
    all_four_GPU_objects_byte_identical=True,GPU_object_files=PREFILL_GPU_OBJECTS,GPU_object_hashes=actual_gpu_objects,
    only_changed_archive_member='prefill.cpp.o'))
  assert c.sha(BUILD/hp.N4_OBJECT)==c.sha(BB/hp.N4_OBJECT)==hp.N4_SHA
  assert {n:c.sha(BB/n)for n in sorted(libs)}==libs and c.sha(BB/'strata')==BASE_ELF
  assert c.verify_filesystem_tree(BS,canonical['entries'])==base_parity
  assert c.verify_filesystem_tree(SOURCE,candidate['entries'])==parity
  after=observe('after');assert after==before,'production identity changed during CPU build'
  result=dict(status='ISOLATED_T1_MEMORY_TAIL_CPU_BUILD_PASS_NOT_GPU_QUALIFIED',base_commit=BASE_COMMIT,base_ELF=BASE_ELF,
        ELF=elf,complete_static_libraries=actual_libraries,unchanged_other_eight_static_libraries=True,only_prefill_static_library_changed=True,
        prefill_GPU_objects_byte_identical=True,prefill_GPU_object_hashes=actual_gpu_objects,
        prefill_object_parity_sha256=c.sha(BUILD/'prefill-object-parity.json'),
        N4_kernel_object=hp.N4_OBJECT,N4_kernel_object_sha256=hp.N4_SHA,existing_N4_kernel_object_byte_identical=True,
        only_generate_and_prefill_host_sources_changed=True,candidate_generate_sha256=GENERATE,
        program_object_path=PROGRAM_OBJECT,base_program_object_sha256=base_program_object,program_object_sha256=program_object,source_receipt_sha256=c.sha(BUILD/'source-receipt.json'),
        source_tree_sha256=c.sha(BUILD/'source-tree-parity.json'),candidate_source_sha256=CANDIDATE_SOURCE,patch_sha256=PATCH,
        candidate_manifest_sha256=c.sha(D/'candidate-manifest.json'),input_manifest_sha256=c.sha(D/'manifest.json'),
        source_directory=str(SOURCE),build_directory=str(BUILD),image=IMAGE,configure_sha256=c.sha(D/'configure.json'),
        GPU_devices_passed=False,GPU_qualification_performed=False,production_promoted=False,production_mutated=False,
        production_before_after_equal=True,production_before_sha256=c.sha(BUILD/'production-before.json'),
        production_after_sha256=c.sha(BUILD/'production-after.json'),selected_deployed_sha256=selected.DEPLOYED_SHA,
        steps=steps,elapsed_s=time.monotonic()-started)
  c.put(BUILD/'build-receipt.json',result)
  c.write_bytes(BUILD/'build.sha256',''.join(v+'  '+n+'\n'for n,v in sorted(dict(strata=elf,**actual_libraries).items())).encode())
  print(json.dumps(result),flush=True);rc=0
 except BaseException as exc:
  if isinstance(exc,SystemExit)and isinstance(exc.code,int):rc=exc.code
  traceback.print_exc()
  if owned:c.put(BUILD/'failure.json',dict(error=repr(exc),traceback=traceback.format_exc(),production_selection_change_requested=False))
  if before is not None:
   try:
    after=observe('after-failure');c.put(BUILD/'failure-production-parity.json',dict(same_identity_as_before=after==before))
   except BaseException:traceback.print_exc()
 finally:
  if owned:c.write_bytes(BUILD/'build.exit',(str(rc)+'\n').encode())
  if lock is not None:lock.close()
  print('BUILD_EXIT',rc,'elapsed_s',time.monotonic()-started,flush=True)
 return rc
if __name__=='__main__':raise SystemExit(main())

