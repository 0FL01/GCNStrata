#!/usr/bin/env python3
"""T1 memory-tail v2: materialize CPU inputs only, or explicitly --launch after actual R3 binding.

No defaults for selected recovery. --check-source-only never materializes a packet.
Source base is canonical R2; selected recovery must be actual qualified R3.
"""
from pathlib import Path
import argparse,ast,copy,gzip,hashlib,io,json,os,re,shlex,shutil,subprocess,sys,tarfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
C=A/'t1-hc-release-preparation-v1.draft/canonical-982eaa89ca79'
S=A/'t1-memory-tail-t1-v2.draft'
BUILDER_PATH=A/'t1-memory-tail-runtime-v2-build.py'
K_SOURCE=A/'t1-selected-known-lease-r3-v1.draft'
NAME='t1-memory-tail-runtime-v2';D=A/NAME
REMOTE='/home/radneon/strata-rd/ud-loopfast-20261203/'+NAME
SOURCE_MANIFEST='135b89267204be3f962389d900147fc64e7ab1128ef9a6f03ee5b54c4e792a41'
R3_SOURCE_MANIFEST='20686f2a33d23496739ec44c730af6318fa33fd693dcceec70860f2c5495f238'
ROOT_REVIEW=A/'t1-memory-tail-t1-v2-root-source-review.json'
ROOT_REVIEW_SHA='eb9a7d4f2d9e8f150434f872e0a623263fbadb9d94585f8ad29d0ea1ac95ed82'
BASE_COMMIT='982eaa89ca79150e99f795ac1055e745a0afe242'
R3_COMMIT='d3d6d78cf139495a93c4ebeeaf8a603375d0d8ae'
BASE_ELF='322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188'
PREFILL='de56b56959c8dd6e81e338c84715b3f306f0b94d51905a39474c5dd358ef9b62'
GENERATE='46dd26613de2528e47c15db4a08f4b75bc0dcb343419e96346379fc3f480158f'
PATCH='377180aaab8f71fb5c22a0de77f4163ab18048c28427e3960a902862b8e5fb89'
BUILDER='9de8020e7a3033ef62c423d410c196bddbae6a3988888a1fe5c7b01bf060b343'
R3_RUNTIME='01d30ae3b95e80fd2e5d4ee328535721ea5f067efb5acccdf21b9b3a8fdc2caf'
TOOLS_MANIFEST='0cafbbfa7e0ddcc4054ad9aa7dcb0c3a4a1e2599e00338dff90403cac2047324'
RECOVERY_FILES={'t1_lease_runtime.py','t1-lease-pins.json','lease-template.sha256','selected-identity.json','lease.sh','selected_recovery.py'}
DONOR=A/'prepare_t1_qengine_c_phase_heap_cpu_build_v3.py'
DONOR_SHA='6c81bc1ca58477b878cefe352c137fb77589d625d1e41b96905e9374defb0df9'
BASE_INPUTS={'tools/release_contract.py':'1773260cc51862c724f33ef58ecfc8254639160b9d045e2f5329937c27426d40',
 'tools/hc_policy.py':'189857d6b3da8ec9d81d52fed74ac77a8bd88de9f2c636c3480b47fd0730e777',
 'actual-build-v1/build-receipt.json':'3b6c79ff2bc5e8265057d31482ac4866d567c9ef85b6f650c143cea41f6fcb51',
 'actual-build-v1/source-receipt.json':'0083b977763d22dc7015c56da8022735c0f2edab7945225c5a84ba79f6e73c29',
 'actual-build-v1/canonical-manifest.json':'35db72ba8ec85250b42a92c4a9f92564b471a1867ee145834e77917f08cc214d',
 'payload/configure.json':'8d80dc9917a8e2e1cfce12d4d723b76b5fb86d6ce67c8212c4c24b4120e76079'}
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def put(path,value):Path(path).open('x').write(json.dumps(value,indent=2,sort_keys=True)+'\n')
def require(ok,message):
 if not ok:raise RuntimeError(message)
def pin(path,digest):
 path=Path(path);require(path.is_file()and not path.is_symlink()and sha(path)==digest,'pin mismatch: '+str(path))
def inventory(directory,manifest):
 for name,digest in manifest['files'].items():
  rel=Path(name);require(not rel.is_absolute()and '..'not in rel.parts,'unsafe manifest path');pin(directory/rel,digest)
def source():
 pin(DONOR,DONOR_SHA);pin(S/'manifest.json',SOURCE_MANIFEST);sm=read(S/'manifest.json');inventory(S,sm)
 for name,digest in BASE_INPUTS.items():pin(C/name,digest)
 pin(K_SOURCE/'source-manifest.json',R3_SOURCE_MANIFEST);inventory(K_SOURCE,read(K_SOURCE/'source-manifest.json'))
 pin(ROOT_REVIEW,ROOT_REVIEW_SHA);review=read(ROOT_REVIEW)
 require(review['status']=='ROOT_T1_MEMORY_TAIL_SOURCE_REVIEW_PASS_PENDING_ACTUAL_BUILD','root T1 tail review missing')
 require(review['source_manifest_sha256']==SOURCE_MANIFEST and review['source_files']=={'src/prefill/prefill.cpp':PREFILL,'src/program/generate.cpp':GENERATE},'root review source identity')
 require(review['all_four_prefill_GPU_objects_and_eight_other_libraries_exact_gate_retained']and review['new_selected_R3_recovery_required'],'root review gates')
 pin(BUILDER_PATH,BUILDER);pin(S/'candidate.patch',PATCH)
 pin(S/'candidate/src/prefill/prefill.cpp',PREFILL);pin(S/'candidate/src/program/generate.cpp',GENERATE)
 receipt=read(S/'source-receipt.json')
 require(sha(S/'source-receipt.json')==review['candidate_source_receipt_sha256']==
         '6555564a70ae53f3a8bdcf260acc13f920db3ceb847a0e7b89e77f64eaa6ea6a','candidate receipt')
 require(receipt['base_commit']==BASE_COMMIT and receipt['source_files']['src/prefill/prefill.cpp']==PREFILL
         and receipt['source_files']['src/program/generate.cpp']==GENERATE and receipt['patch_sha256']==PATCH,'source receipt fields')
 ast.parse((BUILDER_PATH).read_text());ast.parse(Path(__file__).read_text())
 return receipt
def recovery(args):
 require(all((args.recovery_kit,args.recovery_manifest_sha256,args.recovery_pins_sha256,args.deployed_sha256)),
         'UNBOUND_R3: actual frozen recovery kit/manifest/pins/deployed SHA are all required')
 for v in(args.recovery_manifest_sha256,args.recovery_pins_sha256,args.deployed_sha256):
  require(re.fullmatch('[0-9a-f]{64}',v)is not None,'actual recovery digest required')
 k=Path(args.recovery_kit);require(k.parent==A and re.fullmatch('t1-selected-known-lease-r3-[a-z0-9-]+',k.name)
         and k.is_dir()and not k.is_symlink(),'new bound R3 kit required')
 pin(k/'kit-manifest.json',args.recovery_manifest_sha256);m=read(k/'kit-manifest.json');inventory(k,m)
 require(m['schema']=='selected-T1-KNOWN-R3-lease-kit-v1'and m['frozen']is True and set(m['files'])==RECOVERY_FILES,'wrong R3 kit closure')
 require(m['selected_commit']==R3_COMMIT and m['selected_ELF']==BASE_ELF and m['deployed_sha256']==args.deployed_sha256,'wrong selected R3')
 pin(k/'t1-lease-pins.json',args.recovery_pins_sha256);p=read(k/'t1-lease-pins.json');selected=p['selected']
 require(p['schema']=='actual-selected-stock-t1-known-r3-lease-v1'and p['reviewed_source_manifest_sha256']==R3_SOURCE_MANIFEST,'unreviewed R3 lease source')
 require(p['deployed_sha256']==args.deployed_sha256 and selected['commit']==R3_COMMIT and selected['ELF']==BASE_ELF
         and selected['KNOWN_PP4']is True and selected['KNOWN_admission_rows']==[7,64],'wrong R3 deployed policy')
 require(p['automatic_I15_fallback']is False and p['automatic_previous_baseline_fallback']is False,'historical fallback forbidden')
 require(p['remote_artifacts'][p['production_tools_directory']+'/production-tools-manifest.json']==TOOLS_MANIFEST,'wrong R3 tools')
 require(p['root_qualification_bundle_sha256']=='ccd65704ef446979a86944fae728dbbb32b1a09b211eb0eba4de54b9ff3903c2','wrong R3 proof')
 pin(k/'t1_lease_runtime.py',R3_RUNTIME)
 require(p['kit_files']=={n:m['files'][n]for n in('t1_lease_runtime.py','lease-template.sha256','selected-identity.json')},'kit dependency closure')
 identity=read(k/'selected-identity.json');health=identity['authenticated_health']
 require(identity['qualified_policy']=='stock_T1_KNOWN_R3'and identity['KNOWN_PP4']is True
         and identity['commit']==R3_COMMIT and identity['actual_elf']==BASE_ELF and identity['release']==selected['release'],'fresh identity')
 for key in('compose_sha256','config_sha256','qualification_sha256'):require(identity[key]==selected[key],'fresh identity '+key)
 require(health['loaded']and health['authenticated']and health['unauthenticated']==401
         and health['busy']is False and health['queued']==0,'fresh selected identity was not authenticated idle')
 helper=(K_SOURCE/'selected_recovery.py').read_text()
 for marker,value in [('PINS_SHA',args.recovery_pins_sha256),('DEPLOYED_SHA',args.deployed_sha256)]:
  old=marker+'=None  # BIND_ACTUAL_'+marker;require(helper.count(old)==1,'helper source binding anchor')
  helper=helper.replace(old,marker+'='+repr(value)+'  # BIND_ACTUAL_'+marker,1)
 require((k/'selected_recovery.py').read_text()==helper,'bound helper differs from reviewed source plus exact actual pins')
 ast.parse(helper)
 return k,m,p
def materialize(args):
 receipt=source();k,km,kp=recovery(args)
 require(not D.exists()and not D.is_symlink(),'new CPU packet required')
 base=read(C/'actual-build-v1/canonical-manifest.json')
 pin(C/'actual-build-v1/canonical-manifest.json','35db72ba8ec85250b42a92c4a9f92564b471a1867ee145834e77917f08cc214d')
 require(base['commit']==BASE_COMMIT and len(base['entries'])==5533,'canonical R2 source base')
 copies={'build.py':BUILDER_PATH,'release_contract.py':C/'tools/release_contract.py','hc_policy.py':C/'tools/hc_policy.py',
  'base-build-receipt.json':C/'actual-build-v1/build-receipt.json','base-source-receipt.json':C/'actual-build-v1/source-receipt.json',
  'base-manifest.json':C/'actual-build-v1/canonical-manifest.json','configure.json':C/'payload/configure.json',
  'candidate.patch':S/'candidate.patch','source/src/prefill/prefill.cpp':S/'candidate/src/prefill/prefill.cpp',
  'source/src/program/generate.cpp':S/'candidate/src/program/generate.cpp',
  'candidate-source-receipt.json':S/'source-receipt.json','candidate-root-review.json':ROOT_REVIEW,
  'candidate-source-manifest.json':S/'manifest.json','candidate-host-check.json':S/'host-check.json',
  'selected_recovery.py':k/'selected_recovery.py','references/preparer.py':Path(__file__)}
 for name in RECOVERY_FILES|{'kit-manifest.json'}:copies['selected-recovery/'+name]=k/name
 D.mkdir()
 for name,path in copies.items():
  out=D/name;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,out)
 entries=copy.deepcopy(base['entries']);changed=['src/prefill/prefill.cpp','src/program/generate.cpp']
 for entry in entries:
  if entry['path']in changed:
   entry.update(bytes=(D/'source'/entry['path']).stat().st_size,sha256=sha(D/'source'/entry['path']))
   for key in('git_blob','git_blob_bytes','git_blob_sha256'):entry.pop(key,None)
 require(len(entries)==5533 and set(changed)<={e['path']for e in entries},'existing two-file patch only')
 put(D/'candidate-manifest.json',dict(schema='t1-memory-tail-derived-source-v2',base_commit=BASE_COMMIT,
  base_manifest_sha256=sha(D/'base-manifest.json'),changed_paths=changed,entries=entries))
 put(D/'derivation.json',dict(status='T1_MEMORY_TAIL_V2_CPU_INPUTS_ACTUAL_R3_BOUND_NOT_BUILT',
  preparer_donor=str(DONOR),preparer_donor_sha256=DONOR_SHA,preparer_sha256=sha(Path(__file__)),builder_sha256=BUILDER,
  source_manifest_sha256=SOURCE_MANIFEST,candidate_source_receipt_sha256=sha(S/'source-receipt.json'),root_source_review_sha256=ROOT_REVIEW_SHA,
  source_base_commit=BASE_COMMIT,source_base_ELF=BASE_ELF,source_entries_before=5533,source_entries_after=5533,
  candidate_prefill_sha256=PREFILL,candidate_generate_sha256=GENERATE,patch_sha256=PATCH,
  selected_recovery_commit=R3_COMMIT,selected_recovery_ELF=BASE_ELF,selected_deployed_sha256=args.deployed_sha256,
  selected_recovery_manifest_sha256=args.recovery_manifest_sha256,selected_recovery_pins_sha256=args.recovery_pins_sha256,
  recovery_source_manifest_sha256=R3_SOURCE_MANIFEST,recovery_helper_sha256=sha(D/'selected_recovery.py'),
  source_base_is_not_selected_recovery=True,prior_C_experiments_not_combined=True,
  full_canonical_tree_fence_retained=True,all_four_prefill_GPU_objects_and_N4_exact_R2_required=True,
  other_eight_static_libraries_exact_R2_required=True,allowed_changed_host_objects=['prefill.cpp.o','generate.cpp.o'],
  CPU_devices=0,CPU_count=2,memory_gib=8,network='none',actual_build_ELF=None,GPU_or_CPU_build_launched=False))
 (D/'README_RU.md').write_text('T1 memory-tail CPU-only build packet. Canonical source base R2; actual selected recovery R3, KNOWN1. No GPU execution. Only prefill.cpp.o and executable generate.cpp.o may change; all4 prefill GPU objects, N4 and other8 static libraries must equal R2. Real isolated CMake configure/build uses2CPU16-17,8GiB,networknone,nodevices. selected_recovery.py validates full nested selected-recovery closure and actual R3 under exclusive lock before/after. Independent memory-tail candidate; hardware is not qualified.\n')
 for path in D.rglob('*.py'):ast.parse(path.read_text(),filename=str(path))
 put(D/'manifest.json',dict(schema=NAME,frozen=True,kind='CPU_ONLY_BUILD',files={p.relative_to(D).as_posix():sha(p)for p in sorted(D.rglob('*'))if p.is_file()}))
 archive=A/(NAME+'-input.tar.gz');require(not archive.exists(),'new archive required')
 with archive.open('xb')as target:
  with gzip.GzipFile(fileobj=target,mode='wb',filename='',mtime=0)as compressed:
   with tarfile.open(fileobj=compressed,mode='w')as tar:
    for path in sorted(D.rglob('*')):
     if not path.is_file():continue
     data=path.read_bytes();member=tarfile.TarInfo(path.relative_to(D).as_posix());member.size=len(data);member.mode=0o644;tar.addfile(member,io.BytesIO(data))
 pins=dict(status='T1_MEMORY_TAIL_V2_CPU_PACKET_PREPARED_NOT_LAUNCHED',name=NAME,remote=REMOTE,archive=str(archive),
  archive_sha256=sha(archive),sha256=sha(archive),manifest_sha256=sha(D/'manifest.json'),bytes=archive.stat().st_size,
  source_entries=len(entries),source_base_commit=BASE_COMMIT,selected_recovery_commit=R3_COMMIT,
  selected_deployed_sha256=args.deployed_sha256,recovery_manifest_sha256=args.recovery_manifest_sha256,
  recovery_pins_sha256=args.recovery_pins_sha256,GPU_or_CPU_build_launched=False)
 put(A/(NAME+'-input-receipt.json'),pins);return pins
def launch(pins):
 require(pins['name']==NAME and pins['remote']==REMOTE and pins['selected_recovery_commit']==R3_COMMIT,'launch binding')
 archive=Path(pins['archive']);pin(archive,pins['archive_sha256']);pin(D/'manifest.json',pins['manifest_sha256'])
 m=read(D/'manifest.json');require(m['frozen']and m['kind']=='CPU_ONLY_BUILD','CPU packet only');inventory(D,m)
 require(set(m['files'])=={p.relative_to(D).as_posix()for p in D.rglob('*')if p.is_file()}-{'manifest.json'},'input inventory changed')
 remote='''from pathlib import Path
import ast,hashlib,io,json,os,subprocess,sys,tarfile
pins=PINS;d=Path(pins['remote'])
assert not sys.flags.optimize and os.uname().nodename.split('.')[0]=='amude'and not d.exists()and not d.is_symlink()
blob=sys.stdin.buffer.read();assert len(blob)==pins['bytes']and hashlib.sha256(blob).hexdigest()==pins['archive_sha256']
with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz')as t:
 members=t.getmembers();assert all(x.isfile()and not Path(x.name).is_absolute()and '..'not in Path(x.name).parts for x in members)
 assert len({x.name for x in members})==len(members);d.mkdir();t.extractall(d,filter='data')
assert hashlib.sha256((d/'manifest.json').read_bytes()).hexdigest()==pins['manifest_sha256']
m=json.loads((d/'manifest.json').read_text());assert m['frozen']and m['kind']=='CPU_ONLY_BUILD'
assert set(m['files'])=={p.relative_to(d).as_posix()for p in d.rglob('*')if p.is_file()}-{'manifest.json'}
for n,h in m['files'].items():assert hashlib.sha256((d/n).read_bytes()).hexdigest()==h,n
for p in d.rglob('*.py'):ast.parse(p.read_text(),filename=str(p))
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1');env.pop('PYTHONOPTIMIZE',None)
wrapper="from pathlib import Path;import subprocess,sys;d=Path(sys.argv[1]);r=subprocess.run([sys.executable,'-B',str(d/'build.py')],cwd=d);(d/'job.exit').write_text(str(r.returncode)+chr(10));raise SystemExit(r.returncode)"
compile(wrapper,'CPU-build-wrapper','exec')
with(d/'job.log').open('xb')as log:p=subprocess.Popen([sys.executable,'-B','-c',wrapper,str(d)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=env)
(d/'job.pid').write_text(str(p.pid)+chr(10))
print(json.dumps(dict(pins,status='REVIEWED_T1_MEMORY_TAIL_V2_CPU_ONLY_BUILD_LAUNCHED',pid=p.pid)))
'''.replace('PINS',repr(pins))
 compile(remote,'T1-memory-tail-v2-CPU-stager','exec')
 ssh=shlex.split("ssh -o BatchMode=yes -o ConnectTimeout=8 -i /home/opencode/.ssh/lain -o 'ProxyCommand=ssh -o BatchMode=yes -i /home/opencode/.ssh/lain -p 1109 -W %h:%p lain@193.181.210.172' -p 2222 radneon@127.0.0.1")
 result=subprocess.run(ssh+['python3 -B -c '+shlex.quote(remote)],input=archive.read_bytes(),capture_output=True,timeout=120)
 require(result.returncode==0,result.stderr.decode(errors='replace')[-3000:]);value=json.loads(result.stdout)
 put(A/(NAME+'-launch.json'),value);return value
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--check-source-only',action='store_true');ap.add_argument('--launch',action='store_true')
 for name in('recovery-kit','recovery-manifest-sha256','recovery-pins-sha256','deployed-sha256'):ap.add_argument('--'+name)
 args=ap.parse_args();require(not sys.flags.optimize and not os.environ.get('PYTHONOPTIMIZE'),'Python optimization forbidden')
 require(os.uname().nodename.split('.')[0]!='amude','NC preparer only')
 source()
 if args.check_source_only:
  require(not args.launch and not any((args.recovery_kit,args.recovery_manifest_sha256,args.recovery_pins_sha256,args.deployed_sha256)),'source-only accepts no binding/launch')
  print(json.dumps(dict(status='T1_MEMORY_TAIL_V2_CPU_PREPARER_SOURCE_PASS_UNBOUND',preparer_sha256=sha(Path(__file__)),
   candidate_source_manifest_sha256=SOURCE_MANIFEST,root_review_sha256=ROOT_REVIEW_SHA,R3_source_manifest_sha256=R3_SOURCE_MANIFEST,
   materialized=False,CPU_GPU_or_remote_launched=False)));return
 recovery(args)
 if D.exists():
  pins=read(A/(NAME+'-input-receipt.json'))
  require(pins['selected_deployed_sha256']==args.deployed_sha256 and pins['recovery_manifest_sha256']==args.recovery_manifest_sha256
          and pins['recovery_pins_sha256']==args.recovery_pins_sha256,'existing packet has another selected recovery')
  pin(D/'manifest.json',pins['manifest_sha256']);existing=read(D/'manifest.json');inventory(D,existing)
  require(existing['schema']==NAME and existing['frozen']and existing['kind']=='CPU_ONLY_BUILD','existing CPU packet identity')
  pin(pins['archive'],pins['archive_sha256'])
 else:pins=materialize(args)
 print(json.dumps(launch(pins)if args.launch else pins))
if __name__=='__main__':main()
