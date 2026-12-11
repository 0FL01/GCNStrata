#!/usr/bin/env python3
"""Root-invoked read-only HC canonical build collection. Never builds or selects production."""
from pathlib import Path
import json,sys
import t1_hc_operation_helpers_v1 as h
NAMES=('build.exit','build-receipt.json','source-receipt.json','source-tree-parity.json','build.sha256',
 'production-before.json','production-after.json','production-before-container.json','production-after-container.json',
 'build-step-1-command.json','build-step-2-command.json','root-proof.json','canonical-manifest.json',
 'launch-job.exit','launch-job.log','launch-staging.json','launch-build-command.json','launch-root-qualification.json','launch-source-inputs.json')
REMOTE='''from pathlib import Path,PurePosixPath
import base64,hashlib,json,os,stat
s=SETTINGS
assert os.uname().nodename.split('.')[0]=='amude'
B=Path(s['build']);S=Path(s['source']);L=Path(s['launch']);delta=Path(s['delta'])
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert(B/'build.exit').read_text().strip()==(L/'job.exit').read_text().strip()=='0'
assert sha(delta/'manifest.json')==s['manifest_sha256']
assert sha(L/'source-inputs.json')==s['inputs_sha256']
assert sha(B/'root-proof.json')==sha(L/'root-qualification.json')==s['proof_sha256']
paths={n:B/n for n in s['build_names']}
paths['canonical-manifest.json']=delta/'manifest.json'
for n in s['launch_names']:paths['launch-'+n]=L/n
files={}
for n,p in paths.items():
 assert p.is_file()and not p.is_symlink()and p.stat().st_size<20000000
 b=p.read_bytes();files[n]=dict(path=str(p),sha256=sha(p),bytes=len(b),base64=base64.b64encode(b).decode())
assert set(p.name for p in B.glob('libstrata_*.a'))==set(s['libraries'])
binary_paths={n:B/n for n in s['libraries']};binary_paths['strata']=B/'strata'
for p in binary_paths.values():assert p.is_file()and not p.is_symlink()
actual={n:sha(p)for n,p in binary_paths.items()}
obj=B/s['N4_object'];assert obj.is_file()and not obj.is_symlink()
actual_source={n:sha(S/n)for n in s['source_names']}
manifest=json.loads((delta/'manifest.json').read_text());entries={e['path']:e for e in manifest['entries']}
assert len(entries)==len(manifest['entries'])==5533 and manifest['commit']==s['commit']
assert S.is_dir()and not S.is_symlink()
names=set();dirs=set()
for here,directories,filenames in os.walk(S,followlinks=False):
 parent=Path(here)
 for name in list(directories):
  p=parent/name;rel=p.relative_to(S).as_posix()
  if p.is_symlink():names.add(rel);directories.remove(name)
  else:dirs.add(rel)
 names.update((parent/name).relative_to(S).as_posix()for name in filenames)
assert names==set(entries)
expected_dirs={str(p)for name in entries for p in PurePosixPath(name).parents if str(p)!='.'}
assert dirs==expected_dirs
total=0
for name,e in entries.items():
 assert not PurePosixPath(name).is_absolute()and '..'not in PurePosixPath(name).parts
 p=S/name;st=p.lstat()
 if stat.S_ISLNK(st.st_mode):
  mode='120000';data=os.fsencode(os.readlink(p));size=len(data);digest=hashlib.sha256(data).hexdigest()
 else:
  assert stat.S_ISREG(st.st_mode);mode='100755'if st.st_mode&0o111 else'100644';size=st.st_size;digest=sha(p)
 assert(mode,size,digest)==(e['mode'],e['bytes'],e['sha256']),name
 total+=size
fresh=dict(files=len(names),directories=len(dirs),bytes=total,all_paths_modes_sizes_hashes_match=True)
selected=sha('/home/radneon/strata/compose.yaml');assert selected==s['R1_compose_sha256']
print(json.dumps(dict(files=files,actual_binaries=actual,actual_source=actual_source,actual_N4_object_sha256=sha(obj),
 fresh_source_tree=fresh,build_directory=str(B),source_directory=str(S),current_selected_compose_sha256=selected)))
'''
def settings(c):
 return dict(commit=h.COMMIT,build=str(h.BUILD),source=str(h.SOURCE),delta=str(h.DELTA),launch=str(h.BUILD_LAUNCH),
  manifest_sha256=c['inputs']['source_manifest_sha256'],inputs_sha256=h.INPUTS_SHA,proof_sha256=h.PROOF_SHA,
  libraries=c['libraries'],N4_object=c['N4_object'],source_names=sorted(c['sources']),R1_compose_sha256=h.R1['compose_sha256'],
  build_names=[n for n in NAMES if not n.startswith('launch-')and n!='canonical-manifest.json'],
  launch_names=[n[len('launch-'):]for n in NAMES if n.startswith('launch-')])
def main():
 assert not sys.flags.optimize
 out=h.C/'actual-build-v1';receipt_path=h.C/'actual-build-readback-v1.json'
 assert not out.exists()and not receipt_path.exists()
 c=h.context();reply=h.run_remote(REMOTE.replace('SETTINGS',repr(settings(c))),180);data=h.unpack(reply,NAMES)
 b=h.validate_build(c,reply,data)
 assert json.loads(data['launch-source-inputs.json'])==c['inputs']and json.loads(data['launch-staging.json'])['inputs']==c['inputs']
 receipt=dict(status='ROOT_CANONICAL_T1_HC_V5_BUILD_READBACK_PASS',commit=h.COMMIT,ELF=b['ELF'],
  libraries=b['libraries'],complete_static_libraries=b['complete_static_libraries'],N4_kernel_object_sha256=b['N4_kernel_object_sha256'],
  elapsed_s=b['elapsed_s'],build_receipt_sha256=reply['files']['build-receipt.json']['sha256'],
  source_receipt_sha256=b['source_receipt_sha256'],source_tree_sha256=b['source_tree_sha256'],
  remote_build_directory=str(h.BUILD),actual_source=reply['actual_source'],canonical_files=5533,
  production_changed=False,selected_before_after_ELF=h.R1['ELF'],build_base_ELF=h.BASE_ELF,
  files={n:{k:v for k,v in m.items()if k!='base64'}for n,m in reply['files'].items()},
  readback={k:v for k,v in reply.items()if k!='files'},collector_sha256=h.sha(__file__),common_helper_sha256=h.sha(h.__file__))
 h.save_collection(out,receipt_path,data,receipt)
 print(json.dumps({k:v for k,v in receipt.items()if k not in('files','readback')}))
if __name__=='__main__':main()
