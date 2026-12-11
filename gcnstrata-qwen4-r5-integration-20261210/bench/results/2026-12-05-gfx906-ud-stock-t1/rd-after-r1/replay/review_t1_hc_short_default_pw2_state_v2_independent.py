#!/usr/bin/env python3
"""NC-only closure review; no preflight, engine, lease or GPU execution."""
from pathlib import Path
import ast,hashlib,json,subprocess,sys,tarfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
OLD='t1-hc-short-default-pw2-state-v1';NAME='t1-hc-short-default-pw2-state-v2'
O=A/OLD;D=A/NAME
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def main():
 assert sha(O/'manifest.json')=='44f1480f4bf977aab396a3828e4bc18a00de49b59b2564c3cea75ab5fad265f7'
 assert sha(D/'manifest.json')=='a82c4b9a47f6fe765bf31a046913bf1bf51f7e2c6121738ad998889503f95fe9'
 prior=A/(OLD+'-independent-review.json');assert sha(prior)=='f8b49039a45e25f21388e005a552d423a32dff61b8fba0079110c4a31e1831e5'
 assert read(prior)['status']=='INDEPENDENT_HC_DEFAULT_PW2_STATE_V1_BLOCKED_BEFORE_GPU'
 old=read(O/'manifest.json');m=read(D/'manifest.json');assert m['schema']==NAME and m['frozen']and len(m['files'])==64
 for root,manifest in((O,old),(D,m)):
  for n,pin in manifest['files'].items():
   p=root/n;assert not Path(n).is_absolute()and '..'not in Path(n).parts and p.is_file()and not p.is_symlink()and sha(p)==pin,n
   if 'modes'in manifest:assert oct(p.stat().st_mode&0o777)==manifest['modes'][n],n
   if p.suffix=='.py':ast.parse(p.read_bytes(),filename=n)
 changed={n:dict(v1=pin,v2=m['files'].get(n))for n,pin in old['files'].items()if m['files'].get(n)!=pin}
 assert set(changed)=={'README_RU.md','checks.py','driver.py','host-review.json','host_check.py','provenance.json','wire.py'}
 assert (D/'checks.py').read_bytes()==(O/'checks.py').read_text().replace("hc['actual_short_T']==[184,240,404]","hc['actual_short_T']==[184,234,240,398]").encode()
 expected=(O/'driver.py').read_text().replace(OLD,NAME).replace('HC_short_T=[184,240,404]','HC_short_T=[184,234,240,398]')
 assert (D/'driver.py').read_bytes()==expected.encode()
 assert (D/'wire.py').read_bytes()==(O/'wire.py').read_text().replace("sys.path.insert(0,str(R/'source-r0/tools'))","sys.path.insert(0,str(D/'source-v5/tools'))").encode()
 assert sha(D/'source-v5/tools/strata_tokenizer.py')=='ff86bd9e236ecd70a471af4b2b0ab32d15b481dedba2e870fcaf538520cd97a0'
 for n in old['files']:
  if n not in changed:assert sha(D/n)==sha(O/n),n
 for n in('README_RU.md','checks.py','driver.py','host-review.json','host_check.py','manifest.json','provenance.json','wire.py'):
  assert sha(D/'blocked-v1'/n)==sha(O/n),n
 assert sha(D/'blocked-v1/independent-review.json')==sha(prior)
 archive=A/(NAME+'-input.tar.gz');r=read(A/(NAME+'-input-receipt.json'))
 assert r['name']==NAME and r['sha256']==sha(archive)=='5f05159196d88de02c7ee35fe0d2ec35c5f59c0544b6fd58c0f62d27059c0392'
 assert r['bytes']==archive.stat().st_size==906298 and r['manifest_sha256']==sha(D/'manifest.json')
 seen=set()
 with tarfile.open(archive)as t:
  for item in t:
   assert item.isfile()and item.name not in seen;seen.add(item.name)
   assert not Path(item.name).is_absolute()and '..'not in Path(item.name).parts
   p=D/item.name;assert t.extractfile(item).read()==p.read_bytes()and item.mode==p.stat().st_mode&0o777
 assert seen==set(m['files'])|{'manifest.json'}and len(seen)==65
 # host_check was read and reviewed: syntax/local source/command construction and frozen CPU parsing only.
 q=subprocess.run([sys.executable,'-B',str(D/'host_check.py')],capture_output=True,text=True,check=True,timeout=60)
 host=json.loads(q.stdout);assert host==read(D/'host-review.json')
 assert host['actual_qualified_PP_shape_histogram']=={'184':3,'234':7,'240':1,'398':1}
 assert host['expected_HC_short_T']==[184,234,240,398]and host['tokenizer_import_is_frozen_same_bytes']
 assert host['actual_default_PW2_requests_replayed']==23 and host['current_committed_state_oracle_unchanged']
 return dict(status='INDEPENDENT_HC_DEFAULT_PW2_STATE_V2_SOURCE_CLOSURE_HOST_PASS',packet=NAME,
  manifest_sha256=sha(D/'manifest.json'),input_sha256=sha(archive),input_bytes=archive.stat().st_size,
  payloads=64,tar_members=65,changed_original_files=changed,unchanged_original_files=len(old['files'])-len(changed),
  all_23_requests_inputs_budgets_ckpt_force_STOP_state_compare_unchanged=True,
  native_ELFs_libraries_N4_object_sources_args_env_four_T1_lease_files_unchanged=True,
  both_v1_blockers_resolved=True,actual_short_T=[184,234,240,398],actual_short_PP_histogram=host['actual_qualified_PP_shape_histogram'],
  frozen_tokenizer_import_pin='ff86bd9e236ecd70a471af4b2b0ab32d15b481dedba2e870fcaf538520cd97a0',
  dead_still_exact_COMMITTED_and_documentation_corrected=True,old_frozen_v1_BLOCKED_preserved=True,
  host_checker_reexecuted_exact=True,host_sha256=sha(D/'host-review.json'),remaining_blockers=[],
  GPU_MI50_HTTP_engine_build_lease_not_called=True,actual_HC_PW2_state_results_pending=True,
  performance_AgentOps_or_production_qualification_claim=False)
if __name__=='__main__':
 result=main();path=A/(NAME+'-independent-review.json');data=(json.dumps(result,indent=2,sort_keys=True)+'\n').encode()
 if path.exists():assert path.read_bytes()==data
 else:
  with path.open('xb')as f:f.write(data)
 print(json.dumps(dict(status=result['status'],report_sha256=sha(path),remaining_blockers=[])))
