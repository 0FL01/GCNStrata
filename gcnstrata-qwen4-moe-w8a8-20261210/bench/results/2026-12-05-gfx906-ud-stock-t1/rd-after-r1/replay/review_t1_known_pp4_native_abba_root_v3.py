#!/usr/bin/env python3
"""Root source/closure review of separate fresh cache histories; no GPU action."""
from pathlib import Path
import ast,hashlib,json,sys,tarfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
N='t1-known-pp4-native-abba-v3';D=A/N;O=A/'t1-known-pp4-native-abba-v2'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def fn(p,n):
 tree=ast.parse(Path(p).read_bytes())
 return ast.dump(next(x for x in tree.body if isinstance(x,ast.FunctionDef)and x.name==n),include_attributes=False)
assert not sys.flags.optimize
prior=A/'t1-known-pp4-native-abba-v2-root-review.json';failure=A/'t1-known-pp4-native-abba-v2-root-failure-analysis.json'
assert sha(prior)=='ac9fabbd7021dfb06c76fa058ea1e3c91339c60f90fbe69a2419f86ef5d2a0a2'
assert sha(failure)=='919b8212d56a0762c90c8bbc2ed68591ac1a73a6e47e0202470182e89f5466f3'
r=read(A/(N+'-input-receipt.json'));m=read(D/'manifest.json');old=read(O/'manifest.json');archive=A/(N+'-input.tar.gz')
assert sha(archive)==r['sha256']=='4a4c726b57822fd717d653a32507b106793d12258685b194a25d1e727c815bb4'
assert archive.stat().st_size==r['bytes']==1337419
assert sha(D/'manifest.json')==r['manifest_sha256']=='887adf05d12fedcd44ab479a17a7d9f0016c06ebd98300c24e541ce1e68bf681'
assert len(m['files'])==91
for root,manifest in ((D,m),(O,old)):
 for n,pin in manifest['files'].items():
  p=root/n;assert p.is_file()and not p.is_symlink()and sha(p)==pin
  assert oct(p.stat().st_mode&0o777)==manifest['modes'][n]
assert {str(p.relative_to(D))for p in D.rglob('*')if p.is_file()}==set(m['files'])|{'manifest.json'}
seen=set();normalized=[]
with tarfile.open(archive,'r:gz')as t:
 for f in t:
  assert f.isfile()and not Path(f.name).is_absolute()and '..'not in Path(f.name).parts and f.name not in seen;seen.add(f.name)
  p=D/f.name;assert t.extractfile(f).read()==p.read_bytes()and(f.mode&0o777)==p.stat().st_mode&0o777
  filtered=tarfile.data_filter(f,str(D));assert not(filtered.mode&0o022)
  if filtered.mode!=f.mode:normalized.append(f.name)
assert len(seen)==92
changed={n for n in old['files']if sha(D/n)!=sha(O/n)}
assert changed=={'README_RU.md','checks.py','donor-provenance.json','driver.py','host-review.json','host_check.py','runtime.py','source-review.json','wire.py'}
assert len(set(old['files'])-changed)==55
assert (D/'runtime.py').read_text()==(O/'runtime.py').read_text().replace("m['schema']=='t1-known-pp4-native-abba-v2'","m['schema']=='t1-known-pp4-native-abba-v3'")
for n in ('native-args.json','env.json','prompt-ids.json','agentops-input.json','protocol.py','baseline_control.py','helpers.py','owned_container.py','strata_tokenizer.py','lease.sh','t1_lease_runtime.py','t1-lease-pins.json','lease-template.sha256'):
 assert sha(D/n)==sha(O/n),n
for name in ('signature','physical','section','dispatch','known','known_witness'):
 assert fn(D/'checks.py',name)==fn(O/'checks.py',name)
for name in ('identity','resource','clocks','put'):
 assert fn(D/'wire.py',name)==fn(O/'wire.py',name)
readback=read(A/(N+'-frozen-readback.json'))
assert sha(A/(N+'-frozen-readback.json'))=='687989daad098aeb212842ad412b53d4983001f673e7bc5402ed6777323f07ed'
assert readback['staged_host_result_equal']and readback['temporary_staged_directory_removed']
assert set(readback['actual_data_filter_transformation'])==set(normalized)
assert sha(A/'launch_t1_packet.py')=='453d493c78a7dc115ac25dc4a095c8e141179ab252eb13a01bb4c6be97163719'
sys.path.insert(0,str(D));import runtime,host_check,checks
runtime.frozen();runtime.metadata()
assert json.loads(json.dumps(host_check.main()))==read(D/'host-review.json')
old_tree=ast.parse((O/'checks.py').read_bytes())
old_plan=next(ast.literal_eval(x.value)for x in old_tree.body if isinstance(x,ast.Assign)and any(isinstance(v,ast.Name)and v.id=='PLAN'for v in x.targets))
assert checks.PLANS['positive32']==old_plan[:5]
assert checks.PLANS['negative97']==old_plan[:2]+old_plan[6:]
assert checks.RESUMES=={'positive32':[0,0,0,0,6812],'negative97':[0,0,0,6747]}
assert set(checks.SIG).isdisjoint(checks.PHYSICAL)
report=dict(status='ROOT_KNOWN_PP4_V3_ISOLATED_CACHE_FIX_HOST_PASS',packet=N,input_sha256=r['sha256'],
 manifest_sha256=sha(D/'manifest.json'),payload_files=91,tar_members=92,unchanged_v2_payloads=55,
 fresh_processes=8,requests=36,sole_inference_delta='STRATA_KNOWN_PP4',
 separate_fresh_engines_remove_unrelated_saved_deeper_checkpoint=True,
 unchanged_production_cache_policy=True,actual_row_persisted_before_unchanged_strict_resume_guard=True,
 unchanged_source_ELF_args_weights_reserves_lease=True,host_replay_equal=True,
 original_v2_failure_preserved=True,source_review_v2_sha256=sha(prior),v2_failure_root_sha256=sha(failure),
 actual_data_filter_and_canonical_modes_checked=True,normalized_mode_files=len(normalized),
 GPU_launched=False,performance_or_state_or_STOP_or_256K_or_AgentOps_qualified=False)
out=A/(N+'-root-review.json');assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(status=report['status'],output=str(out),sha256=sha(out))))

