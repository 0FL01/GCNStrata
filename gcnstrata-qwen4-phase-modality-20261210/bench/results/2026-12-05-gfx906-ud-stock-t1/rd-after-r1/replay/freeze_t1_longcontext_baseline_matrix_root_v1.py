#!/usr/bin/env python3
"""Root source/fixture replay and explicit R1-only freeze; never launches hardware."""
from pathlib import Path
import ast,hashlib,io,json,shutil,subprocess,tarfile,tempfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
G=Path('/home/opencode/ai/GCNStrata-ud-loopfast-20261204')
N='t1-longcontext-baseline-matrix-v1';OLD=A/(N+'.draft');D=A/N
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def put(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def check_files(root,manifest):
 for n,pin in manifest['files'].items():
  p=root/n;assert not Path(n).is_absolute()and '..'not in Path(n).parts and p.is_file()and not p.is_symlink()and sha(p)==pin,n
 assert {str(p.relative_to(root))for p in root.rglob('*')if p.is_file()}==set(manifest['files'])|{'manifest.json'}
def main():
 assert sha(OLD/'manifest.json')=='74f0bb0b08476b7b6807697ccb23b8adc4f6e2d0e4c8409576b43af5a02c6fab'
 old=read(OLD/'manifest.json');assert old['draft']and not old['frozen']and len(old['files'])==249
 check_files(OLD,old)
 assert sha(OLD/'host-review.json')=='53627002ec07b24d82c068addffcab66a6eca0bd69cb57cdd72c644722f52c86'
 host=subprocess.run(['python3','-B',str(OLD/'host_check.py'),str(A),'--allow-draft'],text=True,capture_output=True,check=True,timeout=120)
 assert json.loads(host.stdout)==read(OLD/'host-review.json')
 source=read(OLD/'fixture/source-provenance.json');assert source['commit']=='9b506394674ac6165c06005c78295221365a50fa'
 canonical_checks=[]
 for n,e in source['files'].items():
  assert not Path(n).is_absolute()and '..'not in Path(n).parts
  content=subprocess.check_output(['git','-C',str(G),'show',source['commit']+':'+n])
  assert hashlib.sha256(content).hexdigest()==sha(OLD/'fixture/canonical'/n)==e['sha256'],n
  canonical_checks.append(n)
 assert len(canonical_checks)==174
 request=read(OLD/'fixture/original-request.json')
 assert request['messages'][-1]['content'].startswith('The Settings configuration updater has regressed:')
 assert 'Do not replace or weaken the tests.'in request['messages'][-1]['content']
 # Frozen, user-independent parser/renderer proof: all five full prompts replayed above.
 proof=read(OLD/'fixture/fixture-provenance.json')
 assert [x['n']for x in proof['cases']]==[4096,16384,65536,131072,262144]
 assert all(x['first_turn']==862 and x['literal_source_markers_safe']and not x['token_slicing']and not x['repetitive_filler']for x in proof['cases'])
 kit=A/'t1-selected-pw2-lease-r1-v2';km=read(kit/'kit-manifest.json')
 for n,pin in km['files'].items():assert sha(OLD/n)==sha(kit/n)==pin,n
 assert len(km['files'])==4
 pins=read(OLD/'t1-lease-pins.json');assert pins['selected']['ELF']=='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
 assert pins['deployed_sha256']=='2292131d49b24255022faffd3686c7bab1c49cb2e7d566c30bcc619e7fe98133'and not pins['automatic_I15_fallback']
 assert not D.exists();shutil.copytree(OLD,D)
 admission=dict(status='ROOT_EXPLICIT_R1_ONLY_BENCHMARK_ADMISSION',selected_commit=source['commit'],
  selected_ELF=pins['selected']['ELF'],selected_deployed_sha256=pins['deployed_sha256'],
  launch_after_current_HTTP_lease_and_receipt_collection_only=True,selection_change_requires_new_packet=True,
  automatic_latest_or_recovery_rebinding=False,GPU_launched=False,source_canonical_files_independently_verified=len(canonical_checks),
  full_prompt_lengths=[4096,16384,65536,131072,262144],native_caps=[256,512],fresh_engines=1,
  no_KV_reuse=True,natural_EOS_preserved=True,cross_cap_equality_gate=False,AgentOps_task_quality_claim=False,
  one_sample_per_length_cap_no_CI=True,previous_draft_manifest_sha256=sha(OLD/'manifest.json'),
  previous_draft_host_sha256=sha(OLD/'host-review.json'),source_and_task_and_runtime_and_budget_bytes_unchanged=True)
 put(D/'root-admission.json',admission)
 text=(D/'README_RU.md').read_text()
 text=text.replace('# Stock T1 R1 — draft cold-context baseline matrix','# Stock T1 R1 — frozen cold-context baseline matrix',1)
 old_para='Пакет пока **draft, без аппаратного admission**. `runtime.frozen()` отказывает до запуска engine. Последующий freeze требует отдельного root review очереди и выбранного production.'
 new_para='Пакет **frozen после root source/host review**, только для явно выбранного T1 R1. Запуск разрешён после завершения текущего HTTP lease и сбора его receipts; если production изменился, этот пакет не запускается и не перепривязывает recovery автоматически.'
 assert text.count(old_para)==1;text=text.replace(old_para,new_para)
 text+='\nRoot проверил все174 canonical source bytes непосредственно через git9b, повторил CPU encode пяти полных prompts, checked4lease files и не изменил runtime/fixtures/budgets. См. root-admission.json. Root admission не является результатом GPU benchmark.\n'
 (D/'README_RU.md').write_text(text)
 manifest=dict(old,frozen=True,draft=False)
 manifest['files']={str(p.relative_to(D)):sha(p)for p in sorted(D.rglob('*'))if p.is_file()and p.name!='manifest.json'}
 # Nested fixture/manifest.json is payload, not the outer manifest.
 manifest['files']['fixture/manifest.json']=sha(D/'fixture/manifest.json')
 put(D/'manifest.json',manifest)
 fresh=subprocess.run(['python3','-B',str(D/'host_check.py'),str(A)],text=True,capture_output=True,check=True,timeout=120)
 observed=json.loads(fresh.stdout);assert observed['status']=='NC_LONGCONTEXT_BASELINE_MATRIX_FROZEN_HOST_PASS'
 assert observed['whole_draft_hardware_admission']and observed['GPU_MI50_HTTP_engine_build_lease_Docker_or_tool_calls_started']is False
 put(D/'host-review.json',observed);manifest['files']['host-review.json']=sha(D/'host-review.json');put(D/'manifest.json',manifest)
 assert len(manifest['files'])==250;check_files(D,manifest)
 changed=[n for n in old['files']if sha(D/n)!=old['files'][n]]
 assert changed==['README_RU.md','host-review.json']or set(changed)=={'README_RU.md','host-review.json'}
 for p in D.rglob('*.py'):ast.parse(p.read_bytes(),filename=str(p.relative_to(D)))
 archive=A/(N+'-input.tar.gz');assert not archive.exists()
 with tarfile.open(archive,'w:gz')as t:
  for n in sorted(set(manifest['files'])|{'manifest.json'}):t.add(D/n,arcname=n,recursive=False)
 with tempfile.TemporaryDirectory(prefix='t1-longcontext-root-readback-')as tmp:
  td=Path(tmp)
  with tarfile.open(archive,'r:gz')as t:
   ms=t.getmembers();assert len(ms)==251 and all(x.isfile()and not Path(x.name).is_absolute()and '..'not in Path(x.name).parts for x in ms)
   t.extractall(td,filter='data')
  check_files(td,manifest)
  out=subprocess.run(['python3','-B',str(td/'host_check.py'),str(A)],text=True,capture_output=True,check=True,timeout=120)
  assert json.loads(out.stdout)==observed
 check_files(OLD,old);check_files(D,manifest)
 receipt=dict(name=N,sha256=sha(archive),bytes=archive.stat().st_size,manifest_sha256=sha(D/'manifest.json'))
 put(A/(N+'-input-receipt.json'),receipt)
 review=dict(status='ROOT_T1_LONGCONTEXT_FROZEN_SOURCE_HOST_REVIEW_PASS',**receipt,payload_files=250,tar_members=251,
  source_canonical_files_verified=canonical_checks,full_prompt_replay=True,tar_data_filter_host_replay=True,
  changed_draft_files=changed,lease_kit_byte_exact=True,selected_T1_R1_only=True,GPU_launched=False,
  production_selection_unchanged=True,admission_sha256=sha(D/'root-admission.json'),host_sha256=sha(D/'host-review.json'))
 put(A/(N+'-root-review.json'),review)
 print(json.dumps(dict(**receipt,review_sha256=sha(A/(N+'-root-review.json')),host_sha256=sha(D/'host-review.json'),GPU_launched=False)))
if __name__=='__main__':main()
