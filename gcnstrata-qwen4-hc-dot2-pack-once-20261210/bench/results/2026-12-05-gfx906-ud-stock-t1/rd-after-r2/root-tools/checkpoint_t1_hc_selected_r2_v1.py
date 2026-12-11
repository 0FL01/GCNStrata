#!/usr/bin/env python3
"""Curate actual HC R2 and completed baseline evidence without touching earlier checkpoints."""
from pathlib import Path
import hashlib,json,shutil,subprocess
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
G=Path('/home/opencode/ai/GCNStrata-ud-loopfast-20261204')
B=G/'bench/results/2026-12-05-gfx906-ud-stock-t1';D=B/'rd-after-r2'
C=A/'t1-hc-release-preparation-v1.draft/canonical-982eaa89ca79';H=A/'t1-hc-release-preparation-v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def put(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def main():
 assert not D.exists()
 assert subprocess.check_output(['git','-C',str(G),'rev-parse','HEAD'],text=True).strip()=='982eaa89ca79150e99f795ac1055e745a0afe242'
 assert subprocess.check_output(['git','-C',str(G),'status','--porcelain'],text=True)==' M docs/goals/2026-12-03-ud-loopfast-t2.md\n'
 assert sha(B/'MANIFEST.json')=='f18f0f341229102a07a7239b4e8c24e97c5627a4aa2e9527ecc04252147012ed'
 old=read(B/'MANIFEST.json')
 for n,e in old['files'].items():assert sha(B/n)==e['sha256']and(B/n).stat().st_size==e['bytes'],n
 selected=read(H/'actual-deployment/deployed.json');assert selected['status']=='QUALIFIED_STOCK_T1_HC_SELECTED'
 assert sha(H/'actual-deployment-readback.json')=='a9ab618e36a93bda33e31261cf44392c15b1722d434576eb95536b7a93995d90'
 mapping={}
 def add(src,dst):
  src=Path(src);rel=str(dst);assert src.is_file()and not src.is_symlink()and src.is_relative_to(A)
  assert not Path(rel).is_absolute()and '..'not in Path(rel).parts and rel not in mapping
  assert src.stat().st_size<12*1024*1024,(src,src.stat().st_size)
  mapping[rel]=dict(source=str(src.relative_to(A)),sha256=sha(src),bytes=src.stat().st_size)
 def tree(src,dst):
  src=Path(src)
  for p in sorted(src.rglob('*')):
   if p.is_file():add(p,Path(dst)/p.relative_to(src))
 tree(C/'actual-build-v1','canonical-build/actual')
 tree(C/'tools','canonical-build/tools');tree(C/'production-tools','production/tools')
 for n in('source-inputs.json','actual-build-readback-v1.json','remote-build-launch-v1.json'):add(C/n,'canonical-build/'+n)
 for n in('configure.json','canonical-selection.json','candidate.patch','candidate-source-pins.json','candidate-source-receipt.json','candidate-build-receipt.json'):
  add(C/'payload'/n,'canonical-build/payload/'+n)
 for n in('actual-deployment','actual-release'):tree(H/n,'production/'+n)
 for n in('actual-deployment-readback.json','actual-release-readback.json'):add(H/n,'production/'+n)
 tree(A/'t1-selected-hc-lease-r2-v1','selected-lease')
 for n in('prepare_t1_hc_postpromotion_lease_v1.py','freeze_t1_hc_selected_lease_root_v1.py','t1-selected-hc-lease-r2-v1-root-review.json'):
  add(A/n,'selected-lease/source/'+n)
 baseline='t1-longcontext-baseline-matrix-v1';ar=read(A/(baseline+'-archive-receipt.json'));archive=A/Path(ar['path']).name
 assert sha(archive)==ar['sha256']=='a9abf007886fb42fdbc5e45f0fa4c0dd20642af3aa2d7a055c5f9f952fa56dba'
 add(archive,'completed-r1-longcontext/receipts.tar.gz')
 for n in(baseline+'-archive-receipt.json',baseline+'-root-analysis.json',baseline+'-launch.json','analyze_t1_longcontext_baseline_matrix_root_v1.py'):
  add(A/n,'completed-r1-longcontext/'+n)
 N='t1-longcontext-coding-matrix-v2'
 assert sha(A/(N+'-input.tar.gz'))=='5d0c68e8229538409fa5c5ba51de24e4d1ac61a9f23302d93187d73f91bfb71b'
 for n in(N+'-input.tar.gz',N+'-input-receipt.json',N+'-root-review.json',N+'-root-host-review.json',N+'-launch.json',
          N+'-freeze-host-failure-v1.json',N+'-host-control-fix-v1.json','t1-longcontext-coding-matrix-v1-blocked-addendum.json',
          't1-longcontext-coding-draft-v2-derivation.json','t1-longcontext-coding-v2-bound-runtime-derivation.json',
          'prepare_t1_longcontext_coding_matrix_draft_v2.py','derive_t1_longcontext_coding_draft_v2.py','derive_t1_longcontext_coding_bound_runtime_v2.py',
          'freeze_t1_longcontext_coding_matrix_root_v2.py','freeze_t1_longcontext_coding_matrix_root_v3.py'):
  add(A/n,'coding-longcontext-prelaunch/'+n)
 tree(A/'t1_longcontext_coding_matrix_v2_bound_src','coding-longcontext-prelaunch/templates')
 for n in('review_t1_mtp_stage0_source_v1.py','t1-mtp-stage0-independent-source-audit-v1.json','t1-mtp-stage0-independent-source-audit-v1.md',
          't1-mtp-stage0-independent-source-audit-v1.spans.json','t1-mtp-stage0-independent-source-audit-v1-host-check.json'):
  add(A/n,'mtp-stage0-source-audit/'+n)
 for n in('stage_t1_hc_canonical_build_v1.py','collect_t1_hc_canonical_build_v1.py','launch_t1_hc_production_operation_v1.py',
          'collect_t1_hc_release_preparation_v1.py','collect_t1_hc_deployment_v1.py','prepare_t1_hc_deployment_collector_v1.py',
          't1_hc_operation_helpers_v1.py','update_t1_r2_goal_live_v1.py','t1-hc-selected-r2-live-goal-update.json'):
  add(A/n,'root-tools/'+n)
 add(Path(__file__),'root-tools/'+Path(__file__).name)
 goal=G/'docs/goals/2026-12-03-ud-loopfast-t2.md'
 assert sha(goal)=='a8db0df8595886a4a96c616a9700491b6a13c0016c2311520392e7d72a691929'
 text=goal.read_text();before='полный CPU renderer replay PASS, GPU admission ещё pending.'
 after='полный CPU renderer replay и tar data-filter host replay PASS; frozen packet5d0c68e8, root856db7c9, selected-R2 lease запущен (run20261206-042426), measured results pending.'
 assert text.count(before)==1;text=text.replace(before,after,1)
 D.mkdir()
 for rel,e in mapping.items():
  p=D/rel;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(A/e['source'],p);assert sha(p)==e['sha256']
 put(D/'copy-map.json',dict(schema='hc-r2-curated-files-v1',artifact_root=str(A),files=mapping,
  selected_commit=selected['commit'],selected_ELF=selected['actual_ELF'],source_archive_not_duplicated=True,
  source_archive_sha256=read(C/'source-inputs.json')['source_archive_sha256'],source_commit_reproducible=True))
 report=text.split('**ПРИОРИТЕТ ПОЛЬЗОВАТЕЛЯ — НОВЫЙ АКТИВНЫЙ SCOPE',1)[0]
 report+='''## Receipts and reproduction

rd-after-r2/copy-map.json maps every curated byte to its original artifact path and SHA.
canonical-build contains actual build/source/tree receipts, canonical manifest and exact build tools.
production contains actual prepared/deployed/readback receipts and exact deploy/verification tools.
completed-r1-longcontext contains the sealed raw300-file archive and independent replay.
coding-longcontext-prelaunch contains the frozen input packet, host/full-render/source proofs and preserved NC failures.
mtp-stage0-source-audit is independent source review, not root hardware or performance qualification.

The190.9MB generated canonical source archive is retained in A and on MI50 and is reproducible from982eaa89; it is not duplicated into git.
Preparation NOT_SELECTED receipts retain their historical status; later deployed/live receipts establish selection.
New hardware work must use selected-R2 lease b64617dc/2c0afd72. Old R1/I15 leases must not run.
The C04 coding hardware matrix is pending at this checkpoint, with natural EOS and unchanged caps/goldens/budgets.
'''
 (B/'PRODUCTION_R2.md').write_text(report);goal.write_text(text)
 manifest=dict(schema=old['schema'],files={str(p.relative_to(B)):dict(sha256=sha(p),bytes=p.stat().st_size)for p in sorted(B.rglob('*'))if p.is_file()and p!=B/'MANIFEST.json'})
 put(B/'MANIFEST.json',manifest);assert all(manifest['files'][n]==e for n,e in old['files'].items()),'older curated bytes changed'
 subprocess.run(['git','-C',str(G),'diff','--check'],check=True)
 receipt=dict(status='HC_R2_SELECTED_CHECKPOINT_CURATED',selected_commit=selected['commit'],selected_ELF=selected['actual_ELF'],
  added_files=len(mapping),added_payload_bytes=sum(e['bytes']for e in mapping.values()),manifest_sha256=sha(B/'MANIFEST.json'),
  manifest_files=len(manifest['files']),manifest_bytes=sum(e['bytes']for e in manifest['files'].values()),goal_sha256=sha(goal),
  no_runtime_source_changed=True,no_MI50_CPU_build_upload_compression=True,canonical_source_archive_not_git_duplicated=True)
 out=A/'t1-hc-selected-r2-curation-v1.json';assert not out.exists();put(out,receipt);print(json.dumps(receipt))
if __name__=='__main__':main()

