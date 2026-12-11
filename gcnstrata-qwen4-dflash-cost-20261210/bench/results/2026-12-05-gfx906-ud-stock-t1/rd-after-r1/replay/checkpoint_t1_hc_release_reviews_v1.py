#!/usr/bin/env python3
"""Preserve reviewed release tooling and independent qualification before commit."""
from pathlib import Path
import hashlib,json,shutil
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
G=Path('/home/opencode/ai/GCNStrata-ud-loopfast-20261204')
B=G/'bench/results/2026-12-05-gfx906-ud-stock-t1';R=B/'rd-after-r1';Q=R/'hc-runtime-qualification'
D=A/'t1-hc-release-preparation-v1.draft'
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def put(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def main():
 assert sha(B/'MANIFEST.json')=='0ae9abfaf900a09a8957ca4dd3e50ca5d48def9fcc25167baae9ef7b9d730320'
 old=read(B/'MANIFEST.json')
 for name,row in old['files'].items():assert sha(B/name)==row['sha256']
 assert sha(D/'draft-manifest.json')=='944069b712ed29a334cfd3dd19233c741c5cae95070ee4c3c18dfbd7b34ac132'
 pins={'t1-hc-release-preparation-v1-host-review.json':'ab32b74a37d77c6808f8fb7daaadaaef4cffd84a87bb5c54eb44e3037ede2796',
  't1-hc-release-preparation-v1-root-tooling-review.json':'d1bdee68f14eb269309712120a690789512fa5e6ead931928ef0ffc834f4eb0a',
  't1-hc-qualification-independent-review-v1.json':'8e89537d357b8ff3c1fd3c9b84b54320aabc0fd5c1205ea458cccf9d8ba54c90',
  't1-hc-release-preparation-v1-draft-receipt.json':'f76777ebd75655b6c2d419f1102345f5f736a91706b668fef3357b50b12d2401'}
 for name,pin in pins.items():assert sha(A/name)==pin
 independent=read(A/'t1-hc-qualification-independent-review-v1.json')
 assert independent['status']=='INDEPENDENT_HC_QUALIFICATION_SCOPED_REPLAY_PASS'and not independent['blockers']
 assert independent['root_proof_sha256']=='7605748f95b0b01f51fcb7c29cf33b3581ddbff6006a795f4440178cc6a6c10e'
 copied=[]
 def copy(src,dst):
  assert src.is_file()and not src.is_symlink()and not dst.exists();dst.parent.mkdir(parents=True,exist_ok=True)
  shutil.copy2(src,dst);assert sha(src)==sha(dst)
  copied.append(dict(source=str(src),target=str(dst.relative_to(B)),sha256=sha(src),bytes=src.stat().st_size))
 for name,pin in read(D/'draft-manifest.json')['files'].items():
  assert sha(D/name)==pin;copy(D/name,Q/'tools-draft'/name)
 copy(D/'draft-manifest.json',Q/'tools-draft/draft-manifest.json')
 for name in pins:copy(A/name,Q/name)
 for name in ['prepare_t1_hc_release_tools_draft_v1.py','review_t1_hc_release_draft_v1.py','review_t1_hc_qualification_independent_v1.py',
              'review_t1_hc_release_tooling_root_v1.py','checkpoint_t1_hc_release_reviews_v1.py']:
  copy(A/name,R/'replay'/name)
 templates=A/'t1_hc_release_tools_draft_v1_src'
 for p in sorted(templates.iterdir()):
  if p.is_file():copy(p,Q/'tooling-templates'/p.name)
 copy_map=read(Q/'copy-map.json');copy_map['files']+=copied;put(Q/'copy-map.json',copy_map)
 note=R/'HC_QUALIFIED_NEXT.md'
 note.write_text(note.read_text()+'\n## Independent replay and release source review\n\nIndependent review8e89537d replays all4archives/1679raw files and the HTTP/state/semantic/assembler outputs without writing existing receipts. No blockers. Root read the runtime diff and every callable build/release script, verified actual HTTP native args and the exact three-flag production delta; reviewd1bdee68. Host tooling reviewab32b74a. Published canonical commit and actual CPU build/deployment remain separate pending steps.\n')
 goal=G/'docs/goals/2026-12-03-ud-loopfast-t2.md';before=sha(goal)
 assert before=='f25531d85a9038bb691e082226aafb6dacb03864ee46c87ab401761f7ee9157a'
 goal.write_text(goal.read_text()+'\nIndependent HC qualification replay8e89537d357b8ff3c1fd3c9b84b54320aabc0fd5c1205ea458cccf9d8ba54c90:4archives/1679raw files, all58HTTP/28298SSE/64native and state/semantic/root-proof objects exact; blockers0. Root release tooling sourced1bdee68f14eb269309712120a690789512fa5e6ead931928ef0ffc834f4eb0a and hostab32b74a confirm selected R1 recovery, full canonical tree,9libraries/N4 identity, noGPU CPU build, exact3HC env delta. Actual canonical build and deployment still pending; default feature OFF.\n')
 files={str(p.relative_to(B)):dict(sha256=sha(p),bytes=p.stat().st_size)for p in sorted(B.rglob('*'))if p.is_file()and p!=B/'MANIFEST.json'}
 put(B/'MANIFEST.json',dict(schema=old['schema'],files=files))
 receipt=dict(status='HC_RELEASE_REVIEWS_CURATED',files=len(files),bytes=sum(x['bytes']for x in files.values()),
  manifest_sha256=sha(B/'MANIFEST.json'),goal_before_sha256=before,goal_after_sha256=sha(goal),new_copies=len(copied),
  runtime_changes=False,production_changes=False)
 out=A/'t1-hc-release-reviews-checkpoint-v1.json';assert not out.exists();put(out,receipt);print(json.dumps(receipt))
if __name__=='__main__':main()
