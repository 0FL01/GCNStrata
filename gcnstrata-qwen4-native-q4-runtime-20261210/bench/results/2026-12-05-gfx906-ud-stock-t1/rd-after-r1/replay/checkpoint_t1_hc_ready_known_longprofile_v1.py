#!/usr/bin/env python3
"""Curate completed receipts without altering originals or user goal history."""
from pathlib import Path
import hashlib,json,shutil
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
G=Path('/home/opencode/ai/GCNStrata-ud-loopfast-20261204')
B=G/'bench/results/2026-12-05-gfx906-ud-stock-t1';R=B/'rd-after-r1'
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def main():
 old=read(B/'MANIFEST.json');assert sha(B/'MANIFEST.json')=='c0499e081fbced5d77498cbd8ede81c0e7e6bb6aa8a2384d61be573aa1039e20'
 for name,row in old['files'].items():assert sha(B/name)==row['sha256']and(B/name).stat().st_size==row['bytes']
 copied=[]
 def copy(src,dst):
  src=Path(src);dst=Path(dst);assert src.is_file()and not src.is_symlink()and not dst.exists()
  dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst);assert sha(src)==sha(dst)
  copied.append(dict(source=str(src),target=str(dst.relative_to(B)),sha256=sha(src),bytes=src.stat().st_size))
 groups=[('t1-hc-short-default-pw2-state-v2','hc-state-completed'),('t1-known-pp4-native-abba-v3','known-native-v3'),
  ('t1-longpp-agentops-profile-v1','t1-longpp-agentops-profile-v1'),('t1-hc-profile-feedback-heldout-v1','hc-profile-heldout'),
  ('t1-longcontext-baseline-matrix-v1','longcontext-baseline-prelaunch')]
 for name,directory in groups:
  for suffix in ['input.tar.gz','input-receipt.json','receipts.tar.gz','archive-receipt.json','root-review.json','root-analysis.json',
                 'independent-review.json','semantic-probes.json','frozen-readback.json','independent-freeze-readback.json','launch.json']:
   p=A/(name+'-'+suffix)
   if p.exists():copy(p,R/directory/suffix)
  assert(R/directory/'input.tar.gz').exists()and(R/directory/'root-review.json').exists()
  if name!='t1-longcontext-baseline-matrix-v1':assert(R/directory/'receipts.tar.gz').exists()and(R/directory/'root-analysis.json').exists()
 for src,target in [(A/'t1-hc-release-preparation-v1/root-qualification.json','hc-runtime-qualification/root-qualification.json'),
  (A/'t1-hc-root-qualification-assembly-v1.json','hc-runtime-qualification/assembly-receipt.json'),
  (A/'t1-hc-short-v5-worktree-integration-receipt.json','hc-runtime-qualification/worktree-integration.json'),
  (A/'t1-longpp-profile-collector-derivation-v1.json','t1-longpp-agentops-profile-v1/collector-derivation.json'),
  (A/'t1-longcontext-baseline-matrix-v1-freeze-failure-v1.json','longcontext-baseline-prelaunch/preserved-freeze-failure-v1.json')]:copy(src,R/target)
 scripts=['analyze_t1_hc_default_pw2_state_root_v2.py','prepare_t1_known_pp4_native_abba_v3.py',
  'review_t1_known_pp4_native_abba_root_v3.py','analyze_t1_known_pp4_native_abba_root_v3.py',
  'prepare_t1_longpp_agentops_profile_v1.py','review_t1_longpp_agentops_profile_root_v1.py',
  'analyze_t1_longpp_agentops_profile_root_v1.py','collect_t1_longpp_profile_packet_v1.py',
  'prepare_t1_hc_profile_feedback_heldout_v1.py','review_t1_hc_profile_feedback_heldout_root_v1.py',
  'review_t1_feedback_pipe_result_v1.py','analyze_t1_hc_profile_heldout_root_v1.py','probe_t1_feedback_pipe_semantics_v1.py',
  'prepare_t1_longcontext_baseline_matrix_v1.py','freeze_t1_longcontext_baseline_matrix_root_v1.py',
  'freeze_t1_longcontext_baseline_matrix_root_v2.py','assemble_t1_hc_runtime_qualification_v1.py',
  'update_t1_post_r1_state_known_goal_v1.py','checkpoint_t1_hc_ready_known_longprofile_v1.py']
 for name in scripts:
  p=A/name;assert p.is_file(),name
  target=R/'replay'/name
  if target.exists():assert sha(target)==sha(p)
  else:copy(p,target)
 assert sha(R/'t1-longpp-agentops-profile-v1/receipts.tar.gz')=='d7928388e5e3575936cf72d87464d599b80b33771dfd9a16c731ddd76165b8fe'
 assert(R/'t1-longpp-agentops-profile-v1/receipts.tar.gz').stat().st_size==42337035
 proof=read(A/'t1-hc-release-preparation-v1/root-qualification.json')
 assert sha(A/'t1-hc-release-preparation-v1/root-qualification.json')=='7605748f95b0b01f51fcb7c29cf33b3581ddbff6006a795f4440178cc6a6c10e'
 note='''# HC qualification, KNOWN short prefill and long AgentOps profile

Selected production at this checkpoint is T1 R1, commit9b506394 / ELF404b3d41.
HC candidate ELF322c3e3c has completed its scoped runtime qualification. Canonical
published build and production selection remain pending; this file does not claim
a deployment. The runtime opt-in stays default OFF. New expert placement, KNOWN,
prefill pipeline and HTTP budget policy are not selected here.

## HC qualification

The existing N4 arithmetic now has a guarded ordinary T1 owner path. It reuses
dead call-scoped scratch, requests no new HC device storage and drains all owner
streams before reuse/release. No new kernel, model weights or numeric format.

Serial shadow:1,044,096 actual FP32 activation words exact,72requests, four-owner
committed state and68first-logits dumps. Current defaultCPU/PW2 state:69requests,
264owner observations, v4→v5OFF bridge and HC OFF→ON exact, including forced MTP
rollback, STOP/drain/reset, live and parked remount, physical block completion,
64K and256K. These are scoped committed-state gates, not a universal equality
claim for every inactive raw MTP/QSA backing cell.

Native clean ABBA: both paired short prefill measurements improve, C04−3.31%
and C01−3.96%; no long-prefill or sustained-decode speedup. Original strict
cache-accounting FAIL remains a FAIL. Its separate preregistered logical replay
passes; timing-dependent serviced/doomed work remains in raw receipts.

Matched frozen HTTP HC OFF/ON: both SAVE and logit-bias tasks pass unchanged
goldens, with identical10119completion tokens,19turns,23tools,0argument errors,
normalized actual requests/responses/final files and full native input/output
IDs (including drained tokens), MTP/prefix/PP. Tests-pass264.633899→261.640317s,
−1.1312% in one fresh pair. No confidence interval. Native observer I/O is inside
HTTP wall; startup is outside. Actual HC direct672calls, T93/95/96/100/214/335,
21drains on each owner, zero requested HC scratch.

The two HC arms retain identical existing semantic defects: logit21/29 frozen
probes, SAVE16/16. Runtime equivalence does not imply a perfect generated fix.
Root qualification7605748f revalidates1679raw files across four archives.

## New expert placement is not qualified

The new profile used the same15944slots and per-layer allocation geometry,
replacing2231resident pairs. Native coding throughput improved, but numerical
CPU/GPU dispatch changed trajectories. In frozen HTTP SAVE reached12-turn limit;
logit passed124.997909s. Full-suite tests-pass is null, not a partial speedup.
Final SAVE source passes16bounded probes, but no successful test run after the
last edit occurred inside the frozen budget. Logit passes28/29 probes: eight
improvements and one lost reverse_order_valid_dict case. Pass-set containment
fails. No golden, model budget, output or original combined FAIL is changed.

## KNOWN_PP4 actual short-path gain, qualification incomplete

Eight fresh R1 processes, OFF/ON/ON/OFF with positive32 and negative97 isolated.
All36requests match logical input/output/text/MTP/prefix/PP. Actual width6 path
uses [6749,6811) for the prime and [6812,6839) for append32. Two pairs:
append32 PP1534.85→1252.15ms, TTFT1565.57→1282.82ms,
wall2469.65→2185.66ms; negative97 and sustained decode do not improve.
Owner-state/partial-known STOP/drain/reset/remount/256K/HTTP gates remain pending.

## Real long AgentOps native profile

Actual current T1 runconfig turn11 was reconstructed with pinned production
renderer/tokenizer:15635input IDs,512output IDs, native diagnostic sampler.
Historical receipts did not record input IDs; historical byte equality is not
claimed. Clean PP24273ms=644.131tok/s, TG7336.7ms=69.786tok/s,
TTFT24310.756ms, MTP216/295,296windows/1.73tokens per window/24.79ms per window.
Clean/traced full IDs and logical protocol match. This native slice does not run
AgentOps tools/tests and is not an end-to-end task-quality measurement.

Tracer adds12.94% to decode time; detached control differs0.045%. Decode has
complete bidirectional launch correlations. Prefill has615unmatched launch API
records, all in PP: coverage is partial, and no true GPU idle or complete PP
kernel budget is claimed. No HBM/PMC or measured occupancy claim.

Observed overlapping PP unions:BLAS11.00s, UDdirectMMQ8.09s, QSA5.68s;
DMA9.90s overlaps compute22.34s over24.44s. Do not sum these into removable time.
Decode owner unions2.76/3.53/3.39/4.65s indicate a heavier last owner with MTP;
they do not prove which dependency is the critical path. Next component work
must identify actual geometry/dispatch and measure E2E, not add inclusive waits.

## Long-context baseline and reproduction

The frozen R1 matrix uses unique canonical source context plus an original
AgentOps task, exact full prompts4/16/64/128/256K and caps256/512, cold KV and
unchanged reserves. It is running at this checkpoint. Natural EOS is retained;
a shorter answer does not qualify sustained256/512-token decode. A complementary
long coding workload will address this if the task naturally stops early.

Each packet directory contains immutable input.tar.gz, receipts.tar.gz where
complete, root analysis and transport receipts. copy-map.json maps curated files
back to their original A paths. Use safe regular-file-only extraction, python3 -B
and the pinned source/observer dependencies; replays run on NC without GPU.
The exact paths and all hashes are in the parent MANIFEST.json. Hardware runs
require a lease bound to the currently selected T1; do not invoke old I15 recovery.
'''
 (R/'HC_QUALIFIED_NEXT.md').write_text(note)
 goal=G/'docs/goals/2026-12-03-ud-loopfast-t2.md';before=sha(goal)
 assert before=='a4388f09397a9bc12c4bcf75703c7e218f6987fb25334affde5ce3b8ab869d56'
 text=goal.read_text();start=text.index('**Квалификация и следующий опыт:**');end=text.index('\n\n**Explicit rollback:**',start)
 live='''**Квалификация и следующий опыт:** R1 сохраняет пройденные state/MTP/STOP/drain/reset/remount/256K и authenticated HTTP gates. HC short завершил отдельную квалификацию: serial shadow1,044,096 FP32 words exact; matched default-PW2 state69requests/264owner observations, v4→v5OFF и HC OFF→ON exact. Clean ABBA даёт shortPP C04−3.31%/C01−3.96%, без выигрыша longPP/decode; исходный strict FAIL20async cache-counter differences сохранён. Frozen HTTP HC OFF/ON имеет одинаковые10119tokens/19turns/23tools и full native IDs/MTP/prefix/PP; tests-pass264.633899→261.640317s(−1.1312%, одна пара). Те же semantic probes: logit21/29, SAVE16/16. Root proof7605748f reverified1679raw files. Три HC source files готовы к canonical commit/build; production пока R1/HCoff.

**Отклонённый placement:** новый T1 profile улучшал native TG, но SAVE достиг turn_limit12; full-suite tests-pass отсутствует. Logit28/29 probes улучшил восемь случаев и потерял один reverse-order case. Original combined HTTP job1/lease1 сохранён; отдельный HC exact gate PASS. Новый profile не выбирается, budgets/goldens не менялись. KNOWN_PP4v3 даёт actual append32 PP1534.85→1252.15ms и wall2469.65→2185.66ms в обеих парах при full logical parity; partial-STOP/state/256K/AgentOps ещё pending, production KNOWN0.

**Профиль и текущая очередь:** actual AgentOps15635IDs/cap512: clean644.13PP/69.79TG, MTP216/295,24.79ms/window. Traced decode+12.94%;615unmatched launch APIs только в PP означают partial PP coverage. Перекрывающиеся GEMM/MMQ/QSA/DMA интервалы не складываются в потенциальную экономию. Запущена frozen R1 cold4K–256K×cap256/512 matrix; natural EOS остаётся, short outputs не выдаются за sustained decode. На NC готовится canonical HC release; GPU build/promotion только после завершения и recovery текущего lease. Следом complementary long coding decode и KNOWN state/partial-STOP qualification, затем компонентная гипотеза по фактическому longPP bottleneck.'''
 text=text[:start]+live+text[end:]
 text+='\n\n### HC runtime qualified, placement rejected, longPP profile completed\n\n'
 text+='Current selected runtime remains T1 R1 until the separate canonical build and deployment.\n\n'+note.split('## HC qualification\n\n',1)[1]
 text+='\nHC root proof SHA7605748f95b0b01f51fcb7c29cf33b3581ddbff6006a795f4440178cc6a6c10e.\n'
 text+='HTTP raw29c5283c7f7e7987ed4b0b154def39fc9bb5b897de95b7d11bc27e845f383590,6507383B/1187files; rootebbfb86ee70c72a5a66e903ee7ef94c4ea9d76bdcdd2e1bda63b85c6d47c76aa.\n'
 text+='Longprofile rawd7928388e5e3575936cf72d87464d599b80b33771dfd9a16c731ddd76165b8fe,42337035B/138files; rootbdb1766339c222a8ea576b13f0d24ba238a888d031d44fcc8c29400e8ee9b9be.\n'
 text+='Longmatrix inputaff597117a10249d640cd01bcd039f71160476dd26b68fe9fd95d68334a28a4e, rootreview70ff478af246413569808827ca882d5e1f7a02b7f45084da5202610a5763e418; frozen-v1 manifest enumeration bug preserved, v2 only excludes outer manifest.\n'
 goal.write_text(text)
 (R/'README.md').write_text((R/'README.md').read_text()+'\n\n## Completed qualification update\n\nSee [HC_QUALIFIED_NEXT.md](HC_QUALIFIED_NEXT.md) for completed HC state/HTTP qualification, the rejected numerical placement policy, KNOWN native ABBA, and the long AgentOps profile. Earlier pending statements above are historical checkpoints. R1 remains selected until an independently recorded HC canonical build and deployment.\n')
 write(R/'hc-runtime-qualification/copy-map.json',dict(schema='exact-artifact-copy-map-v1',files=copied))
 files={str(p.relative_to(B)):dict(sha256=sha(p),bytes=p.stat().st_size)for p in sorted(B.rglob('*'))if p.is_file()and p!=B/'MANIFEST.json'}
 write(B/'MANIFEST.json',dict(schema=old['schema'],files=files))
 receipt=dict(status='HC_QUALIFICATION_AND_COMPLETED_RND_CHECKPOINT_CURATED',copied_files=len(copied),
  files=len(files),bytes=sum(x['bytes']for x in files.values()),manifest_sha256=sha(B/'MANIFEST.json'),
  goal_before_sha256=before,goal_after_sha256=sha(goal),root_qualification_sha256=sha(A/'t1-hc-release-preparation-v1/root-qualification.json'),
  production_selection_unchanged=True,source_files_already_integrated_not_changed_by_checkpoint=True)
 out=A/'t1-hc-ready-known-longprofile-checkpoint-v1.json';assert not out.exists();write(out,receipt);print(json.dumps(receipt))
if __name__=='__main__':main()
