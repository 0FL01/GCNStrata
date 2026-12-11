#!/usr/bin/env python3
"""Append completed evidence and advance only the live T1 queue."""
from pathlib import Path
import hashlib,json
G=Path('/home/opencode/ai/GCNStrata-ud-loopfast-20261204')
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
p=G/'docs/goals/2026-12-03-ud-loopfast-t2.md'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
before=sha(p);assert before=='7885529424a2ca555164c449f728e30aa39de0b7817f7baa2ffb47c0a7cbd70c'
pins={'t1-hc-short-default-pw2-state-v2-root-analysis.json':'7a5f18462de60d43fc8f621a386ac584d2105d2a15a52af096b36ad213f87e82',
 't1-known-pp4-native-abba-v3-root-analysis.json':'74d5e4f67214d3f92defe08964be2f4013194961baf64cfeaf176220027e5898',
 't1-longpp-agentops-profile-v1-root-review.json':'5d9c572fcba30849cb0145600ef4485d0e834cb727b01889f3dc9bff307d8ad5',
 't1-hc-profile-feedback-heldout-v1-root-review.json':'d402688d6e72dde620999d9a3e0ba80c513ead34cf839b194094fe357119ca94',
 't1-hc-short-v5-worktree-integration-receipt.json':'c4b61583eae8e78c2d7bfe01b201a865d06fe677f2e6169bd80cab0c6cc289ea'}
for n,h in pins.items():assert sha(A/n)==h,n
t=p.read_text();old='HC matchedPW2 statev2 запущен (B0v4/C0v5OFF/N1v5ON,23requests/arm); далее frozenAgentOps, placement E2E, KNOWNv3 с отдельными fresh suites и sustained medium/long256/512decode. Новые HC/placement/pipe/memory policy ещё не включены в production.'
new='HC matchedPW2 statev2 завершён:69requests/264owner-state observations, v4/v5OFF/v5ON exact, forcedrollback/STOP/reset/remount/boundaries/64K/256K PASS; в этом run rawdiff0, без расширения области raw-MTP qualification. HC-код byte-exact frozenv5 перенесён в три исходных файла worktree; commit/selection ожидают frozenHTTP AgentOps gate. KNOWN_PP4v3:36requests/8freshengines, full logical IDs/text/MTP/prefix/PP exact; actualappend32 PP1534.85→1252.15ms и wall2469.65→2185.66ms, обе пары быстрее. Negativeappend97 bulk path без устойчивого выигрыша. Перед KNOWN selection нужны owner-state/partial-known STOP/drain/reset/remount/256K/AgentOps. Сейчас запущен longPP profile на actual currentT1 AgentOps15635IDs, далее frozenHTTP HC/profile heldouts; parallelNC готовит clean4K–256K×256/512 output matrix. Новые HC/KNOWN/placement/pipe/memory policy ещё не включены в production.'
assert t.count(old)==1;t=t.replace(old,new)
t+='''

### T1 R1 — HC matched state завершён, KNOWN_PP4 short-path gain, longPP profile

HCstatev2 run023200 job0/lease0:69native requests/264owner-state observations,
триfresh arms canonicalR1v4, v5HCoff, v5HCon; roleON/defaultCPU2/PW2spec6W2/old15944.
Все23requests/arm, fullIDs/finish/MTP/prefix/PP и committed four-owner state exact.
Forcedrollback, STOPdecode+PP/drain/reset, continuation/live remount/boundaries,
cold64K и256K semantic probes PASS. В этом run rawdifferences0; это не универсальный
claim равенства stale/physical backing или всех rawMTPcells. Heavy state observers:
timings не использовать как cleanperformance. ActualHCdirect1152/T184,234,240,398,
longfallback8544; requestedHCscratch0, shadow0,17drains/owner.
Archive58b88c6029e46dab4d300daeadade6f1c6564505817cb67ac0b15f26eed1f8a3,
3546369B/150files; root7a5f18462de60d43fc8f621a386ac584d2105d2a15a52af096b36ad213f87e82.
Selected T1R1 actual404b restored/authidle/401. HC code integrated byte-exact frozenv5
patchb4a65054 in generate.cpp/prefill.cpp/prefill.hpp only; no runtimecommit or promotion
before the frozenHTTP gate. Integration receiptc4b61583.

KNOWNv3 fixed fixture isolation, not production cache semantics:8fresh native engines,
positive32 and negative97 separated in each OFF/ON/ON/OFF arm.36requests/job0/lease0.
Same canonical9b/404b, defaultCPU2/PW2spec6W2/roleON/old15944, onlyKNOWNflag changes.
Full logical input/output/text/finish/MTP/prefix/chunk/PP exact acrossfourarms.
Physical cache/work counters retained separately as preregistered before timing.
ActualKNOWN width6 peak2..4, prime[6749,6811), append[6812,6839), stop0/reachedend.
Positiveappend32 resume6812/read32/chunk0/streamed0; negative97 resume6747/read97,
bulk92/streamed>0 and noKNOWNdispatch. Production cache policy unchanged.
Two paired repeats, noCI: append32 PP1534.85→1252.15ms (pairs−17.11%/−19.69%),
TTFT1565.57→1282.82ms, wall2469.65→2185.66ms (−10.62%/−12.36%).
68outputIDs and MTP30/37 identical; no sustaineddecode improvement claim.
Prime6812 PP15274.05→14738.05ms because its62-row tail is eligible.
Negativeappend97 PP1752.05→1761.05ms/wall3318.43→3319.44ms: no consistent gain.
ControlC04cap256 PP1962.40→1959.90ms; TG3033.75→3043.00ms, no gain.
Archive58ba714ce687cc133fcbcb059971659a511f344963d123689933378286db151d,
1728253B/247files; root74d5e4f67214d3f92defe08964be2f4013194961baf64cfeaf176220027e5898.
SelectedR1 recovered actual404b/config/compose/authidle/401. Original v1/v2 failures
remain preserved. KNOWN state/partial-STOP/256K/HTTP quality NOT yet qualified;
production flag remains0.

Next packet longPP-agentops-profile-v1: actual currentT1 runconfig turn11 reconstructed
with pinned production renderer/tokenizer to15635IDs; previous receipts did not record
inputIDs, so historical ID byte-equality is not claimed. New IDs frozen, native diagnostic
cap512/ckpt0/default sampler, twofreshCLEAN/TRACED, first4096/8192/12288/15634 PP cuts.
Attach60s, existing signed terminal fence, exact source/build/lease pins, no internal
state observers. This is native profile, not a replay of fullHTTP task or tests-pass.
Input18ac14ba1688adf34445fa92ae741a63e874a4e55fbd18b8138b7969fe31b4f9;
rootreview5d9c572f/independent543bc159. Actual profile pending at this checkpoint.
Queued HTTP HC/profile heldout60675ecd: threefresharms v5HCoff/oldprofile,
v5HCon/oldprofile, v5HCoff/newT1profile. Original SAVE13/logit12goldens,
budgets/sampler/normalizer unchanged; full native observer and original semantic probes
preserved. Rootreviewd402688d. Profile is a numerical-placement candidate, no crossprofile
bitwise oracle and no task-quality claim before actual results. All GPU work sequential
under selectedT1 lease; no I15 automatic recovery.
'''
p.write_text(t)
out=A/'t1-post-r1-state-known-goal-update-v1.json';assert not out.exists()
out.write_text(json.dumps(dict(status='LIVE_GOAL_ADVANCED_WITH_RAW_RECEIPTS',goal_before_sha256=before,
 goal_after_sha256=sha(p),evidence=pins,user_scope_and_history_preserved=True,
 production_commit='9b506394674ac6165c06005c78295221365a50fa',HC_worktree_uncommitted=True),indent=2)+'\n')
print(json.dumps(dict(status='LIVE_GOAL_UPDATED',sha256=sha(p),receipt_sha256=sha(out))))
