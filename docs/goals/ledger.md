# Qwen4 decision ledger

Architectural reset, 2026-12-11. [Active goal](2026-12-09-qwen4-decode-frontier-gfx906.md) contains hardware, critical-path and architecture results; [EVIDENCE](../EVIDENCE.md) indexes exact source and historical receipts.

## Current decision

PP4 is the working production baseline, not a requirement. The active architectural task seeks a substantially better multi-GPU architecture for ≥200 generated t/s single-stream with correct AgentOps results, useful TTCR, 350K and warm reuse. Ownership, scheduling, memory layout, verification and arithmetic may change. Keep the existing profiler, harness and stratactl.

e12 cache6 remains selected: direct warm 8/8, 115.587 t/s, 275.712 s. No newer candidate completed release qualification.

## Preserve under a changed architecture

- Full40 head-sharded EP4 source 6499676c and QSA WIP 9469558c: replacement expert banks, 80 exchanges and useful ownership/state proof. Faster than its prior EP4; not fully qualified or faster against production.
- Permanent ownership, helper EP/TP, MICRO, tree speculation and GDN carry: retain code and measured limits. Failure of an implementation is not a permanent ban on EP, TP or a new combination.
- Live-only DFlash/QSA observer/commit drain source 0efd89bc: host and compile complete; hardware pending.
- G16 bulk source c4c6a142: actual T512 component −25.0%, with scope restrictions; runtime/full-model pending.
- Arithmetic-preserving router/parallel commit: measured local gains, incomplete release gates. Preserve error-drain fix and failing-before/passing-after proof.

## Closed unchanged selections

- Phase warm 3/4: cache-audit turn budget and stream-usage TTCR 132.629 versus 22.164 s.
- Front32+Coeff16 and Coeff16: 3/4, retry-debug protected-file boundary. Front32 alone 4/4 but TTCR 203.163 versus 137.668 s.
- HC W8A8 and independent GDN W4A8: 2/4 warm tasks each; component speed did not preserve task quality.
- Snapshot DFlash caching: 4/4 but TTCR 138.162 versus 136.933 s; 3.74 GiB snapshot saves cost 2.386 s.
- MMVF rows tiling: no useful matched native gain.
- Historical Phase+QSA output: 117.35→115.14 t/s; Phase+FP32 router 4/8; full dense/HC/router 0/8; original-dense ablation 7/8.
- Helper EP/TP, 352/353-phase transport, tree/MICRO and linear-carry compositions have the specific negative/limited outcomes in the active goal. New ownership/dataflow hypotheses remain allowed.
- Vision, modality rebind, Resident Dual/host-one and legacy MTP compatibility are retired requirements.

[Current numerical/dataflow results](2026-12-11-native-frontier-evidence.json). [Full pre-reset ledger](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/docs/goals/ledger.md) retains earlier decisions and receipt links.

## Evidence rules

Report task correctness, native generated tokens/time, TTCR, prefill and cache state separately. Bind claims to actual source/ELF/config. Component, synthetic transport and failed-run rates do not establish production gain. Own replay preserves committed results and stable prefix counters; arbitrary adaptive draft-counter equality is not a state oracle.

Architectural execution continues under the authorized contract. The second hardware cycle closes two incorrect explanations: amortizing remote control polling does not materially accelerate narrow push, and neuron T8 loss recurs inside a K16 graph rather than being only a host-launch tax. Push8 recovers the neuron advantage, but only≈6 µs/step versus best modulo; no model architecture is selected.

### H-full40-push8 — partial

`9d5b0cce`, actual prefix32, original banks. HC init alone T3 25.965→24.011 ms. Push8 at checked HC 24.020→23.424 ms; T8 50.018→46.690 ms, T1 +0.19%. Keep as research baseline, not a release. See active goal for phase medians; raw `head-full40-r2-{hc-independent-summary.json,push8-{cost.jsonl,state.jsonl,phase.stderr}}` under the goal evidence root.

### H-hc-planes — rejected

Norm-once F32 +27.29%; `87cc59f4` FDOT2 single/dual +29.90/+56.74% vs selected at actual T3 half1 despite alias/width checks. Require different work decomposition. Evidence `hc-dot2-r1-t3-half1.jsonl`.

### H-qsa-bulk — partial

`qsa-score-r0.jsonl`: GPU0 synthetic keys, 14 samples/arm. Batch8 grid64 wins at 512, 2048 and 16384, loses 21.5% at 350000 despite exact score/guard checks. Captured steps remove empty CTAs, not long-context dot products. Do not select universally from short scores.

### DFlash2 Q8 vocabulary split — research/df-head, 980e7b6d base

CPU build only, GPU evidence pending. The 502-window e12 observation measured
3.112 ms for **all** draft work; verifier head timings are not drafter timings.
The e12 JSON selects FAST1/mixed/q8, trunk40 and Q4_0 draft with Q8/BF16
siblings. Despite the borrow message in generate.cpp, the packed Q8 branch
precedes the borrowed head branch. Split its actual codes/scales, not GGUF rows
requantized independently. Like Inkling's private split this exchanges only
head inputs and candidates; it does not borrow Inkling arithmetic or transport.

`dflash2_qwen_bench ... head4` only: one real 2048-tap prefix, fixed anchor,
B=2..8, five warmups then REPS per 1/4/1 bracket. Full head stays on GPU3.
Each gfx906 helper holds 62,080 rows (135,086,080 B) plus scratch, input and
result (135,972,280 B total excluding HIP overhead; require another 256 MiB
free). Identical L8/R2 fused CTA arithmetic and local ordering, 970 lists per
owner. No candidate below local rank 16 can win globally; add contiguous ID
bases before the final wave64 merge, retaining lower-ID ties. Compare all active
IDs, unary bits, selected tokens and probability bits to the original ask on
every iteration. This single fixture is not a quality or serving gate.

One pinned-host broadcast (2,304 B per step per helper, codes + scales), one
952 B fixed reply per helper per ask. No peer changes. GPU3 event interval
includes the host synchronization gap; use median wall_ms as decisive, not
just head_ms. At illustrative 800 GB/s, weight reads alone cost 0.675 vs
0.169 ms per critical owner; actual compute, launch and staging costs unknown.
This synchronous path is **not graph capturable**; only the stand-alone bench
can enable it. No PP residency, concurrent scheduling or cache safety claim.

Release HC gfx906 build on amude: `~/strata-rd/dfhead-980/build.sh` derives
from pp-live-topk-r1/hc with tests enabled and only this target linked; also
compiled the non-inspection strata_engine DFlash TU. Benchmark SHA256
`f7a893e2743d0b2095220a5b46171b2fd67d9dc5d9329e8d23e1e50e63e75fd2`.
Only in an authorized exclusive four-GPU lab window under the existing lock:

```sh
cd ~/strata-rd/dfhead-980
r=~/strata-rd/qwen4-decode-frontier-20261209
STRATA_DFLASH2_QWEN_FAST=1 STRATA_DFLASH2_QWEN_PROFILE=mixed STRATA_DFLASH2_QWEN_HEAD=q8 \
  build/dflash2_qwen_bench "$r/dflash2-artifacts/qwen4-dflash2-Q4_0.gguf" \
  /mnt/data-hdd/models/qwen4-35b-a3b-derived-20261208/trunk40.gguf head4 \
  "$r/selected-final-p0/candidate-dflash-taps-row18/fixture/agentops" 100
```

### DFlash2 HEAD4 update — `research/df-head-pp4`, based on `045ddf0f`

The preceding stand-alone probe ran on four gfx906 devices. Reviewed
`~/strata-rd/dfhead-980/head4-r0.log`: position 4919, 2048-row ring, mixed
FAST1 Q8, 5 warmups and 100 samples per bracket. All B2..8 passed bitwise.
B8 medians in ms (1/4/1): head 0.90824/0.49512/0.90808, wall ask
3.01032/2.58289/3.00984. B2 wall 2.33569/1.99986/2.34123. No width
regressed here. This measures a fixed anchor, not a loaded PP4 service.

The opt-in runtime now uses the same shards, merge and transfer schedule.
Release gfx906 HC ON build in `~/strata-rd/dfhead-pp4-r1` using the unmodified
`pp-live-topk-r1/hc/build.sh`; 73 native diagnostic host tests passed.
`strata` SHA256 `20c9088aed2ec3dd04fbe6d61fb121061e2238f0a7bd6bcecea9a285b9eac18b`,
`strata-poly` `40b71a1781b1ac763a9d74404da575f58ffa7c91c0f43122dcea53d17cb29e5f`.
No runtime GPU run or deployment. Test matched warm OFF/ON/OFF, comparing
actual ask wall, yield, accepted prefixes and TTCR. The adaptive policy sees
ask time: identical top16 on identical inputs need not imply identical widths.
Check STOP/recovery, state replay and actual filled 350K prefill peak on every
owner. Reject admission failures rather than shrinking reserve or banks.
