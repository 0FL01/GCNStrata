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

## Open component screen: native GDN short projections

V6 `pp-screen-r1/phase-r1/1-phase`, T3 (48 windows): summing the 30 layers with nonzero recurrence gives 4.251 ms mixer including state, 0.595 ms recurrence. The 3.656 ms difference **includes** conv, gates and other work, not just projections. All 30 GGUF fronts are Q8_0 2048→12288, split into 8192 QKV and 4096 Z; outputs are Q8_0 4096→2048. Test whether one wave sharing Q8_1 across two QKV rows and one Z row, plus fixed-K output, reduces launch and input traffic without changing the wave64 sum.

`q8_gemv_bench --gdn-short --iters 50` compares native A and candidate B at T1..4 (bitwise replay, then ABBA, four rotating synthetic matrices per graph). Require zero mismatches before timing claims. `STRATA_GDN_SHORT=1` opts the same-stream verifier in; default off. No GPU result, task qualification or deployment yet.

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
