# Qwen4 decision ledger

Architectural reset, 2026-12-11. [Active goal](2026-12-09-qwen4-decode-frontier-gfx906.md) contains hardware, critical-path and architecture results; [EVIDENCE](../EVIDENCE.md) indexes exact source and historical receipts.

## Current decision

PP4 is the working production baseline, not a requirement. The active architectural task seeks a substantially better multi-GPU architecture for ≥200 generated t/s single-stream with correct AgentOps results, useful TTCR, 350K and warm reuse. Ownership, scheduling, memory layout, verification and arithmetic may change. Keep the existing profiler, harness and stratactl.

R6 cache6 selected. See [operations](../OPERATIONS.md) for active identity and rollback.

## Preserve under a changed architecture

- Full40 head-sharded EP4 source 6499676c and QSA WIP 9469558c: replacement expert banks, 80 exchanges and useful ownership/state proof. Faster than its prior EP4; not fully qualified or faster against production.
- Permanent ownership, helper EP/TP, MICRO, tree speculation and GDN carry: retain code and measured limits. Failure of an implementation is not a permanent ban on EP, TP or a new combination.
- Live-only DFlash/QSA observer/commit drain from 0efd89bc: hardware follow-up in H-live-pp4-r5.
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

**Full40 follow-up:** `d3884872` QSA2 batch8 grid256 T512 reset body 1738.06→1533.40 ms. `1c2af53b` captured tile64×512 uses the exact four-lane scorer and causal tail. Synthetic 350K 36.963→11.012 ms (tile64×32: 12.584 ms). On QSA2, six T512 steps through 3072 cells, RESET replay 10.623→9.388 s body; all 12 last-logits and state fingerprints match. Keep0/2 vs T1 passes at sparse positions. Only bulk, not PP4 decode. [R3](2026-12-11-architectural-frontier-r3.json).

### H-neuron-fused — reject monolithic, retain Split32

`e7e70100` actual layer10 T3 Push8 clean K1/K16 slope: neuron128 106.82 vs fused32/64 139.53/167.10 µs. Only 384/192 waves, VGPR allocation 92, at most 16/8% of device wave slots, 64 serial Down iterations. Tile64 reads less yet loses. `46995064` restores output parallelism with 3456 B hidden/rank at T3; exact native local Down/weighted gates, 105.93→90.20 µs vs neuron128. All paired Push8 cycles favor Split32 at T2/3/8. [Counters and design](https://github.com/0FL01/GCNStrata/blob/46995064/bench/qwen4_decode/FUSED_NEURON_PROBE.md), [R3](2026-12-11-architectural-frontier-r3.json). Full40 `9a90af65`, mask 00ffffff00: T1 regressed 16.512→16.949 ms, T2/3/8 19.658/23.401/46.620→18.491/21.751/42.913 (7 samples, not ABBA). Rank1 T3 routed 5.054→3.320 ms. Independent `00279c5e` L8/10/31 synthetic all experts exact hidden and T8/9/512 crossover, weighted relative L2 ≤1.81e−7. 18 own prefix cases and cancel/abort pass. Gains overlap compact; [not AgentOps](2026-12-12-after-r6.json).

### H-qsa4 — invalidate r0 beyond one chunk

`d3884872` G4 producer wrote four heads per chunk, but v2 merge indexed eight. RESET determinism missed this. Prefix32 T3 mixer plus exchange (rank1, instrumented) 3.166→3.573 ms, complete host 23.521→23.893 ms. Do not select r0. Independent G8 scalar oracle fails r0 at cell65, row0 head0 dim0. `d011b938` passes five cases through 2051, mixed T512, finite and guards. Corrected Full40 single blocks (7 samples each): T3 complete 23.349→23.877 ms. Instrumented ten QSA layers through exchange 3.136→3.521 ms on rank1. With tiled scoring, cycled-ID 3072-cell RESET body 9.372 vs 9.348 s; keep0/2 pass. Do not select for narrow decode. [Post-R6](2026-12-12-after-r6.json). [R3](2026-12-11-architectural-frontier-r3.json).

### H-compact-routes — faster on EP4, no PP4 claim

`a33c4026` rejected layer0 IQ4_XS→Q5_K before timing. `6289e062` leaves layers0–7 unchanged, uses compact stride for Q4_K→Q5_K 8–31 and Q5_K→Q6_K 32–39. Push8 ABBA cross-compact state/head/picks PASS; prefix32 complete T2/3/8 19.672/23.438/46.671→18.402/21.803/42.469 ms. T1 16.472→16.479. [Post-R6](2026-12-12-after-r6.json).

### H-shared128 — partial, no release case

`6d585dcc` sharded shared GU/Down and folded into routed exchange; all 44 own prefix cases, cancellation, fault and RESET pass. Single blocks of 9, Push8 prefix32: T2 19.677→19.656, T3 23.463→23.274, T8 46.604→46.695 ms. No substantial gain justifying this arithmetic change by itself. [R4](2026-12-11-architectural-frontier-r4.json).

### H-perfect-proposals — current suffix insufficient

e12 matched stream-usage, 1556 warm generated, 11 processes. B4/6/7/8 perfect tape (ask bypassed) 166.96/203.77/205.71/226.81 t/s vs live 110.78/107.61/101.87/100.52. Live B8 yield 3.72 vs 7.82; adaptive clean 116.76/116.01. In the adaptive census 143/447 eligible boundaries predict the next anchor (332 child emission proxy); 40.2 ms saving per hit needed, 30.1 even assuming every ask free. Not a basis to implement suffix-only inter-window overlap. Revisit with materially cheaper verifier or stronger causal prediction. [R4](2026-12-11-architectural-frontier-r4.json).

### H-exact-short-rows — positive native, qualified with R5

`980e7b6d`, `STRATA_GFX906_QWEN4_HC=ON` mandatory: earlier no-HC ELF `316455b8` rejected HPA, never run it as a control. New `a8950a39` short selector on synthetic 3500-cell T3 66.28→8.87 µs, unchanged at 350K within noise. Exact warm outputs, cumulative baseline→short→router→parallel 116.61→118.70→121.05→123.95 t/s; reverse parallel/base 123.22/116.11. Live carry 123.90/123.75, not enough evidence to choose it from this one scenario. [R4](2026-12-11-architectural-frontier-r4.json).

### H-live-pp4-r5 — qualified text runtime

`980e7b6d` HC-on `a8950a39`, fast router, short topk, parallel commit and exact live tap ownership. Two direct rounds: 8/8, 125.956 t/s vs e12 115.587, 260.258 vs 275.712 s TTCR; all task trajectories/workspaces match. Carry-off 4/4 122.848 t/s, 132.569 s. Own replay 28/28 committed application, finish, usage, generated and prefix counts; unmodified harness `MISMATCH` on adaptive draft work (11/28 exact all counters). Actual 349000+16, append reuse 349015/read1, fresh process replay, STOP and GDN pass. [R5](2026-12-12-architectural-frontier-r5.json).

### H-hc-down-grid — rejected

`0087429e`: down-column order alone loses at both T2/T3. Adding per-token norm readiness is neutral at T2 but loses T3 (half1 47.240→48.185 µs; half0 44.885→46.095). No occupancy regression; reordering existing HC5 work is insufficient. [R5](2026-12-12-architectural-frontier-r5.json).

### H-direct512 — positive component

`75826ad3`: direct route slots with fused GU/quant and separate Down, original IQ4_XS, Q4_K and Q5_K GU formats. Exact hidden, parts and captured combines on 20 actual fixtures covering layers 0/3/10/32/39 T1–4. T3 L10 159.20→126.32 µs; L0 157.92→110.32 µs. Check whole model, not sums of component gains. [R5](2026-12-12-architectural-frontier-r5.json).

### H-draft-head4 — positive component

`045ddf0f` Q8 vocabulary split over four owners, exact B2–8 proposals/probabilities/top16 on retained taps. B8 head 0.908→0.495 ms, ask 3.010→2.583 ms. Check integrated helper VRAM, acceptance and TTCR separately. [R5](2026-12-12-architectural-frontier-r5.json).

### H-pp4-direct-index-head4 — three complementary savings on R5

- Accepted on four gfx906, original Qwen4 banks, MICRO4 PW0. [R6](2026-12-12-architectural-frontier-r6.json), source `ff97c7db`. Matched warm 1556 tokens: controls 124.69/124.97, index512 127.94, +direct512 133.81, +draft TP4 137.76/137.94. Direct alone 131.51. Pricing uses actual adaptive asks, not additive component deltas.
- Independent generic index oracle and 20 captured expert cases including invalid slot recovery passed. B2–8 standalone drafter bitwise checks are in R5. Successful on real tasks and deployed. TAP carry only on a live match. TP4 asks require the original packed Q8 head on GPU3 and reserved helper space. Forced rejection replaces the ask, not the target.

### H-anchor-partition — serial loss, partial overlap opportunity

`230ce44a` R6 same-ELF 1556-token warm: 137.14/136.21 controls vs anchor-first 134.73 (T2/3), 134.41 (4/5), 135.05 (6–8). T3 1+2 costs 19.03 ms vs 19.04; T2 +0.86, T4 +2.4, T8 +2.6. No concurrency tested. Revisit with actual concurrent ask and safe early publication for T3, not a global regroup. [Evidence](2026-12-12-after-r6.json).

### H-gdn-pair-short — front-only opportunity

`d6ad19f6` generic comparison misleading: with Q4_Q8_POLICY=1 T1 out 16.66→58.42 µs, T3 QKV+Z 58.63→67.81. Reject full substitution. `42d62a61` only T1/2 front on R6: matched ABBA T2 15.735→15.52 ms, warm 136.06/136.50 vs 137.13/137.31 t/s. Unqualified alone. [Evidence](2026-12-12-after-r6.json).

### H-native-hc-planes — partial, protect Up and rework Down

`27edb3f1` [actual component results](2026-12-12-native-planes.json), 16 T2/T3 pairs across both halves of L0/3/20/39, average of graph medians. Residual update through Q8 image, repeated weights. A8/A8 G2048/256 fastest (31.26/34.90 µs) but 1.837% median mixed error vs FP32 original GGUF, not the pack's finer G32 A8 result. A8/A16 reduces this to 0.365% but Inject max 1.844%. A16/A16 mixed and Inject maxima 0.01987/0.0074%. Isolated traced T3 A16 increases Up 9.60→12.48 µs, Down 12.0→22.4 µs, Down VGPR 20→38. Static ceilings, not measured occupancy. CPU pre-RMS scale factoring changes 82/655360 G2048 codes with essentially identical median error; suitable for independent own semantics, not an exact reordering.

### H-native-signed-gu — partial, real chain improves over Direct512

`a19bd7c9` [actual captured routed chain](2026-12-12-native-planes.json): 48 frames/width, 32 ABBA cycles. T2/T3/T8 speed improves on 48/47/40 frames. Mean of medians −8.1/−8.3/−2.2% latency. Original capture and own single-row parity pass. 0.961/0.990/1.053% pooled combined delta **vs captured output**, not FP32 error. T8 monolithic is not MICRO4. CPU sensitivity including hidden Q8, 176 token-layer inputs: FP32 BLAS proxy 0.96561% for R6-like vs 0.95271% signed oriented half2 (better 108/176 inputs, 18/24 layers), 0.94474% refitting activation scale to fixed codes; even unquantized GU inputs with half coefficients give 0.79142% with hidden Q8. No guarantee of acceptance or quality. Price real verifier, yield and memory before deployment.

### H-PP8 target TP4 compact picks — research only, CPU build

Base `fb515b60`, PP7 MICRO4 cache6. The actual `trunk40.gguf` output.weight descriptor is type 8 (Q8_0), K2048 × 248320, **not** legacy Q6_K K2560. The draft HEAD4 private planar copy is not the target. `STRATA_Q4_TARGET_TP4=1` keeps the full native target on GPU3 and copies 62080 original rows (135086080 bytes) onto each of GPUs 0–2. After GPU3 publishes the complete q8_1 window and the upstream owner streams finish, each helper returns a 12-byte pick per row, not logits. Costs to measure include host polling, launch skew, 3 stream drains and extra VRAM. No GPU or performance claim.

AgentOps default greedy top_k=1 requests have neutral repetition/frequency/presence; `serve/server.py` emits history only for an active penalty. The serve decode call alone allows compact output, T2/4/6/8. History, bias, sampling, diagnostics and prompt/logprob callers keep the full graph. Do not disable penalties or draft HEAD4. Retain `STRATA_Q4_Q8_POLICY=1`, `STRATA_Q4_MICROPIPE=4`, and the PP7 args. In a separately authorized locked lab use the installed qualification launcher with the new ELF, explicitly re-binding source and config (not PP7's pinned manifest):

- Comparator: add `STRATA_Q4_TARGET_TP4=1 STRATA_Q4_TARGET_CHECK=1` to the native environment. The full native projection and argmax run on the same q8_1 bytes. Any row id/nonfinite mismatch fails before commit. Require `target TP4: exact T=N rows=N` in stderr for **each** N=2,4,6,8; fallback alone is not evidence. Compare emitted tokens, accepted prefix, STOP and canonical state as well. Include alternating sampled/penalized/biased/greedy requests.
- Performance: compare `STRATA_Q4_TARGET_TP4=0` vs `1` with `STRATA_Q4_TARGET_CHECK=0` on both, same binary, matched warm widths/context and AgentOps outcomes. Exclude first-use allocation/capture from steady-state timing; report cold TTCR separately. No legacy `STRATA_GFX906_HEAD_SPLIT`.

### H-PP8 target TP4 r1 — fail-closed admission, not yet hardware qualified

Parent-reported head8-r0 (`7f2bb977`) shadow matched, 145.82/145.33 → 151.84/151.50 t/s on four MI50s. These are **not r1 numbers**. R1 moves target shard allocation and helper capture/upload after normal PP4 allocations and draft HEAD4, before READY. Each owner must retain max(768 MiB, configured primary/later reserve) + 512 MiB after setup and each new verifier/commit graph capture. The latter stay lazy for request PLE/sampling. A helper/owner error fails the window and prevents reuse/commit. Startup refuses incompatible TP4 options, including logit dumping; use TP4 off for dump diagnostics. CPU build and host predicate/merge checks only.

Hardware preflight: bind the new ELF/source and unchanged cache6 profile in the locked lab. Require four pending/free/floor records, four post-allocation records, target TP4 active before READY and four post-capture records on each new shape or graph variant. Reject CHECK without TP4, non-MICRO4 or Q8 policy off before READY; exercise low primary and later slack separately. Use the same-input comparator above for all widths. Alternate compact → penalty repeat/frequency/presence → seeded sampling → bias → compact at the same width, compare full-path tokens and state to TP4 off; verify warm reuse, STOP, rollback, 350K and clean shutdown. Fault-inject a late helper submission failure and an owner sync failure in a diagnostic build: no commit, no next-window reuse, no dangling DMA. Retest r1 alone before combining with other work.
