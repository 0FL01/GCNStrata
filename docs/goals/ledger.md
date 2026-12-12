# Qwen4 decision ledger

Architectural reset, 2026-12-11. [Active goal](2026-12-09-qwen4-decode-frontier-gfx906.md) contains hardware, critical-path and architecture results; [EVIDENCE](../EVIDENCE.md) indexes exact source and historical receipts.

## Current decision

PP4 is the working production baseline, not a requirement. The active architectural task seeks a substantially better multi-GPU architecture for ≥200 generated t/s single-stream with correct AgentOps results, useful TTCR, 350K and warm reuse. Ownership, scheduling, memory layout, verification and arithmetic may change. Keep the existing profiler, harness and stratactl.

R8 cache6 selected. See [operations](../OPERATIONS.md) for active identity and rollback.

## Preserve under a changed architecture

- Full40 head-sharded EP4 source 6499676c and QSA WIP 9469558c: replacement expert banks, 80 exchanges and useful ownership/state proof. Faster than its prior EP4; not fully qualified or faster against production.
- Permanent ownership, helper EP/TP, MICRO, tree speculation and GDN carry: retain code and measured limits. Failure of an implementation is not a permanent ban on EP, TP or a new combination.
- Live-only DFlash/QSA observer/commit drain from 0efd89bc: hardware follow-up in H-live-pp4-r5.
- G16 bulk source c4c6a142: actual T512 component −25.0%, with scope restrictions; runtime/full-model pending.
- Arithmetic-preserving router/parallel commit: promoted in R5. Preserve error-drain fix and failing-before/passing-after proof.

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

### H-r7-live-planes — component wins, reject tested integrations

[Actual four-task screens, component timings and hashes](2026-12-12-native-r7-screen.json) on R6. `2909a6f9` contiguous stripe A16 Down cuts VGPR 38→22, complete HC+Q8 T2/3 42.96/49.32→34.17/38.79 µs, exact against `27edb3f1` A16. Tile, two-row and last-arrival variants lose to stripe. But `352f3fa9` A16 full and `3341f0c0` A16 verifier with BF16 prompt both fail retry-debug protected-file boundary. A8 Down + A16 Up passes 4/4 but 137.15 t/s and 124.78 s vs R6 round 137.78 / 121.85. `bf08a089` signed GU also fails retry-debug. Local numerical error and issue rate do not establish trajectory quality. Revisit with changed arithmetic/coverage or a new predictor, not identical A16 stripe semantics.

### H-down5-repack — preserve the cheaper unpack, not the failed profile

[Same screen](2026-12-12-native-r7-screen.json). L0–31 complete T3 average of 64 capture medians: `1e3707a7` signed affine 129.96→108.47 µs; `cee698bc` fails cache-audit turn budget, 3/4. `93600bdf` 16-lane original-code Down preserves d/dmin, slice sums and XOR16 order; 129.92→117.26 µs, exact and faster 256/256 T1/2/3/8. Extra HBM is real: 552 vs 352 B/row, sidecar 2760/2760/2760/552 MiB in `3dfd742a`. Require integrated parity, memory and TTCR.

### H-r7-micro-service — calibrated shape, not blind width exploration

[Same screen](2026-12-12-native-r7-screen.json). R6 warm 1556-token controls 136.66/135.86 vs 114.44/114.90 t/s with per-width medians extrapolating from narrow samples. T4–8 starved. `e72f84ff` seeds *unseen* widths with the observed nonlinear MICRO shape (including T8 cheaper than T7), scaled online until three usable samples. 136.27/135.19→143.33/143.37 but only 137.78→139.51 live, TTCR 121.85→123.07. `5e463773` four logits per lane + ballot keeps rounded ties exact on 65536 rows, T3 16.67→8.50 µs, warm 136.52/136.65→138.28/138.08. Compose in `fb515b60` with paired GDN front on local rows, preserve history at group offset. No assumption of additive gains.

### H-shared-fold-and-anchor — hiding a launch does not remove its cost

[Same screen](2026-12-12-native-r7-screen.json), warm 1556. `a76d7844` shared into routed grids passes bitwise comparator but falls 136.63/136.40→130.42 t/s; Q4 GU VGPR 40→56. `fea321a2` concurrent PP0 first three layers with real TP4 ask recovers most serial split overhead (133.44/131.28→137.43/137.22) but barely beats ordinary 136.85/136.59. No promotion. A deeper cut needs QSA snapshot safety and evidence of net hidden service, not subtracted ask time.

### H-pp4-r7 — accepted on real tasks, V7 adaptive feedback is a confounder

[Qualification](2026-12-12-architectural-frontier-r7.json), four gfx906 `fb515b60`. Same ELF 1556-token 136.56/136.41→145.51/145.26 with prior + wave + local GDN; prior alone 143.39, prior+wave 145.10. Direct 8/8, 137.647→142.545 t/s, 244.546→238.326 s TTCR with unchanged tasks and workspaces, replay stable 28/28 (17 exact draft counters). Both actual 349000+16 and append runs pass. Long diagnostic append decode 294/291 ms vs R6 264/264, not clean timing; investigate long-context width pricing. `8d7a167a` observer changes adaptive T4→T5; use `85b21630` ordered matching rather than treating marker overhead as a fixed tax.

### H-R7-ordered-MICRO — match the schedule, not marker overhead

[Screen and hashes](2026-12-12-native-r8-screen.json). `85b21630` records clean width decisions, then requires identical anchor, position, available width, actual ask/selector, emitted IDs, counts and schedule in phase and clean controls. All three 0/49/4/264/3/41/0/77 noninitial windows T1–8. Clean 145.75/145.71 vs traced 132.99 t/s. 441 windows/1556 tokens; T4 first group PP0..3 layer totals 4.06/4.10/3.98/4.37 ms. PP3 spends ~0.63 ms GU and 0.47 Down vs PP0 0.47/0.37. These are overlapping intervals, not a clean model decomposition.

### H-conditioned-shadow — reject unilateral depth-1/2 alternate rescue

`b62087c9` [held-out 1407-token request](2026-12-12-native-r8-screen.json). Real second DFlash pass conditioned on the alternate at the lower-margin offered depth 1/2, never fed to the target. 44 hits in 383 windows; 113 extra B8 advances vs 293 with perfect continuation, needing 657 at this ask cost even with free extra verification. Margin ≤1 gate: 90 vs perfect 229, need 542; break-even row cost only 0.176 ms. Not an engine speedup. Revisit only with substantially better causal coverage, shared work or different topology.

### H-pp8-components — exact throughput vs traffic

[Four Vega20 diagnostic](2026-12-12-native-r8-screen.json). Paired HC Up neutral; paired both loses T2 half1 43.00→54.51 µs even with half the issued weight reads. `3ab62782` exact FP16 weight × FP32 mixed FMA, 240 tensors, no loss converting 338M BF16 values including FP16 subnormals. T2 40.65/43.14→39.51/41.88 µs, `28d4d54c` adds 161 MiB per owner for ~1 t/s. `45ee4995` GU T2 chain 103.73→100.38 µs yet warm 145.76/145.37 vs 145.74/145.97. Do not select. `d56f02af` critical L32–39 T2 chain 123.90→105.58 µs and warm 146.07/145.63→147.13/147.56. `2942ec93` GDN mode 2 uses 256 wave tiles without recurrent scratch, paired conv+gates and fused Q8; warm 145.26/145.60→147.62/147.85. `1fed63dd` target vocabulary split returns only score/id/nonfinite; same-process penalties, seeded sampling and bias use the full head. Combined comparator covers T2/4/6/8. Evaluate actual task TTCR and memory before promotion.

### H-short-balanced-prefill — limited short segment benefit

`ad59d492` [isolated disjoint prompt slices](2026-12-12-native-r8-screen.json), one generated token, no checkpoint reuse, cache6 configured. Logical 2-way split 661/705 reads ~902/911 ms vs ~962/988, no useful 587 improvement and slower 385 cold. Three pieces lose. Earlier pipe128 changed generated count on warm inputs; no paired decode claim. No reason to impose the changed trajectory and chunk boundary globally for that saving.

### H-pp8-qualified — compact greedy target, paired GDN and exact routed banks

[Qualification](2026-12-12-architectural-frontier-r8.json) on four gfx906 `f2f0efd7`: R7→R8 142.545→152.402 t/s, 238.326→228.566 s TTCR, both 8/8, same 21,026 generated and trajectories. [Device gates](2026-12-12-native-r8-screen.json): 451 shadow windows T2/4/6/8, mode switches with full-logit fallback, 18 paired GDN cases, 320 actual routed fixtures and bad-slot rejection. Sidecars spend ~2760 MiB on owners 0–2 and ~3000 MiB on owner 3, in addition to the helpers. Verify guard space before adding a bank. Full GDN compared against bare native T1; forced rejection keeps the target but replaces the adaptive drafter. State, STOP and both filled continuations pass. 28/28 committed replay, 17/28 all counters; only adaptive offer/accept counts vary. Deployed with unchanged model and warm policy. Not the 200 t/s objective.

### H-R8-all-anchors — width optimization alone misses 200

[Actual B8 census](2026-12-12-native-r9-screen.json) `e1881d16`, R8 clean 1556-token stream-usage, 156.28 t/s. Every committed position through the penultimate generated token has a proposal, including interior positions. Global hindsight minimum cost over widths 1–8: 179.89 t/s using width-specific mean verify+commit, ~2.596 ms/ask and constant residual. T7 supplied from fixed, T1 just one sample. Even giving an oracle a free ask at T1 yields ~185.2. Allowing a free choice of the original proposal or either top-two unary ID **at every depth** yields ~201.5 with hindsight widths, no branch verification charge. These are optimistic schedules, not causal throughput. Current unused T4 tail after a matching bonus cannot beat a single wider plan on these prices. No deployable width-only solution demonstrated.

### H-R9-MICRO — singleton endpoints and extra handoff lose

[Hardware](2026-12-12-native-r9-screen.json), `cbf1aef6` T4 1111/121/112/211 alternate groups give 152.75/150.50/150.50/150.62 vs 155.68 clean, with migration away from T4. T6 1221 neutral with migration away from T6. T8 12221 hit handoff wrapper's four-epoch ceiling. Corrected `1f83950c` shares group and publish limits; 150.56/151.39 vs 155.90/155.19. Do not retain five-group runtime. `1ca6b910` shared-only grid fusion passes matched comparator but 134.84/134.75 vs 155.42/155.16. Explicit inline shared ~147.8, Q8 input dedup ~149, fork ~155.3. The actual host verify.cpp build sets STRATA_HIP_GFX906 but not STRATA_USE_HIP: V8 confirms fork active. DFlash `45c4467d` register pairing neutral, history 512/256 regresses to ~148/143 with more windows.

### H-G8-row — more resident row tiles beat cross-query reuse

[Four Vega20](2026-12-12-native-r9-screen.json): `9d7ae05f` shares KV in 512-thread CTAs but 39936 B LDS allows one CTA/CU; at 1920→1921 cells ~58→94 µs. `33e0d892` independent 256-thread rows and two four-head sweeps use 20224 B, 65 VGPR, up to three CTAs/CU. At 2051: baseline/pair/row 105/96/58 µs. Dense/masked scratch and output checks extended to fixed cap in `b4208291`. Adaptive stream-usage 155.70/155.10→160.17/159.74, separate release candidate still needs state and TTCR. ROCProfiler selected-region owner0 alone with PLE published `1e19e654` also stalled, no usable trace. Timeout left an inherited-lock sudo parent and a living diagnostic; verified exact child identity, ended only that process and restored R8. Use native markers and isolated components instead.

### H-R9-restore — unresolved DMA fault

[R9](2026-12-12-architectural-frontier-r9.json) `b4208291`, real AgentOps 8/8 156.164 t/s (+2.47% vs R8), unchanged trajectories but TTCR 231.420 vs 228.566 s. Decode −3.32 s, prefill +0.65 s; remaining non-decode overhead +5.52 s, cause not established. Own raw replay MISMATCH: 28/28 committed output/usage/prefix/finish exact, 14/28 adaptive counter exact. Observer `82b93ca8`: matched 435 noninitial widths, T4 attention subset 1.052 ms, owner first groups 3.96/3.96/3.81/4.02 ms.

First state qualification failed 05:33:44 UTC+3. XDMA READ missing pages on 0b:00.0 between completed recover/decode frontier 43555 and next RESUME (expected periodic 32768). No next prefill progress; STOP had not been sent. The verifier-only kernel cannot dispatch on ordinary prompt attention. No demonstrated vector UAF or attributed faulting transfer. Repeating unchanged state, cancellation and full GDN passed, as did 2×349000+16 with append. This does not clear an intermittent failure. `66839c98` isolates sequential prefix rewind via locked coherent mapped compute-copy instead of pageable H2D, not a general DMA fix. Do not waive TTCR, kernel log or repeated state gates.

### H-R13-shared — isolate fork-local Q8 changes under forced HIP segment scheduling

Research only, based on `af8dde77`. The operator reports R12 T4 18.47 → 16.89 ms with `DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=2`. Hold that setting **and the fork** fixed for every arm on four Vega20. This changes the premise of the R10 `a7599685` both-own vs both-reuse regression (160.64 vs 150.61 t/s). R9 `1ca6b910` passed its bit comparator but lost 155.42/155.16 → 134.84/134.75 t/s with a serialized stream, router-attached scalar and reuse. Keep only its two Q8 grids: the old timing does not isolate those kernels under overlap. Do not retry LFUSE or modify routing, combine, event placement or HC arithmetic.

- `STRATA_SH_REUSE=1` reads HC5 FFN Q8 at `nat_xq_ + tb*2304` only for n=2 after the existing event; otherwise retain private quantization. `STRATA_SH_SHORT=1` independently selects fused GU/SwiGLU/Q8 and Down/scale with the original BF16 scalar GEMV on the shared stream. No input/hidden alias. Neither flag is on by default.
- `STRATA_SH_CHECK=1` is diagnostic **only**. Recompute the original shared chain independently on that stream. Require exact words at input Q8, hidden Q8, raw scalar, scaled output (codes 1..4); per-device counts must match actual group geometry after graph replay. This checks shared arithmetic, not committed state. T4 capture expects 20 forks per owner and 20 uses of each enabled path. Reuse-only T1/T3 checks zero; odd T5/T7 check trailing pairs. Check every changed arm before timing.
- Private `pp13-share/share13.py` derives from `pp-screen-r1/sched12b.py` and `hip12tenseg.json`. Match the e12 seed + three warm continuations (1556 generated), token IDs and prefix counters. Bracket `r12 reuse short both both short reuse r12`; `off` is a same-ELF control. Report noninitial T4 verify/commit mean and population, width mix and pooled warm t/s. No new GPU timing, parity, qualification or deployment claim.
